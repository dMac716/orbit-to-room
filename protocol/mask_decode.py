# Excerpted from the study's research code. Decoding functions only; model loading and inference removed.
#   source: tools/models/mitunet_retrain/predict.py (commit 97d656f0, sha256 51eb0467fde94e6a672d35bb0462cea0f82040281bfaff0a229066c8071856db)
# All rights reserved; see ../LICENSE.
"""Probability map of room interiors -> room polygons (threshold, 4-connected components, growth, area filter)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
import shapely
import shapely.affinity

MIN_AREA_PT2 = 4.0                                  # tools/qa/make_runs.py keeps predictions with q.area > 4 (page points^2)


def runs_polygon(mask: np.ndarray):
    """Exact pixel-edge outline of a 4-connected boolean mask: union of one rectangle per horizontal run. Returns the largest piece (shapely
    Polygon, holes kept) or None for an empty mask."""
    m = np.pad(np.asarray(mask, bool), ((0, 0), (1, 1)))
    d = np.diff(m.astype(np.int8), axis=1)
    ys0, xs0 = np.nonzero(d == 1)                   # run starts (x of first True pixel)
    ys1, xs1 = np.nonzero(d == -1)                  # run ends   (x one past the last True pixel)
    if len(ys0) == 0:
        return None
    boxes = shapely.box(xs0.astype(float), ys0.astype(float), xs1.astype(float), ys0.astype(float) + 1.0)
    u = shapely.union_all(boxes)
    if u.geom_type == "Polygon":
        return u
    parts = [g for g in getattr(u, "geoms", []) if g.geom_type == "Polygon"]
    return max(parts, key=lambda g: g.area) if parts else None


def grow_labels(lab: np.ndarray, k: int) -> np.ndarray:
    """Grow each labelled component by k pixels (Chebyshev distance), every pixel going to its nearest component; ties between neighbours
    meet in the middle. k == 0 returns lab."""
    if k <= 0 or lab.max() == 0:
        return lab
    _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    yy, xx = np.indices(lab.shape)
    cheb = np.maximum(np.abs(yy - iy), np.abs(xx - ix))
    return np.where(cheb <= k, lab[iy, ix], 0).astype(lab.dtype)


def decode_instances(p_interior: np.ndarray, p_band: np.ndarray | None = None, *, threshold: float = 0.5, band_threshold: float | None = 0.5,
                     erode_px: int = 2, px_per_pt: float = 1.0, simplify_px: float = 1.0, min_area_pt2: float = MIN_AREA_PT2,
                     max_polys: int = 2000):
    """Probability maps (H x W, real pixels only) -> list of {"ring": [[x, y], ...], "area_px": float, "score": float}, sorted by area, largest first."""
    mask = p_interior > threshold
    if p_band is not None and band_threshold is not None:
        mask &= ~(p_band > band_threshold)
    lab, n = ndi.label(mask)                         # default structure = 4-connectivity
    if n == 0:
        return []
    lab = grow_labels(lab, erode_px)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        region = lab[sl] == i
        poly = runs_polygon(region)
        if poly is None:
            continue
        poly = shapely.affinity.translate(poly, xoff=sl[1].start, yoff=sl[0].start)
        if simplify_px > 0:
            poly = poly.simplify(simplify_px, preserve_topology=True)
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        area = float(poly.area)
        if area / (px_per_pt ** 2) <= min_area_pt2:
            continue
        ring = [[round(float(x), 2), round(float(y), 2)] for x, y in list(poly.exterior.coords)[:-1]]
        if len(ring) < 3:
            continue
        sc = float(p_interior[sl][region].mean())
        rec = {"ring": ring, "area_px": area, "score": round(sc, 4)}
        out.append(rec)
    out.sort(key=lambda r: -r["area_px"])
    return out[:max_polys]
