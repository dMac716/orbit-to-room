# Excerpted from the study's research code. Functions copied unchanged; command-line and internal run checks removed.
#   source: tools/models/score_tiles.py (commit 630bba56, sha256 9a19007e9d38aebae8a338dea1895151c4cb42b813a99df99716ac1342d31241)
# All rights reserved; see ../LICENSE.
"""Scorer used for the Raster2Seq figures. Predictions live in the model's resize-and-pad frame (T x T);
reference polygons come from a COCO-style annotation file in tile pixels. Rooms under min_model_px are dropped."""
import collections
import json
import os

from shapely.geometry import Polygon
from shapely.strtree import STRtree


def to_tile_px(seg, w, h, T):
    """Invert ResizeAndPad: model-input coordinates -> tile pixel coordinates."""
    scale = min(T / h, T / w)
    new_h, new_w = int(h * scale), int(w * scale)
    pad_h, pad_w = T - new_h, T - new_w
    top, left = pad_h // 2, pad_w // 2
    return [((x - left) * (w / new_w), (y - top) * (h / new_h)) for x, y in seg]


def _poly(pts):
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p if p.is_valid and p.area > 0 and p.geom_type == "Polygon" else None


def match(preds, gts, thr=0.5, classes=None):
    """preds/gts: lists of polygons; classes=(pred_classes, gt_classes) makes a match need the same class. Returns the number of true positives."""
    if not preds or not gts:
        return 0
    tree, used, tp = STRtree(gts), set(), 0
    order = sorted(range(len(preds)), key=lambda i: -preds[i].area)
    for i in order:
        best = (0.0, None)
        for j in tree.query(preds[i]):
            if j in used or (classes and classes[0][i] != classes[1][j]):
                continue
            u = preds[i].union(gts[j]).area
            iou = preds[i].intersection(gts[j]).area / u if u else 0
            if iou > best[0]:
                best = (iou, j)
        if best[0] >= thr:
            tp += 1; used.add(best[1])
    return tp


def tile_gt(anns):
    polys, cls = [], []
    for a in anns:
        for seg in a["segmentation"]:
            p = _poly([(seg[k], seg[k + 1]) for k in range(0, len(seg), 2)])
            if p is not None:
                polys.append(p); cls.append(a["category_id"])
    return polys, cls


def score(coco, preds_by_image, T=256, min_model_px=100.0, thr=0.5):
    """coco: the loaded annotations json; preds_by_image: {int image id: list of prediction dicts}. Returns a summary dict (numbers only)."""
    by = collections.defaultdict(list)
    for a in coco["annotations"]:
        by[a["image_id"]].append(a)
    rows = []
    for im in coco["images"]:
        gts, gcls = tile_gt(by.get(im["id"], []))
        preds, pcls = [], []
        for d in preds_by_image.get(im["id"], []):
            seg = d["segmentation"][0] if d["segmentation"] and isinstance(d["segmentation"][0][0], (list, tuple)) else d["segmentation"]
            if len(seg) < 3 or Polygon(seg).area < min_model_px:
                continue
            p = _poly(to_tile_px(seg, im["width"], im["height"], T))
            if p is not None:
                preds.append(p); pcls.append(d.get("category_id"))
        rows.append({"id": im["id"], "n_gt": len(gts), "n_pred": len(preds), "tp": match(preds, gts, thr), "tp_cls": match(preds, gts, thr, (pcls, gcls))})

    def agg(key):
        tp, npd, ng = sum(r[key] for r in rows), sum(r["n_pred"] for r in rows), sum(r["n_gt"] for r in rows)
        P, R = (tp / npd if npd else 0.0), (tp / ng if ng else 0.0)
        mp = sum((r[key] / r["n_pred"] if r["n_pred"] else 0.0) for r in rows) / max(1, len(rows))
        mr = sum((r[key] / r["n_gt"] if r["n_gt"] else 0.0) for r in rows) / max(1, len(rows))
        f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
        return {"pooled": {"P": round(P, 4), "R": round(R, 4), "F1": round(f(P, R), 4)}, "macro": {"P": round(mp, 4), "R": round(mr, 4), "F1": round(f(mp, mr), 4)}}
    return {"tiles": len(rows), "rooms_gt": sum(r["n_gt"] for r in rows), "rooms_pred": sum(r["n_pred"] for r in rows), "room": agg("tp"), "room_class": agg("tp_cls"), "per_tile": rows}


def load_preds(directory):
    out = {}
    for fn in os.listdir(directory):
        if fn.endswith(".json"):
            data = json.load(open(os.path.join(directory, fn)))
            for d in data:
                out.setdefault(int(d["image_id"]), []).append(d)
            if not data:
                out.setdefault(int(os.path.splitext(fn)[0]), [])
    return out
