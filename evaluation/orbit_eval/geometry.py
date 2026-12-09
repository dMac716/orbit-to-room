"""Polygon checks, IoU and the JSON format: {"tiles": {tile_id: [[[x, y], ...], ...]}}."""
import json
import math

from shapely.geometry import Polygon


def valid_polygon(points):
    """A usable Polygon, or None. Invalid rings are repaired with buffer(0) and kept only if one polygon with area remains."""
    try:
        if len(points) < 3 or not all(math.isfinite(float(v)) for p in points for v in p):
            return None
        poly = Polygon(points)
    except (TypeError, ValueError):
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if poly.is_valid and poly.geom_type == "Polygon" and poly.area > 0 else None


def iou(a, b):
    """Intersection over union of two polygons: 1.0 for identical shapes, 0.0 for disjoint ones."""
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def load(path):
    """-> {tile_id: [Polygon, ...]}; rings that fail valid_polygon are dropped."""
    with open(path) as f:
        tiles = json.load(f)["tiles"]
    return {k: [p for p in map(valid_polygon, rings) if p is not None] for k, rings in tiles.items()}
