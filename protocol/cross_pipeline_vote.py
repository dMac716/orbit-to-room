# Excerpted from the study's research code. Functions copied unchanged.
#   source: tools/remaining/cached_analyses.py (commit 0c29c487, sha256 ddeb5b59502b5079f16e91625e03507ddfc39994ac3f6b1d2a04165af43b429e)
#   source: tools/remaining/agreement.py (commit 95e2664f, sha256 a174fcff326835a904a88ee97018645fb0aa0211fc71cd3f45ec06e292a6345d)
#   source: tools/remaining/reconcile.py (commit 8c945a9a, sha256 542a6aeb1e4c067c8221d7a1fd65017554176eeb74043c499ea53f01587c21d2)
# All rights reserved; see ../LICENSE.
"""Matching and voting behind the cross-pipeline table (no size cutoff). Rows are pipeline names, p are shapely Polygons.
vote(preds_by_pipeline, names, k, t) keeps clusters of tile t supported by at least k pipelines."""


def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def match_pairs(preds, gts, thr=0.5):
    """score_tiles.match's greedy rule, returning [(pred index, truth index, IoU)]."""
    used, out = set(), []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i].area):
        best, bj = 0.0, None
        for j, g in enumerate(gts):
            if j in used or not preds[i].intersects(g):
                continue
            v = iou(preds[i], g)
            if v > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj)
            out.append((i, bj, best))
    return out


FOUR = ["r2s", "mitunet_e200", "native", "cubicasa"]


def cluster(items, small_first=False):
    cl = []
    for row, p in sorted(items, key=lambda x: x[1].area if small_first else -x[1].area):
        best, bv = None, 0.5
        for c in cl:
            if row in c["rows"]:
                continue
            v = iou(p, c["m"][0])
            if v >= bv:
                best, bv = c, v
        if best is None:
            cl.append({"rows": {row}, "m": [p]})
        else:
            best["rows"].add(row); best["m"].append(p)
    return cl


def medoid(m):
    return m[0] if len(m) < 3 else max(m, key=lambda p: sum(iou(p, q) for q in m if q is not p))


def vote(preds_by_pipeline, names, k, t):
    """Added for this release: the one-line call used to build each vote set."""
    return [medoid(c["m"]) for c in cluster([(n, p) for n in names for p in preds_by_pipeline[n][t]]) if len(c["rows"]) >= k]
