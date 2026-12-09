"""Illustrative polygon voting across pipelines (a simplified form of the rule in the paper).

python -m orbit_eval.vote --min-votes 2 --out OUT.json PRED_1.json PRED_2.json ...

Polygons are clustered at IoU 0.5 against each cluster's first polygon, at most one per member; clusters with at least
--min-votes members are kept and represented by their medoid (largest summed IoU with the others)."""
import argparse
import json

from .geometry import iou, load


def _key(poly):
    """Deterministic order (larger first, then coordinates), so the result does not depend on input order."""
    return (-poly.area, tuple(poly.exterior.coords))


def vote(members, min_votes, threshold=0.5):
    """members: list (one per pipeline) of lists of Polygons -> [(medoid, votes), ...], largest first."""
    # Pool every pipeline's polygons, keeping track of which pipeline each came from.
    items = sorted(((p, m) for m, polys in enumerate(members) for p in polys), key=lambda x: (_key(x[0]), x[1]))
    clusters = []   # each: {member index: polygon}, first entry is the representative
    for poly, member in items:
        best, best_score = None, 0.0
        for cluster in clusters:
            if member in cluster:
                continue
            score = iou(poly, next(iter(cluster.values())))
            if score >= threshold and score > best_score:
                best, best_score = cluster, score
        if best is None:
            clusters.append({member: poly})
        else:
            best[member] = poly
    # Keep clusters with enough support; the medoid is an actual predicted polygon, not an average.
    kept = []
    for cluster in clusters:
        if len(cluster) >= min_votes:
            polys = sorted(cluster.values(), key=_key)
            kept.append((max(polys, key=lambda a: sum(iou(a, b) for b in polys if b is not a)), len(cluster)))
    return sorted(kept, key=lambda x: _key(x[0]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-votes", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("predictions", nargs="+")
    a = ap.parse_args(argv)
    runs = [load(p) for p in a.predictions]
    tiles = sorted(set().union(*runs))
    out = {t: [list(map(list, p.exterior.coords[:-1])) for p, _ in vote([r.get(t, []) for r in runs], a.min_votes)] for t in tiles}
    with open(a.out, "w") as f:
        json.dump({"tiles": out}, f)


if __name__ == "__main__":
    main()
