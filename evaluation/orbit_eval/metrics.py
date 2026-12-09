"""Greedy one-to-one room matching and pooled / macro F1, as defined in the paper."""
from .geometry import iou


def match(preds, refs, threshold=0.5):
    """Predictions in descending area each take the highest-IoU unused reference at or above the threshold
    (greedy, not Hungarian). Returns [(prediction index, reference index), ...]."""
    # Each reference room can be claimed once, so duplicate predictions count as false positives.
    used, pairs = set(), []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i].area):
        best, best_j = 0.0, None
        for j, ref in enumerate(refs):
            if j in used:
                continue
            score = iou(preds[i], ref)
            if score > best:
                best, best_j = score, j
        if best_j is not None and best >= threshold:
            used.add(best_j)
            pairs.append((i, best_j))
    return pairs


def _f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(preds_by_tile, refs_by_tile, threshold=0.5):
    """Tiles are those of the reference; a tile with no prediction counts as zero predicted rooms.
    pooled: from summed counts. macro: F1 of the mean per-tile precision and the mean per-tile recall."""
    rows = []
    for tile, refs in refs_by_tile.items():
        preds = preds_by_tile.get(tile, [])
        rows.append((len(match(preds, refs, threshold)), len(preds), len(refs)))
    # m = matched pairs, n = predicted rooms, g = reference rooms
    m, n, g = (sum(r[k] for r in rows) for k in range(3))
    p, r = (m / n if n else 0.0), (m / g if g else 0.0)
    count = max(1, len(rows))
    mp = sum(a / b if b else 0.0 for a, b, _ in rows) / count
    mr = sum(a / c if c else 0.0 for a, _, c in rows) / count
    return {"tiles": len(rows), "matches": m, "predictions": n, "references": g,
            "pooled": {"precision": p, "recall": r, "f1": _f1(p, r)},
            "macro": {"precision": mp, "recall": mr, "f1": _f1(mp, mr)}}
