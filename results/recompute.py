"""Recompute the paper's headline validation figures from per-tile counts. Needs numpy only.
Prints each recomputed value beside the reference value (manuscript, or the pinned analysis record where labelled); exits 1 on any difference."""
import csv, os, sys
import numpy as np

# How to read this file: helpers first (loading, F1, bootstrap), then one printed block per group of claims.
# Every check() line compares a value computed here with the value printed in the paper.
HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda n: list(csv.DictReader(open(os.path.join(HERE, n))))
bad = 0


def table(name):
    """Counts CSV -> {(series, IoU threshold): [(building, matched, predicted, reference), ...]}, one row per tile."""
    out = {}
    for r in read(name):
        out.setdefault((r["series"], float(r["iou"])), []).append(
            (r["building"], int(r["matched"]), int(r["predicted"]), int(r["reference"])))
    return out


def pooled(rows):
    """(precision, recall, F1) from counts summed over all tiles, so large tiles weigh more."""
    tp, p, g = (sum(r[i] for r in rows) for i in (1, 2, 3))
    return tp / p, tp / g, 2 * tp / (p + g)


def macro(rows):
    """(precision, recall, F1): mean per-tile precision and recall, then their harmonic mean. Every tile weighs the same."""
    p = np.mean([r[1] / r[2] if r[2] else 0 for r in rows])
    q = np.mean([r[1] / r[3] if r[3] else 0 for r in rows])
    return p, q, 2 * p * q / (p + q)


def check(label, got, paper, places, tol=None):
    """Print one comparison; by default the values must agree after rounding to `places` decimals."""
    # `bad` counts the disagreements and sets the exit status
    global bad
    ok = abs(got - paper) <= (0.5 * 10 ** -places if tol is None else tol) + 1e-9
    bad += not ok
    print(f"{label:62s} {got:.{places}f}  reference {paper:.{places}f}  {'ok' if ok else 'DIFFERS'}")


def paired(a, b, kind=pooled):
    """Building bootstrap of F1(a) - F1(b): 25 buildings, 2000 draws, numpy default_rng(0), percentile interval."""
    # Whole buildings are resampled, because tiles of one building are not independent.
    # a and b list the same tiles in the same order, so each draw compares them on identical data.
    order = list(dict.fromkeys(r[0] for r in a))
    groups = [[i for i, r in enumerate(a) if r[0] == g] for g in order]
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(2000):
        idx = [i for g in rng.integers(0, len(groups), len(groups)) for i in groups[g]]
        vals.append(kind([a[i] for i in idx])[2] - kind([b[i] for i in idx])[2])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return kind(a)[2] - kind(b)[2], lo, hi


T, V = table("tile_counts.csv"), table("raster2seq_vote_tile_counts.csv")
vote = V[("raster2seq_5network_vote", 0.5)]
print("-- five-network Raster2Seq vote (macro)")
for lab, got, ref in zip(("precision", "recall", "F1"), macro(vote), (0.8520, 0.7868, 0.8181)):
    check("vote " + lab + " @0.5", got, ref, 4)
check("vote F1 @0.7", macro(V[("raster2seq_5network_vote", 0.7)])[2], 0.7122, 4)

print("-- five pinned pipelines (macro and pooled F1)")
common = {"r2s": (.8146, .7018, .8026, .6790), "mitunet_e40": (.7571, .6295, .7451, .6178),
          "mitunet_e200": (.7908, .6819, .7835, .6757), "native": (.7879, .6883, .7852, .6864),
          "cubicasa": (.6681, .5266, .6531, .5198)}
for n, ref in common.items():
    got = (macro(T[(n, .5)])[2], macro(T[(n, .7)])[2], pooled(T[(n, .5)])[2], pooled(T[(n, .7)])[2])
    for lab, x, y in zip(("macro@.5", "macro@.7", "pooled@.5", "pooled@.7"), got, ref):
        check(f"{n} {lab}", x, y, 4)

print("-- votes across pipelines (pooled P, R, F1 @.5; F1 @.7)")
votes = {"vote_3_of_5_pipelines": (.888, .775, .828, .735), "vote_2_of_5_pipelines": (.795, .829, .812, .708),
         "vote_2_of_4_families": (.839, .801, .819, .717), "vote_3_of_4_families": (.908, .728, .808, .726),
         "vote_4_of_4_families": (.946, .591, .727, .661)}
for n, ref in votes.items():
    got = pooled(T[(n, .5)]) + (pooled(T[(n, .7)])[2],)
    for lab, x, y in zip(("P", "R", "F1", "F1@.7"), got, ref):
        check(f"{n} {lab}", x, y, 3)

print("-- coverage if the reference may credit any of the five pipelines (diagnostic, not a usable rule)")
found = [r for r in read("any_pipeline_found.csv") if float(r["iou"]) == 0.5]
check("share of reference rooms found by any pipeline",
      sum(int(r["found_by_any"]) for r in found) / sum(int(r["reference"]) for r in found), .896, 3)
check("share found by the highest-recall pipeline", max(pooled(T[(n, .5)])[1] for n in common), .802, 3)

print("-- paired differences in pooled F1 @.5 against the best single pipeline [95% building interval]")
paper = {"vote_3_of_5_pipelines": (.025, .003, .042), "vote_2_of_4_families": (.017, -.003, .032),
         "vote_3_of_4_families": (.006, -.013, .020), "vote_4_of_4_families": (-.075, -.117, -.047)}
for n, ref in paper.items():
    d = paired(T[(n, .5)], T[("r2s", .5)])
    print(f"{n:30s} {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]  {'unresolved' if d[1] <= 0 <= d[2] else 'resolved'}")
    if ref:
        for lab, x, y in zip(("difference", "low", "high"), d, ref):
            check(f"  {n} {lab}", x, y, 3)
d = paired(T[("vote_3_of_4_families", .5)], T[("vote_3_of_5_pipelines", .5)])
for lab, x, y in zip(("difference", "low", "high"), d, (-.020, -.033, -.008)):
    check("three of four families minus three of five, " + lab, x, y, 3)

print("-- Raster2Seq against the other pipelines, uncorrected intervals (pinned analysis record; last digit may differ by one)")
record = {('mitunet_e40', 'pooled'): (0.0575, 0.0259, 0.0923), ('mitunet_e40', 'macro'): (0.0575, 0.0266, 0.088), ('mitunet_e200', 'pooled'): (0.0191, -0.0119, 0.0522), ('mitunet_e200', 'macro'): (0.0238, -0.0097, 0.0549), ('native', 'pooled'): (0.0174, -0.0009, 0.0435), ('native', 'macro'): (0.0267, 0.0075, 0.0542), ('cubicasa', 'pooled'): (0.1495, 0.0533, 0.273), ('cubicasa', 'macro'): (0.1465, 0.0544, 0.2625)}
for n in list(common)[1:]:
    for kind in (pooled, macro):
        d = paired(T[("r2s", .5)], T[(n, .5)], kind)
        for lab, x, y in zip(("difference", "low", "high"), d, record[(n, kind.__name__)]):
            check(f"r2s - {n} {kind.__name__} {lab}", x, y, 4, tol=1.5e-4)
single = np.mean([macro(V[("raster2seq_network_%d" % m, .5)])[2] for m in range(1, 6)])
check("mean single Raster2Seq network, macro F1 @.5", single, .7671, 4)
check("rooms predicted by the five-network vote", sum(r[2] for r in vote), 4034, 0)

print("-- deployment-style windows (mean of five single networks, pooled F1)")
W = read("deployment_window_counts.csv")


def side(s):
    """Sum window counts per (building, network) for one of the two ways of cutting the drawing."""
    out = {}
    for r in W:
        if r["set"] == s and r["series"] != "vote":
            c = out.setdefault((r["building"], r["series"]), [0, 0, 0])
            for i, k in enumerate(("matched", "predicted", "reference")):
                c[i] += int(r[k])
    return out


def mean_f1(counts, buildings):
    f = []
    for m in range(1, 6):
        tp, p, g = (sum(counts[(b, "network_%d" % m)][i] for b in buildings) for i in range(3))
        f.append(2 * tp / (p + g))
    return sum(f) / 5


A, B = side("reference_aligned_tiles"), side("cut_windows")
blds = sorted({k[0] for k in A})
check("reference-aligned tiles", mean_f1(A, blds), .7512, 4)
check("cut windows", mean_f1(B, blds), .5977, 4)
check("paired gap", mean_f1(A, blds) - mean_f1(B, blds), .1535, 4)
rng = np.random.default_rng(20261119)
vals = []
for _ in range(10000):
    s = [blds[int(i)] for i in rng.integers(0, len(blds), len(blds))]
    vals.append(mean_f1(A, s) - mean_f1(B, s))
lo, hi = np.quantile(vals, [.025, .975])
check("gap interval low", lo, .0533, 4)
check("gap interval high", hi, .2572, 4)
print("differences from the reference values:", bad)
sys.exit(1 if bad else 0)
