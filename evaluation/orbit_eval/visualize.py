"""python -m orbit_eval.visualize REFERENCE.json PREDICTIONS.json TILE_ID OUT.png"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .geometry import load
from .metrics import match


def draw(refs, preds, out):
    """Save an overlay of one tile: reference outlines, with predictions coloured by whether they matched."""
    matched = {i for i, _ in match(preds, refs)}
    fig, ax = plt.subplots(figsize=(6, 6))
    for ref in refs:
        ax.plot(*ref.exterior.xy, color="black", linewidth=1)
    for i, pred in enumerate(preds):
        ax.fill(*pred.exterior.xy, color="tab:green" if i in matched else "tab:red", alpha=0.35)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("black: reference; green: matched at IoU 0.5; red: unmatched")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    ref_path, pred_path, tile, out = argv or sys.argv[1:]
    draw(load(ref_path)[tile], load(pred_path).get(tile, []), out)


if __name__ == "__main__":
    main()
