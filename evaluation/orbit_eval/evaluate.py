"""python -m orbit_eval.evaluate REFERENCE.json PREDICTIONS.json  -> scores at IoU 0.5 and 0.7."""
import json
import sys

from .geometry import load
from .metrics import evaluate


def main(argv=None):
    ref_path, pred_path = argv or sys.argv[1:]
    refs, preds = load(ref_path), load(pred_path)
    unknown = sorted(set(preds) - set(refs))
    if unknown:
        raise SystemExit(f"{len(unknown)} predicted tile ids are not in the reference")
    out = {f"iou_{t}": evaluate(preds, refs, t) for t in (0.5, 0.7)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
