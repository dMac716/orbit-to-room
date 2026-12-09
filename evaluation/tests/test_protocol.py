"""Smoke tests of the protocol excerpts on synthetic shapes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "protocol"))
import cross_pipeline_vote as cross
import mask_decode
import score_tiles


def square(x, y, s=100):
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


def test_perfect_prediction_scores_one():
    coco = {"images": [{"id": 1, "width": 512, "height": 512}],
            "annotations": [{"image_id": 1, "category_id": 0, "segmentation": [sum(square(10, 10), [])]}]}
    preds = {1: [{"image_id": 1, "category_id": 0, "segmentation": square(10, 10)}]}
    assert score_tiles.score(coco, preds, T=512)["room"]["pooled"]["F1"] == 1.0


def test_cross_pipeline_vote_needs_support():
    a, b = score_tiles._poly(square(0, 0)), score_tiles._poly(square(300, 300))
    preds = {"x": [[a]], "y": [[a, b]]}
    assert len(cross.vote(preds, ["x", "y"], 2, 0)) == 1


def test_mask_decode_finds_two_rooms():
    p = np.zeros((60, 60))
    p[5:25, 5:25] = 1
    p[30:55, 30:55] = 1
    assert len(mask_decode.decode_instances(p, erode_px=0, min_area_pt2=10)) == 2
