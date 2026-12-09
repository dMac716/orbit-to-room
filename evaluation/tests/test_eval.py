from orbit_eval.geometry import iou, valid_polygon
from orbit_eval.metrics import evaluate, match
from orbit_eval.vote import vote


def box(x, y, w=10, h=10):
    return valid_polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def test_geometry():
    assert iou(box(0, 0), box(0, 0)) == 1
    assert abs(iou(box(0, 0), box(5, 0)) - 1 / 3) < 1e-12
    assert valid_polygon([(0, 0), (1, 1)]) is None
    assert valid_polygon([(0, 0), (1, 1), (2, 2)]) is None
    assert valid_polygon([(0, 0), (float("nan"), 1), (2, 0)]) is None


def test_matching_is_one_to_one_and_largest_first():
    refs = [box(0, 0)]
    assert match([box(0, 0, 10, 9), box(0, 0, 10, 12)], refs) == [(1, 0)]
    assert match([box(0, 0)], []) == []
    assert match([box(0, 0, 10, 5)], refs, 0.5) == [(0, 0)]
    assert match([box(0, 0, 10, 5)], refs, 0.7) == []


def test_macro_and_pooled_differ():
    refs = {"a": [box(0, 0)], "b": [box(0, 0), box(20, 0), box(40, 0)]}
    preds = {"a": [box(0, 0)]}
    r = evaluate(preds, refs)
    assert r["pooled"] == {"precision": 1.0, "recall": 0.25, "f1": 0.4}
    assert r["macro"]["precision"] == 0.5 and r["macro"]["recall"] == 0.5


def test_vote():
    a, b, c = [box(0, 0), box(30, 0)], [box(1, 0)], [box(0.5, 0), box(60, 0)]
    kept = vote([a, b, c], 2)
    assert len(kept) == 1 and kept[0][1] == 3 and kept[0][0].bounds[0] == 0.5
    assert len(vote([a, b, c], 1)) == 3
    assert vote([c, b, a], 2)[0][0].equals(kept[0][0])
