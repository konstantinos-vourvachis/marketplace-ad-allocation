import inspect

import pytest

from adalloc import pipeline
from adalloc.pipeline import assert_chronological, split_bounds


def test_split_bounds_contiguous(cfg):
    b = split_bounds(cfg)
    assert b["train"][1] == b["val"][0] and b["val"][1] == b["test"][0]
    assert b["train"][0] == 0


def test_logs_follow_bounds_and_time(cfg, logs):
    b = split_bounds(cfg)
    for name, (lo, hi) in b.items():
        d = logs[logs["split"] == name]
        assert d["day"].min() >= lo and d["day"].max() < hi
    tr, va, te = (logs[logs["split"] == s] for s in ("train", "val", "test"))
    assert_chronological(tr, va, te)
    assert tr["event_time"].max() < va["event_time"].min() < va["event_time"].max() < te["event_time"].min()


def test_overlap_is_rejected(logs):
    tr, va = logs[logs["split"] == "train"], logs[logs["split"] == "val"]
    with pytest.raises(AssertionError):
        assert_chronological(va, tr)


def test_tuning_cannot_see_the_test_period():
    params = list(inspect.signature(pipeline.fit_bundle).parameters)
    assert params[:2] == ["train", "val"] and "test" not in params
    src = inspect.getsource(pipeline.fit_bundle)
    assert "truth" not in src and "'test'" not in src and '"test"' not in src


def test_fit_bundle_rejects_reversed_splits(logs, econ, cfg):
    tr, va = logs[logs["split"] == "train"], logs[logs["split"] == "val"]
    with pytest.raises(AssertionError):
        pipeline.fit_bundle(va, tr, econ, cfg, "ridge")
