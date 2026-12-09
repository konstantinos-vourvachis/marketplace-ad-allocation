import ast
from pathlib import Path

import numpy as np
import pytest

from adalloc import features
from adalloc.features import FEATURES, FORBIDDEN, Encoder, check_features
from adalloc.simulator import LATENT_COLS, TrafficGenerator, sample_log

SRC = Path(__file__).resolve().parents[1] / "src" / "adalloc"


def test_allowlist_is_disjoint_from_forbidden():
    assert not (set(FEATURES) & FORBIDDEN)
    assert not any(f.startswith(("lat_", "pot_", "exp_")) for f in FEATURES)
    check_features(FEATURES)


@pytest.mark.parametrize("col", ["net_cents", "early_exit", "propensity", "action", "day", "visitor_id",
                                 "lat_intent", "pot_org", "eligible_mask", "event_time", "gmv_cents"])
def test_forbidden_columns_are_rejected(col):
    with pytest.raises(ValueError):
        check_features(FEATURES + [col])


def test_observed_log_holds_no_simulator_only_columns(logs):
    assert not set(LATENT_COLS) & set(logs.columns)
    assert not [c for c in logs.columns if c.startswith(("lat_", "pot_", "exp_"))]


def test_training_modules_do_not_import_simulator_internals():
    banned = {"adalloc.simulator", "adalloc.sequential", "adalloc.evaluate", "adalloc.sweeps"}
    for mod in ("features", "models", "policies", "ope"):
        tree = ast.parse((SRC / f"{mod}.py").read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            assert not banned & set(names), (mod, names)


def test_features_do_not_depend_on_actions_or_outcomes(world, econ):
    """Decision-time context is identical whatever the logging policy did afterwards."""
    gen = TrafficGenerator(world, 5, 800, 3000)
    tr = gen.day(1)
    l1, l2 = sample_log(world, econ, tr, 1), sample_log(world, econ, tr, 2)
    assert (l1["action"] != l2["action"]).any()
    enc = Encoder().fit(l1)
    assert np.array_equal(enc.transform(l1), enc.transform(l2))
    assert l1[FEATURES].equals(l2[FEATURES])


def test_encoder_ignores_every_non_feature_column(logs):
    enc = Encoder().fit(logs.head(5000))
    a = enc.transform(logs.head(1000))
    b = logs.head(1000).copy()
    for c in set(b.columns) - set(FEATURES):
        if b[c].dtype.kind in "if":
            b[c] = np.random.default_rng(0).permutation(b[c].to_numpy())
    assert np.array_equal(a, enc.transform(b))


def test_fit_features_are_only_decision_time(logs):
    enc = Encoder().fit(logs.head(5000))
    assert all(n.split("=")[0] in FEATURES or n == "session_depth_z" for n in enc.names)
