"""Budget invariants of the sequential simulator (integer cents) and a hand-simulated fixture."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from adalloc.economics import Econ
from adalloc.evaluate import policy_zoo, sequential_one_seed
from adalloc.pipeline import fit_bundle, split_bounds
from adalloc.policies import OrganicOnly
from adalloc.sequential import run_sequential


def tiny_econ(econ):
    z = np.zeros(3, dtype=np.int64)
    return dataclasses.replace(econ, cpc=np.array([0, 10, 25]), adops=z, svc_price=z, svc_direct=z,
                               svc_incentive=z, svc_support=z, budget_per_1k=z,
                               kind=np.array(["organic", "external_ad", "external_ad"]))


def test_hand_simulated_budget_fixture(econ):
    e = tiny_econ(econ)
    N = 8
    scores = np.tile([0.0, 2.0, 1.0], (N, 1))                    # prefer arm 1, then 2, then organic
    valid = np.zeros((N, 3), dtype=np.int8)
    valid[:, 1] = [1, 1, 0, 1, 1, 1, 1, 1]
    valid[:, 2] = 1
    res = run_sequential(np.zeros(N, dtype=np.int64), scores, valid, e, np.array([0, 30, 50]), lag=2,
                         flight_active=np.ones((1, 3), dtype=bool))
    assert list(res.arm) == [1, 1, 1, 1, 1, 2, 2, 2]
    assert list(res.billed) == [10, 10, 0, 10, 0, 25, 25, 0]
    cd = res.camp_day
    assert list(cd["raw_spend"][0]) == [0, 40, 75]
    assert list(cd["billed"][0]) == [0, 30, 50]
    assert list(cd["overspend"][0]) == [0, 10, 25]
    assert cd["shown"][0].sum() == N
    assert cd["raw_spend"].dtype == np.int64


@pytest.fixture(scope="module")
def run(cfg, world, econ, logs):
    tr, va = logs[logs["split"] == "train"], logs[logs["split"] == "val"]
    b = fit_bundle(tr, va, econ, cfg, "ridge")
    zoo = policy_zoo({"ridge": b})
    first = split_bounds(cfg)["test"][0]
    # tighten budgets so that they bind
    e = econ.repriced(budget_mult=0.2)
    summ, bud, mix = sequential_one_seed(1, cfg, world, e, zoo, first, 2)
    return summ, bud, mix, e, world, cfg, zoo, first


def test_budget_invariants(run):
    summ, bud, mix, e, world, cfg, zoo, first = run
    lag = max(5, int(round(cfg["sequential"]["spend_lag_share"] * cfg["data"]["opps_per_day"])))
    from adalloc.evaluate import _gen_traffic
    from adalloc.sequential import flight_matrix
    tr = _gen_traffic(world, cfg, 1, first, 2)
    day = tr.obs["day"].to_numpy()
    daily = e.daily_budgets(cfg["data"]["opps_per_day"])
    flight = flight_matrix(world.arms, np.unique(day))
    for name, (b, pol) in zoo.items():
        sc = pol.scores(tr.obs, tr.elig, None if b is None else b.predict(tr.obs))
        res = run_sequential(day, sc, tr.pot["valid"], e, daily, lag, flight)
        cd = res.camp_day
        ext = e.kind == "external_ad"
        assert (res.arm >= 0).all() and tr.elig[np.arange(len(day)), res.arm].all()      # eligible only
        assert (cd["billed"][:, ext] <= cd["budget"][:, ext]).all()                    # never bill above budget
        assert (cd["billed"][:, ext] == np.minimum(cd["raw_spend"][:, ext], cd["budget"][:, ext])).all()
        assert (cd["overspend"][:, ext] == np.maximum(0, cd["raw_spend"][:, ext] - cd["budget"][:, ext])).all()
        assert (cd["overspend"][:, ext] <= (lag + 1) * e.cpc[ext][None, :]).all()
        assert (cd["shown"].sum(1) == np.bincount(np.searchsorted(np.unique(day), day))).all()
        assert int(res.billed.sum()) == int(cd["billed"].sum())
        assert not cd["billed"][:, ~ext].any()                                         # only campaigns bill


def test_budget_sql_matches_simulator(run):
    summ, bud, *_ = run
    assert (bud["budget_utilization"].dropna().between(0, 1.0 + 1e-9)).all()
    assert (bud["overspend_cents"] >= 0).all()


def test_common_random_numbers_across_policies(cfg, world, econ, logs):
    """Same seed => same traffic and potential outcomes; a policy's result must not depend on
    which other policies are run next to it (no shared random state)."""
    from adalloc.evaluate import _gen_traffic
    first = split_bounds(cfg)["test"][0]
    t1, t2 = _gen_traffic(world, cfg, 4, first, 1), _gen_traffic(world, cfg, 4, first, 1)
    assert t1.obs.equals(t2.obs)
    assert all((t1.pot[k] == t2.pot[k]).all() for k in t1.pot)
    tr, va = logs[logs["split"] == "train"], logs[logs["split"] == "val"]
    b = fit_bundle(tr, va, econ, cfg, "ridge")
    alone, *_ = sequential_one_seed(4, cfg, world, econ, {"organic_only": (b, OrganicOnly())}, first, 1)
    both, *_ = sequential_one_seed(4, cfg, world, econ, {"organic_only": (b, OrganicOnly()),
                                                         "heuristic": (b, b.heuristic)}, first, 1)
    a = alone.set_index("policy").loc["organic_only"]
    c = both.set_index("policy").loc["organic_only"]
    assert a["net_eur_per_1k"] == c["net_eur_per_1k"] and a["early_exits"] == c["early_exits"]
    assert both.groupby("policy")["opportunities"].first().nunique() == 1
