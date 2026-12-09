"""Off-policy estimators against a fixture with hand-calculated answers, plus a simulator check."""
import numpy as np
import pandas as pd
import pytest

from adalloc import ope, sqlmetrics
from adalloc.economics import expected_metrics
from adalloc.features import elig_from_mask
from adalloc.models import OutcomeModels
from adalloc.pipeline import ope_policy, targets
from adalloc.policies import OrganicOnly, choose

# rows: logged arm, p, y | target arm  |  visitor
Y = np.array([10.0, 4.0, 0.0, 6.0])
P = np.array([0.5, 0.25, 0.25, 0.5])
LOGGED = np.array([0, 1, 1, 0])
TARGET = np.array([0, 1, 0, 1])
VIS = np.array([1, 1, 2, 2])
QT = np.array([8.0, 5.0, 7.0, 3.0])
QL = np.array([9.0, 5.0, 2.0, 3.0])


def test_hand_calculated_estimates():
    r = ope.estimate(Y, P, LOGGED, TARGET, QT, QL, VIS)
    assert r["ipw"] == pytest.approx(9.0)                 # (10/.5 + 4/.25)/4
    assert r["snips"] == pytest.approx(6.0)               # 36 / (2 + 4)
    assert r["dr"] == pytest.approx(5.25)                 # (10 + 1 + 7 + 3)/4
    assert r["dm"] == pytest.approx(5.75)
    assert r["ess"] == pytest.approx(36 / 20)             # (2+4)^2 / (4+16)
    assert r["matched_share"] == pytest.approx(0.5)
    assert r["max_weight"] == pytest.approx(4.0)
    assert r["min_propensity_matched"] == pytest.approx(0.25)
    # cluster-robust SE of mean([20,16,0,0]): clusters sums of deviations +18 / -18, G=2 -> 9
    assert r["ipw_se"] == pytest.approx(9.0)


def test_sql_ope_matches_python_fixture():
    rows = pd.DataFrame(dict(policy="p", y=Y, p=P, logged_arm=LOGGED, target_arm=TARGET, q_target=QT, q_logged=QL))
    s = sqlmetrics.ope_sql(rows).iloc[0]
    assert s["ipw"] == pytest.approx(9.0) and s["snips"] == pytest.approx(6.0)
    assert s["dr"] == pytest.approx(5.25) and s["ess"] == pytest.approx(1.8)
    assert s["n_matched"] == 2 and s["min_matched_propensity"] == pytest.approx(0.25)


def test_budget_sql_hand_fixture():
    cd = pd.DataFrame(dict(seed=1, policy="p", arm=[1, 2], day=0, budget_cents=[30, 50], raw_spend_cents=[40, 75],
                           billed_cents=[30, 50], overspend_cents=[10, 25], active=True))
    r = sqlmetrics.budget_summary(cd).iloc[0]
    assert r["budget_utilization"] == pytest.approx(80 / 80)
    assert r["overspend_cents"] == 35 and r["exhausted_campaign_days"] == 2
    assert r["overspend_share_of_raw"] == pytest.approx(35 / 115)


def test_ipw_unbiased_for_organic_policy_on_simulator(logs, data_dir, econ, world):
    """On randomized logs the IPW/DR value of organic-only must agree with simulator truth."""
    from adalloc.pipeline import load_truth
    test = logs[logs["split"] == "test"].reset_index(drop=True)
    truth = load_truth(data_dir)
    assert (truth["opp_id"].to_numpy() == test["opp_id"].to_numpy()).all()
    A = world.n_arms
    elig = elig_from_mask(test["eligible_mask"], A)
    tgt = choose(OrganicOnly().scores(test, elig))
    y = targets(test, econ)["net"]
    zeros = np.zeros(len(test))
    est = ope.estimate(y, test["propensity"].to_numpy(), test["action"].to_numpy(), tgt, zeros, zeros,
                       test["visitor_id"].to_numpy())
    true = truth["net_a0"].mean()
    assert abs(est["ipw"] - true) < 4 * est["ipw_se"]


def test_overlap_diagnostics_are_sane(logs):
    t = logs[logs["split"] == "test"]
    m = (t["action"] == 0).to_numpy().astype(float)
    d = ope.overlap_diagnostics(m, t["propensity"].to_numpy())
    assert 0 < d["ess"] <= d["n_matched"] and d["min_propensity_matched"] > 0
