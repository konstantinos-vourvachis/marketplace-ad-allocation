"""Accounting identities and hand-calculated fixture (amounts in euro cents)."""
import numpy as np
import pandas as pd

from adalloc import sqlmetrics
from adalloc.economics import money
from adalloc.simulator import TrafficGenerator


def fixture_events():
    # arms: 0 organic | 1 ext_insure_vehicles (cpc 90, adops 7) | 7 int_item_boost
    #       (price 249, direct 20, incentive 40, support 10). fee 5%+50, payment 1.5%+20, support 15
    return pd.DataFrame(dict(
        opp_id=[1, 2, 3, 4, 5], arm=[1, 0, 7, 1, 7], valid_click=[1, 0, 0, 1, 0],
        svc_conv=[0, 0, 1, 0, 1], org_purchase=[0, 1, 0, 1, 1], gmv_cents=[0, 2000, 0, 1801, 1000]))


# hand calculation:
# 1: receipts 90, var 7                              -> net 83
# 2: fee 100+50=150, pay 30+20=50 -> mkt 100, support 15           -> net 85
# 3: svc 249-20=229, var 40+10=50                    -> net 179
# 4: receipts 90, fee 90+50=140 (1801*5%=90.05 floors), pay 27+20=47 -> mkt 93, var 7+15 -> net 161
# 5: svc 229, fee 50+50=100, pay 15+20=35 -> mkt 65, var 50+15=65   -> net 229
EXPECTED = dict(
    ad_receipts_cents=[90, 0, 0, 90, 0], marketplace_margin_cents=[0, 100, 0, 93, 65],
    service_margin_cents=[0, 0, 229, 0, 229], variable_cost_cents=[7, 15, 50, 22, 65],
    net_cents=[83, 85, 179, 161, 229])


def test_hand_calculated_money(econ):
    e = fixture_events()
    m = money(econ, e.arm, e.valid_click, e.svc_conv, e.org_purchase, e.gmv_cents)
    for k, v in EXPECTED.items():
        assert list(m[k]) == v, k


def test_identities(econ):
    e = fixture_events()
    m = money(econ, e.arm, e.valid_click, e.svc_conv, e.org_purchase, e.gmv_cents)
    assert (m["net_cents"] == m["ad_receipts_cents"] + m["marketplace_margin_cents"]
            + m["service_margin_cents"] - m["variable_cost_cents"]).all()
    assert (m["promo_contribution_cents"] + m["org_margin_cents"] == m["net_cents"]).all()
    assert all(v.dtype == np.int64 for v in m.values())


def test_gmv_is_not_revenue(econ):
    """Doubling the transaction value changes net only through the fee margin."""
    one = money(econ, [0], [0], [0], [1], [2000])
    two = money(econ, [0], [0], [0], [1], [4000])
    assert one["net_cents"][0] == 85
    assert two["net_cents"][0] == 155           # fee 250 - pay 80 - support 15, not +2000
    assert two["net_cents"][0] - one["net_cents"][0] < 2000 * 0.05


def test_sql_matches_python_on_fixture(econ, world):
    e = fixture_events()
    e["billed_cents"] = EXPECTED["ad_receipts_cents"]
    out = sqlmetrics.event_money(e, econ.arm_table(world.arm_names()), econ.global_table()).sort_values("opp_id")
    for k, v in EXPECTED.items():
        assert list(out[k]) == v, k


def test_sql_matches_python_on_log(logs, econ, world):
    d = logs.head(20000).copy()
    ev = d.rename(columns={"action": "arm"})[["opp_id", "arm", "valid_click", "svc_conv", "org_purchase", "gmv_cents"]]
    ev["billed_cents"] = d["ad_receipts_cents"].to_numpy()
    out = sqlmetrics.event_money(ev, econ.arm_table(world.arm_names()), econ.global_table()).sort_values("opp_id")
    d = d.sort_values("opp_id")
    for k in EXPECTED:
        assert (out[k].to_numpy() == d[k].to_numpy()).all(), k


def test_logged_net_identity(logs):
    assert (logs["net_cents"] == logs["ad_receipts_cents"] + logs["marketplace_margin_cents"]
            + logs["service_margin_cents"] - logs["variable_cost_cents"]).all()
    assert (logs.loc[logs["org_purchase"] == 0, "gmv_cents"] == 0).all()
    assert (logs.loc[logs["action"] == 0, "ad_receipts_cents"] == 0).all()
    assert (logs.loc[logs["action"] == 0, "service_margin_cents"] == 0).all()


def test_cannibalization_exists_and_never_creates_purchases(world, cfg):
    gen = TrafficGenerator(world, 3, 10000, 40000)
    tr = gen.days(0, 10)
    e_org = tr.exp["org"]
    for a in range(1, world.n_arms):
        m = tr.elig[:, a]
        if m.any():                                  # analytic: a promotion never raises organic purchases
            assert (e_org[m, a] <= e_org[m, 0] + 1e-12).all()
    # realized displacement: a click on an external ad where the organic result would have sold
    displaced = 0
    for a in range(1, 7):
        displaced += int(((tr.pot["click"][:, a] == 1) & (tr.pot["org"][:, 0] == 1) & (tr.pot["org"][:, a] == 0)).sum())
    assert displaced > 0


def test_generation_is_deterministic(world):
    a = TrafficGenerator(world, 11, 800, 3000).day(2)
    b = TrafficGenerator(world, 11, 800, 3000).day(2)
    assert a.obs.equals(b.obs)
    assert (a.pot["org"] == b.pot["org"]).all()
