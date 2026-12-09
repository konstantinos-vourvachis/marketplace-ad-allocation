"""Held-out evaluation. This is the only code (with sweeps/validate) allowed to touch the
simulator and its truth: it opens the test period AFTER policies were frozen.

Question 1  (row-wise, fixed unconstrained policies): IPW / SNIPS / DR on the randomized
            test logs, with overlap diagnostics, visitor-clustered SEs and agreement with the
            simulator's known values.
Question 2  (budgeted, sequential): same traffic + same random draws for every policy,
            >= 20 independent seeds, paired differences."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from adalloc import ope, sqlmetrics
from adalloc.economics import Econ, expected_metrics, money
from adalloc.features import elig_from_mask
from adalloc.pipeline import Bundle, HashedHeuristic, ope_policy, targets
from adalloc.policies import MetricGreedy, OrganicOnly, choose
from adalloc.sequential import flight_matrix, run_sequential
from adalloc.simulator import TrafficGenerator
from adalloc.world import World

def _z(err: float, se: float) -> float:
    return float(err / se) if se and np.isfinite(se) and se > 0 else float("nan")


OPE_METRICS = ["net", "exit", "receipts", "click", "gmv"]
UNIT = {"net": 10.0, "exit": 1000.0, "receipts": 10.0, "click": 1000.0, "gmv": 10.0}  # cents/opp -> EUR per 1k, or count per 1k
UNIT_NAME = {"net": "EUR per 1k opps", "exit": "per 1k opps", "receipts": "EUR per 1k opps",
             "click": "per 1k opps", "gmv": "EUR per 1k opps"}


def policy_zoo(bundles: dict[str, Bundle], include_diagnostics: bool = True) -> dict[str, tuple[Bundle, object]]:
    """name -> (bundle whose predictions the policy uses, policy object). Frozen after tuning."""
    r = bundles["ridge"]
    z = {"organic_only": (r, OrganicOnly()), "heuristic": (r, r.heuristic)}
    z["learned_ridge"] = (r, r.learned(paced=True))
    z["learned_ridge_no_pacing"] = (r, r.learned(paced=False))
    if "direct" in bundles:
        z["learned_direct_ridge"] = (bundles["direct"], bundles["direct"].learned(paced=False))
    if "gbm" in bundles:
        z["learned_gbm"] = (bundles["gbm"], bundles["gbm"].learned(paced=False))
    if include_diagnostics:
        z["max_clicks"] = (r, MetricGreedy("click"))
        z["max_receipts"] = (r, MetricGreedy("receipts"))
        z["max_gmv"] = (r, MetricGreedy("gmv"))
    return z


# ======================= Question 1: row-wise OPE of fixed policies ==========================
def run_ope(test: pd.DataFrame, truth: pd.DataFrame, bundles: dict[str, Bundle], econ: Econ,
            n_arms: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (estimates table, paired differences vs heuristic table)."""
    elig = elig_from_mask(test["eligible_mask"], n_arms)
    y_all = targets(test, econ)
    assert (truth["opp_id"].to_numpy() == test["opp_id"].to_numpy()).all()
    tvals = {m: np.column_stack([truth[f"{m}_a{a}"].to_numpy() for a in range(n_arms)])
             for m in ["net", "exit", "receipts", "clicks", "gmv"]}
    tvals["click"] = tvals.pop("clicks")
    rows, psi_cache = [], {}
    cluster = test["visitor_id"].to_numpy()
    preds_cache = {}
    for name, (b, pol) in policy_zoo(bundles).items():
        pk = id(b)
        if pk not in preds_cache:
            preds_cache[pk] = b.predict(test)
        preds = preds_cache[pk]
        scores = pol.scores(test, elig, preds)
        tgt = choose(scores)
        mix = np.bincount(tgt, minlength=n_arms) / len(tgt)
        for m in OPE_METRICS:
            est = ope_policy(test, y_all, preds, scores, m)
            truth_val = float(tvals[m][np.arange(len(tgt)), tgt].mean())
            u = UNIT[m]
            psi_cache[(name, m)] = est["psi_dr"]
            rows.append(dict(
                policy=name, metric=m, unit=UNIT_NAME[m], n=est["n"], n_matched=est["n_matched"],
                matched_share=est["matched_share"], ess=est["ess"], ess_share_of_n=est["ess_share_of_n"],
                min_propensity_matched=est["min_propensity_matched"], max_weight=est["max_weight"],
                thin_support_share=est["thin_support_share"],
                ipw=est["ipw"] * u, ipw_se=est["ipw_se"] * u, snips=est["snips"] * u, snips_se=est["snips_se"] * u,
                dr=est["dr"] * u, dr_se=est["dr_se"] * u, dm=est["dm"] * u,
                truth=truth_val * u,
                ipw_err_in_se=_z(est["ipw"] - truth_val, est["ipw_se"]),
                snips_err_in_se=_z(est["snips"] - truth_val, est["snips_se"]),
                dr_err_in_se=_z(est["dr"] - truth_val, est["dr_se"]),
                dm_err_in_se=_z(est["dm"] - truth_val, est["dm_se"]),
                dr_covers_truth=bool(abs(est["dr"] - truth_val) <= 1.96 * est["dr_se"]),
                ipw_covers_truth=bool(abs(est["ipw"] - truth_val) <= 1.96 * est["ipw_se"]),
                share_organic=mix[0], share_external=mix[[a for a in range(n_arms) if econ.kind[a] == "external_ad"]].sum(),
                share_internal=mix[[a for a in range(n_arms) if econ.kind[a] == "internal_promo"]].sum()))
    est_df = pd.DataFrame(rows)
    drows = []
    for name in est_df["policy"].unique():
        for m in OPE_METRICS:
            for ref in ("heuristic", "organic_only"):
                if name == ref:
                    continue
                d, se = ope.diff_se(psi_cache[(name, m)], psi_cache[(ref, m)], cluster)
                drows.append(dict(policy=name, versus=ref, metric=m, dr_diff=d * UNIT[m], dr_diff_se=se * UNIT[m],
                                  ci_lo=(d - 1.96 * se) * UNIT[m], ci_hi=(d + 1.96 * se) * UNIT[m]))
    return est_df, pd.DataFrame(drows)


# ======================= Question 2: sequential, budget-constrained ==========================
@dataclass
class SeqSpec:
    seed: int
    cfg: dict
    world: World
    econ: Econ
    zoo: dict
    oracle_lambda: float | None = None


def _gen_traffic(world: World, cfg: dict, seed: int, first_day: int, n_days: int):
    d = cfg["data"]
    gen = TrafficGenerator(world, seed, d["opps_per_day"], int(d["visitors_per_daily_opp"] * d["opps_per_day"]))
    return gen.days(first_day, n_days)


def sequential_one_seed(seed: int, cfg: dict, world: World, econ: Econ, zoo: dict,
                        first_day: int, n_days: int, oracle_lambda: float | None = None,
                        arms_tbl=None, econ_tbl=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every policy in `zoo` on one fresh traffic stream. Returns (summary, budget, mix)."""
    tr = _gen_traffic(world, cfg, seed, first_day, n_days)
    N, A = tr.elig.shape
    day = tr.obs["day"].to_numpy()
    days = np.unique(day)
    daily = econ.daily_budgets(cfg["data"]["opps_per_day"])
    lag = max(5, int(round(cfg["sequential"]["spend_lag_share"] * cfg["data"]["opps_per_day"])))
    flight = flight_matrix(world.arms, days)
    preds_cache, ev_frames, camp_frames = {}, [], []
    zoo = dict(zoo)
    if oracle_lambda is not None:
        em = expected_metrics(econ, tr.exp, tr.item_price)
        zoo["oracle_reference"] = (None, _OracleScores(em, oracle_lambda))
    for name, (b, pol) in zoo.items():
        if b is None:
            scores = pol.scores(tr.obs, tr.elig, None)
        else:
            if id(b) not in preds_cache:
                preds_cache[id(b)] = b.predict(tr.obs)
            scores = pol.scores(tr.obs, tr.elig, preds_cache[id(b)])
        res = run_sequential(day, scores, tr.pot["valid"], econ, daily, lag, flight)
        a = res.arm
        take = lambda k: tr.pot[k][np.arange(N), a].astype(np.int64)  # noqa: E731
        org = take("org")
        ev = pd.DataFrame(dict(seed=seed, policy=name, opp_id=tr.obs["opp_id"].to_numpy(), arm=a,
                               click=take("click"), valid_click=take("valid"), svc_conv=take("svc"),
                               org_purchase=org, gmv_cents=org * tr.item_price, early_exit=take("exit"),
                               billed_cents=res.billed))
        ev_frames.append(ev)
        cd = res.camp_day
        di, ai = np.meshgrid(np.arange(len(days)), np.arange(A), indexing="ij")
        camp_frames.append(pd.DataFrame(dict(
            seed=seed, policy=name, arm=ai.ravel(), day=days[di.ravel()], budget_cents=cd["budget"].ravel(),
            raw_spend_cents=cd["raw_spend"].ravel(), billed_cents=cd["billed"].ravel(),
            overspend_cents=cd["overspend"].ravel(), shown=cd["shown"].ravel(), active=cd["active"].ravel())))
    events = pd.concat(ev_frames, ignore_index=True)
    camp = pd.concat(camp_frames, ignore_index=True)
    arms_tbl = econ.arm_table(world.arm_names()) if arms_tbl is None else arms_tbl
    econ_tbl = econ.global_table() if econ_tbl is None else econ_tbl
    summ = sqlmetrics.policy_summary(events, arms_tbl, econ_tbl)
    bud = sqlmetrics.budget_summary(camp[camp["arm"].isin(np.flatnonzero(econ.kind == "external_ad"))])
    mix = (events.groupby(["seed", "policy", "arm"]).size().rename("n").reset_index())
    return summ, bud, mix


class _OracleScores:
    """Reference only: uses the simulator's true expected values (never available in practice)."""
    name = "oracle_reference"

    def __init__(self, em, lam):
        self.s = em["net"] - lam * em["exit"]

    def scores(self, df, elig, preds):
        return np.where(elig, self.s, -np.inf)


def summarize_paired(summ: pd.DataFrame, bud: pd.DataFrame, cfg: dict, econ: Econ,
                     baseline: str = "heuristic") -> pd.DataFrame:
    """Aggregate per-seed rows into a policy table with paired differences and t-intervals."""
    g = cfg["guardrail"]["max_relative_exit_increase"]
    s = summ.merge(bud, on=["seed", "policy"], how="left")
    org = s[s["policy"] == "organic_only"].set_index("seed")
    base = s[s["policy"] == baseline].set_index("seed")
    metrics = ["net_eur_per_1k", "ad_receipts_eur_per_1k", "marketplace_margin_eur_per_1k",
               "service_margin_eur_per_1k", "variable_cost_eur_per_1k", "gmv_eur_per_1k",
               "early_exits_per_1k", "clicks_per_1k", "share_organic", "share_external",
               "share_internal", "budget_utilization", "overspend_cents", "overspend_share_of_raw",
               "exhausted_campaign_days"]
    out = []
    for pol, d in s.groupby("policy"):
        d = d.set_index("seed").sort_index()
        n = len(d)
        row = dict(policy=pol, n_seeds=n, opportunities_total=int(d["opportunities"].sum()),
                   early_exits_total=int(d["early_exits"].sum()), clicks_total=int(d["clicks"].sum()),
                   organic_orders_total=int(d["organic_orders"].sum()),
                   service_conversions_total=int(d["service_conversions"].sum()),
                   valid_external_clicks_total=int(d["valid_external_clicks"].sum()))
        tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
        for m in metrics:
            v = d[m].astype(float)
            row[m] = v.mean()
            row[m + "_ci_lo"] = v.mean() - tcrit * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            row[m + "_ci_hi"] = v.mean() + tcrit * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        for tag, ref in (("vs_heuristic", base), ("vs_organic", org)):
            diff = (d["net_eur_per_1k"] - ref["net_eur_per_1k"].reindex(d.index)).astype(float)
            row[f"net_eur_per_1k_{tag}"] = diff.mean()
            se = diff.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            row[f"net_eur_per_1k_{tag}_se"] = se
            row[f"net_eur_per_1k_{tag}_ci_lo"] = diff.mean() - tcrit * se
            row[f"net_eur_per_1k_{tag}_ci_hi"] = diff.mean() + tcrit * se
            row[f"seeds_better_{tag}"] = int((diff > 0).sum())
        ratio = d["early_exits_per_1k"] / org["early_exits_per_1k"].reindex(d.index) - 1
        row["exit_increase_vs_organic"] = ratio.mean()
        row["exit_increase_vs_organic_ci_lo"] = ratio.mean() - tcrit * ratio.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        row["exit_increase_vs_organic_ci_hi"] = ratio.mean() + tcrit * ratio.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        row["guardrail_target"] = g
        row["seeds_within_guardrail"] = int((ratio <= g).sum())
        out.append(row)
    return pd.DataFrame(out)
