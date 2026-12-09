"""Budget-constrained sequential simulator.

Every policy is run over the SAME opportunity stream and the SAME underlying random draws:
potential outcomes are pre-drawn per (opportunity, arm) in the simulator, so a policy only
selects which pre-drawn outcome is realized (common random numbers => paired comparisons).

Budget mechanics (integer cents)
  * each external campaign has a daily budget, reset every simulated day;
  * a campaign may be served only while its REPORTED spend < budget; spend reporting lags by
    `lag` opportunities, so overspend is possible but bounded by lag * cpc;
  * a valid click is billable only up to the budget: billed = min(cpc, budget - billed_so_far);
    clicks beyond the cap are delivered but not collectible ("overspend" = their cpc value);
  * ad-ops variable cost is incurred on every valid click, billable or not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adalloc.economics import Econ
from adalloc.world import EXTERNAL


@dataclass
class SeqResult:
    arm: np.ndarray             # [N] chosen arm
    billed: np.ndarray          # [N] collectible receipts (cents)
    camp_day: dict              # arrays [n_days, A]: budget, raw_spend, billed, overspend, shown, active


def run_sequential(day: np.ndarray, scores: np.ndarray, valid: np.ndarray, econ: Econ,
                   daily_budget: np.ndarray, lag: int, flight_active: np.ndarray) -> SeqResult:
    """day: [N] int, non-decreasing (opportunities in time order); scores: [N, A];
    valid: [N, A] pre-drawn billable-click outcomes; flight_active: [n_days, A] bool."""
    N, A = scores.shape
    is_ext = (econ.kind == EXTERNAL)
    cpc = econ.cpc.tolist()
    ext = is_ext.tolist()
    budget = daily_budget.tolist()
    order = np.argsort(-scores, axis=1, kind="stable")
    nfin = np.isfinite(scores).sum(1)
    assert (np.isfinite(scores[:, 0])).all(), "organic must always be a feasible fallback"
    days = np.unique(day)
    chosen = np.zeros(N, dtype=np.int64)
    billed_t = np.zeros(N, dtype=np.int64)
    nd = len(days)
    cd = {k: np.zeros((nd, A), dtype=np.int64) for k in ("budget", "raw_spend", "billed", "overspend", "shown")}
    cd["active"] = flight_active.copy()
    for di, d in enumerate(days):
        idx = np.flatnonzero(day == d)
        lo, n = idx[0], len(idx)
        pref = order[lo:lo + n].tolist()
        nf = nfin[lo:lo + n].tolist()
        vv = valid[lo:lo + n].tolist()
        rep = [0] * A          # reported (lagged) spend
        raw = [0] * A          # true raw spend
        billed = [0] * A
        shown = [0] * A
        ev_arm = [0] * n
        ev_amt = [0] * n
        out_arm = [0] * n
        out_bill = [0] * n
        for t in range(n):
            u = t - lag
            if u >= 0 and ev_amt[u]:
                rep[ev_arm[u]] += ev_amt[u]
            pr = pref[t]
            a = 0
            for j in range(nf[t]):
                c = pr[j]
                if ext[c] and rep[c] >= budget[c]:
                    continue
                a = c
                break
            out_arm[t] = a
            shown[a] += 1
            if ext[a] and vv[t][a]:
                amt = cpc[a]
                raw[a] += amt
                ev_arm[t], ev_amt[t] = a, amt
                b = max(0, min(amt, budget[a] - billed[a]))
                billed[a] += b
                out_bill[t] = b
        chosen[lo:lo + n] = out_arm
        billed_t[lo:lo + n] = out_bill
        cd["budget"][di] = daily_budget
        cd["raw_spend"][di] = raw
        cd["billed"][di] = billed
        cd["shown"][di] = shown
        cd["overspend"][di] = np.maximum(0, np.array(raw) - daily_budget) * is_ext
    return SeqResult(arm=chosen, billed=billed_t, camp_day=cd)


def flight_matrix(arms_df, days: np.ndarray) -> np.ndarray:
    st = arms_df["flight_start_day"].to_numpy()
    en = arms_df["flight_end_day"].to_numpy()
    return (days[:, None] >= st[None, :]) & (days[:, None] <= en[None, :])
