"""Assumption sweeps and failure cases. Every cell re-runs the full tune-on-validation
pipeline under what-if economics (user behaviour held fixed), then evaluates on fresh
sequential traffic with common random numbers across policies."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from adalloc.economics import Econ, expected_metrics
from adalloc.evaluate import _gen_traffic, sequential_one_seed, summarize_paired
from adalloc.pipeline import Bundle, fit_bundle, split_bounds
from adalloc.policies import OrganicOnly
from adalloc.world import EXTERNAL, INTERNAL, World


def _zoo(b: Bundle, extra: dict | None = None) -> dict:
    z = {"organic_only": (b, OrganicOnly()), "heuristic": (b, b.heuristic),
         "learned_ridge": (b, b.learned(paced=True)),
         "learned_ridge_no_pacing": (b, b.learned(paced=False))}
    z.update(extra or {})
    return z


def oracle_preference(world: World, cfg: dict, econ: Econ, seed: int, first_day: int, n_days: int) -> dict:
    """Simulator-truth view of the action choice WITHOUT guardrail or budgets: per opportunity,
    which of {organic, best external campaign, best internal promotion} has the highest true
    expected net contribution? Reports shares and the mean value of always taking each type."""
    tr = _gen_traffic(world, cfg, seed, first_day, n_days)
    em = expected_metrics(econ, tr.exp, tr.item_price)["net"]
    kind = econ.kind
    neg = -1e18
    ext = np.where(tr.elig & (kind == EXTERNAL)[None, :], em, neg).max(1)
    itn = np.where(tr.elig & (kind == INTERNAL)[None, :], em, neg).max(1)
    org = em[:, 0]
    best = np.argmax(np.column_stack([org, ext, itn]), axis=1)
    paid_best = np.maximum(ext, itn)
    surf = tr.obs["surface"].to_numpy()
    out = dict(oracle_share_organic=float((best == 0).mean()), oracle_share_external=float((best == 1).mean()),
               oracle_share_internal=float((best == 2).mean()),
               oracle_ext_minus_int_eur_per_1k=float(np.mean(np.where(ext > neg, ext, org) - np.where(itn > neg, itn, org)) * 10),
               oracle_best_paid_minus_organic_eur_per_1k=float(np.mean(np.maximum(paid_best, org) - org) * 10))
    for s in np.unique(surf):
        m = surf == s
        out[f"oracle_share_external_{s}"] = float((best[m] == 1).mean())
        out[f"oracle_share_internal_{s}"] = float((best[m] == 2).mean())
    return out


def _ci(x: np.ndarray) -> tuple[float, float, float]:
    n = len(x)
    m = float(np.mean(x))
    if n < 2:
        return m, float("nan"), float("nan")
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    t = stats.t.ppf(0.975, n - 1)
    return m, m - t * se, m + t * se


def _eval_cell(cell: dict, econ_cell: Econ, bundle: Bundle, world: World, cfg: dict) -> list[dict]:
    b = split_bounds(cfg)
    seeds = [cfg["sequential"]["seed_base"] + 500 + i for i in range(cfg["sweeps"]["seeds"])]
    zoo = _zoo(bundle)
    sums, buds = [], []
    for sd in seeds:
        s, bu, _ = sequential_one_seed(sd, cfg, world, econ_cell, zoo, b["test"][0], cfg["sequential"]["days"])
        sums.append(s)
        buds.append(bu)
    tab = summarize_paired(pd.concat(sums), pd.concat(buds), cfg, econ_cell)
    orc = oracle_preference(world, cfg, econ_cell, seeds[0], b["test"][0], cfg["sequential"]["days"])
    rows = []
    for _, r in tab.iterrows():
        rows.append(dict(**cell, policy=r["policy"], n_seeds=r["n_seeds"], net_eur_per_1k=r["net_eur_per_1k"],
                         net_vs_heuristic=r["net_eur_per_1k_vs_heuristic"],
                         net_vs_heuristic_ci_lo=r["net_eur_per_1k_vs_heuristic_ci_lo"],
                         net_vs_heuristic_ci_hi=r["net_eur_per_1k_vs_heuristic_ci_hi"],
                         net_vs_organic=r["net_eur_per_1k_vs_organic"],
                         net_vs_organic_ci_lo=r["net_eur_per_1k_vs_organic_ci_lo"],
                         net_vs_organic_ci_hi=r["net_eur_per_1k_vs_organic_ci_hi"],
                         exit_increase_vs_organic=r["exit_increase_vs_organic"],
                         share_organic=r["share_organic"], share_external=r["share_external"],
                         share_internal=r["share_internal"], budget_utilization=r["budget_utilization"],
                         overspend_cents=r["overspend_cents"], lam=bundle.lam,
                         heuristic_min_depth=bundle.heuristic.min_depth, heuristic_rate=bundle.heuristic.rate,
                         **orc))
    return rows


def run_assumption_sweeps(cfg: dict, world: World, econ: Econ, train: pd.DataFrame, val: pd.DataFrame,
                          base: Bundle) -> tuple[pd.DataFrame, pd.DataFrame]:
    sw = cfg["sweeps"]

    def job(cell):
        e = econ.repriced(cell.get("partner_price_mult", 1.0), cell.get("service_margin_mult", 1.0),
                          budget_mult=cell.get("budget_mult", 1.0))
        b = fit_bundle(train, val, e, cfg, "ridge", reuse=base)
        return _eval_cell(cell, e, b, world, cfg)

    grid = [dict(partner_price_mult=p, service_margin_mult=m)
            for p, m in itertools.product(sw["partner_price_mult"], sw["service_margin_mult"])]
    bud = [dict(budget_mult=m) for m in sw.get("budget_mult", [])]
    nj = cfg["sequential"]["n_jobs"]
    g = Parallel(n_jobs=nj)(delayed(job)(c) for c in grid)
    bu = Parallel(n_jobs=nj)(delayed(job)(c) for c in bud) if bud else []
    flat = lambda xs: pd.DataFrame([r for rows in xs for r in rows])  # noqa: E731
    return flat(g), flat(bu) if bu else pd.DataFrame()


def run_learning_curve(cfg: dict, world: World, econ: Econ, train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Failure case: how much logged data does the learned policy need before it beats the
    heuristic and organic-only? Models, lambda and heuristic are re-tuned for every size."""
    b = split_bounds(cfg)
    seeds = [cfg["sequential"]["seed_base"] + 800 + i for i in range(cfg["failure"]["seeds"])]

    def job(n_days: int):
        tr = train[train["day"] < n_days]
        bundles = {"ridge": fit_bundle(tr, val, econ, cfg, "ridge"), "gbm": fit_bundle(tr, val, econ, cfg, "gbm")}
        r, g = bundles["ridge"], bundles["gbm"]
        zoo = {"organic_only": (r, OrganicOnly()), "heuristic": (r, r.heuristic),
               "learned_ridge": (r, r.learned(paced=True)), "learned_gbm": (g, g.learned(paced=False))}
        sums, buds = [], []
        for sd in seeds:
            s, bu, _ = sequential_one_seed(sd, cfg, world, econ, zoo, b["test"][0], cfg["sequential"]["days"])
            sums.append(s)
            buds.append(bu)
        tab = summarize_paired(pd.concat(sums), pd.concat(buds), cfg, econ)
        tab["train_days"] = n_days
        tab["train_rows"] = len(tr)
        tab["lam"] = tab["policy"].map({"learned_ridge": r.lam, "learned_gbm": g.lam})
        return tab

    nj = cfg["sequential"]["n_jobs"]
    parts = Parallel(n_jobs=nj)(delayed(job)(n) for n in cfg["failure"]["train_days"])
    return pd.concat(parts, ignore_index=True)
