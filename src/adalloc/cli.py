"""Command line: python -m adalloc {generate,run,report} --config configs/<ci|full>.yaml"""
from __future__ import annotations

import argparse
import hashlib
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from adalloc import __version__, report
from adalloc.economics import Econ
from adalloc.evaluate import (policy_zoo, run_ope, sequential_one_seed, summarize_paired)
from adalloc.pipeline import (assert_chronological, fit_bundle, generate, load_logs, load_truth,
                              make_world, save_json, split_bounds)
from adalloc.sweeps import run_assumption_sweeps, run_learning_curve
from adalloc.world import load_config

warnings.filterwarnings("ignore", category=FutureWarning)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_generate(cfg: dict, data_dir: Path) -> None:
    generate(cfg, data_dir)


def cmd_run(cfg: dict, data_dir: Path, out: Path, regenerate: bool, write_docs: bool) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if regenerate or not (data_dir / "logs.duckdb").exists():
        _log("generating exploration logs")
        generate(cfg, data_dir)
    world, econ = make_world(cfg), None
    econ = Econ.from_world(world)
    df = load_logs(data_dir)
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    assert_chronological(train, val, df[df["split"] == "test"])
    _log(f"logs: train={len(train):,} val={len(val):,} test={(df['split'] == 'test').sum():,} rows")

    # ---- 1. fit + tune on TRAIN/VALIDATION only, then freeze ------------------------------------
    bundles = {}
    for kind in ("ridge", "direct", "gbm"):
        _log(f"fitting and tuning '{kind}' models (train/validation only)")
        bundles[kind] = fit_bundle(train, val, econ, cfg, kind)
    tuning = {k: b.summary() for k, b in bundles.items()}
    tuning["ridge_validation_frontier"] = bundles["ridge"].frontier
    tuning["heuristic_validation_grid"] = bundles["ridge"].heuristic_grid
    tuning["guardrail"] = dict(cfg["guardrail"], note="business target, not an observed outcome")
    tuning["splits"] = {k: list(v) for k, v in split_bounds(cfg).items()}
    save_json(tuning, out / "tuning.json")
    _log(f"frozen: lambda={bundles['ridge'].lam} heuristic=(min_depth={bundles['ridge'].heuristic.min_depth}, "
         f"rate={bundles['ridge'].heuristic.rate})")

    # ---- 2. TEST PERIOD OPENS HERE ----------------------------------------------------------------
    test = df[df["split"] == "test"].reset_index(drop=True)
    truth = load_truth(data_dir)
    _log("question 1: row-wise OPE of fixed policies on randomized test logs")
    est, diff = run_ope(test, truth, bundles, econ, world.n_arms)
    est.to_csv(out / "ope_estimates.csv", index=False, float_format="%.6g")
    diff.to_csv(out / "ope_differences.csv", index=False, float_format="%.6g")

    _log("question 2: sequential budget-constrained simulation")
    zoo = policy_zoo(bundles)
    sq = cfg["sequential"]
    seeds = [sq["seed_base"] + i for i in range(sq["seeds"])]
    first = split_bounds(cfg)["test"][0]
    res = Parallel(n_jobs=sq["n_jobs"])(
        delayed(sequential_one_seed)(s, cfg, world, econ, zoo, first, sq["days"], bundles["ridge"].lam)
        for s in seeds)
    summ = pd.concat([r[0] for r in res], ignore_index=True)
    bud = pd.concat([r[1] for r in res], ignore_index=True)
    mix = pd.concat([r[2] for r in res], ignore_index=True)
    summ.merge(bud, on=["seed", "policy"]).to_csv(out / "seed_level.csv", index=False, float_format="%.6g")
    table = summarize_paired(summ, bud, cfg, econ)
    table.to_csv(out / "policy_comparison.csv", index=False, float_format="%.6g")
    names = world.arm_names()
    mixt = mix.groupby(["policy", "arm"])["n"].sum().reset_index()
    mixt["share"] = mixt["n"] / mixt.groupby("policy")["n"].transform("sum")
    mixt["action"] = mixt["arm"].map(dict(enumerate(names)))
    mixt.to_csv(out / "action_mix.csv", index=False, float_format="%.6g")

    # same seeds with effectively unlimited budgets: what row-wise OPE implicitly assumes
    _log("budget effect: same seeds, unconstrained budgets")
    econ_u = econ.repriced(budget_mult=1000)
    resu = Parallel(n_jobs=sq["n_jobs"])(
        delayed(sequential_one_seed)(s, cfg, world, econ_u, zoo, first, sq["days"]) for s in seeds)
    summ_u = pd.concat([r[0] for r in resu], ignore_index=True)
    m = summ.merge(summ_u, on=["seed", "policy"], suffixes=("", "_unconstrained"))
    be = []
    for pol, d in m.groupby("policy"):
        diffv = (d["net_eur_per_1k"] - d["net_eur_per_1k_unconstrained"]).to_numpy()
        se = diffv.std(ddof=1) / np.sqrt(len(diffv))
        be.append(dict(policy=pol, net_budgeted=d["net_eur_per_1k"].mean(),
                       net_unconstrained=d["net_eur_per_1k_unconstrained"].mean(),
                       budget_effect=diffv.mean(), budget_effect_se=se, n_seeds=len(diffv)))
    pd.DataFrame(be).to_csv(out / "budget_effect.csv", index=False, float_format="%.6g")

    # ---- 3. assumption sweeps + failure cases ------------------------------------------------------
    _log("assumption sweeps (partner price x service margin; budget tightness)")
    grid, bgrid = run_assumption_sweeps(cfg, world, econ, train, val, bundles["ridge"])
    grid.to_csv(out / "sweep_grid.csv", index=False, float_format="%.6g")
    if len(bgrid):
        bgrid.to_csv(out / "sweep_budget.csv", index=False, float_format="%.6g")
    _log("failure case: learning curve over logged-data volume")
    lc = run_learning_curve(cfg, world, econ, train, val)
    lc.to_csv(out / "failure_learning_curve.csv", index=False, float_format="%.6g")

    meta = dict(
        project_version=__version__, config=cfg["name"], config_path=cfg["_path"],
        config_sha256=hashlib.sha256(Path(cfg["_path"]).read_bytes()).hexdigest()[:16],
        world_sha256=hashlib.sha256(Path(cfg["world_file"]).read_bytes()).hexdigest()[:16],
        python=platform.python_version(), platform=platform.platform(),
        packages={k: __import__(k).__version__ for k in ("numpy", "pandas", "duckdb", "sklearn", "scipy")},
        data_seed=cfg["seed"], evaluation_seeds=seeds,
        log_rows={k: int(v) for k, v in df["split"].value_counts().items()},
        runtime_seconds=round(time.time() - t0, 1),
        n_jobs=sq["n_jobs"])
    save_json(meta, out / "metadata.json")
    _log("building figures, memo and README tables from saved results")
    report.build(cfg, out, write_docs=write_docs)
    _log(f"done in {time.time() - t0:.0f}s -> {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="adalloc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--data-dir", default=None, help="bulk generated logs (git-ignored)")
        p.add_argument("--out", default=None, help="results directory")
        if name == "run":
            p.add_argument("--regenerate", action="store_true")
            p.add_argument("--no-docs", action="store_true", help="do not rewrite README/memo")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    data_dir = Path(a.data_dir or f"data/{cfg['name']}")
    out = Path(a.out or ("results" if cfg["name"] == "full" else f"outputs/{cfg['name']}"))
    if a.cmd == "generate":
        cmd_generate(cfg, data_dir)
    elif a.cmd == "run":
        cmd_run(cfg, data_dir, out, a.regenerate, write_docs=not a.no_docs and cfg["name"] == "full")
    else:
        report.build(cfg, out, write_docs=cfg["name"] == "full")
    return 0


if __name__ == "__main__":
    sys.exit(main())
