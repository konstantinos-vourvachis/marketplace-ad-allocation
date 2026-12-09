"""Data generation, storage and policy fitting/tuning (train + validation ONLY).

`fit_bundle` is the only place where hyper-parameters, the guardrail multiplier lambda, the
campaign budget duals and the heuristic's parameters are chosen. It receives the training and
validation frames only; the test period is never an argument (tests/test_splits.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from adalloc import ope
from adalloc.economics import Econ, money
from adalloc.features import Encoder, elig_from_mask
from adalloc.models import OutcomeModels, Preds, select_hyperparameters
from adalloc.policies import (LearnedPolicy, MetricGreedy, OrganicOnly, RevenueHeuristic,
                              calibrate_budget_duals, choose)
from adalloc.world import EXTERNAL, World


# ---------------------------------------------------------------------------------------
def split_bounds(cfg: dict) -> dict[str, tuple[int, int]]:
    d = cfg["data"]
    a = d["train_days"]
    b = a + d["val_days"]
    c = b + d["test_days"]
    return {"train": (0, a), "val": (a, b), "test": (b, c)}


def make_world(cfg: dict) -> World:
    b = split_bounds(cfg)
    return World.build(cfg["_world"], shift_start_day=b["test"][0], seed=cfg["seed"])


def assert_chronological(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame | None = None):
    assert train["day"].max() < val["day"].min(), "train must precede validation"
    assert train["event_time"].max() < val["event_time"].min()
    if test is not None:
        assert val["day"].max() < test["day"].min(), "validation must precede test"
        assert val["event_time"].max() < test["event_time"].min()


# ---- storage -------------------------------------------------------------------------------
def generate(cfg: dict, data_dir: str | Path, verbose: bool = True) -> dict:
    """Simulate the exploration logs. Observed logs go to logs.duckdb; simulator-only truth
    (expected values and latent variables for the TEST period) goes to a separate file."""
    from adalloc.economics import expected_metrics
    from adalloc.simulator import TrafficGenerator, sample_log

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    world, b = make_world(cfg), split_bounds(cfg)
    econ = Econ.from_world(world)
    d = cfg["data"]
    gen = TrafficGenerator(world, cfg["seed"], d["opps_per_day"],
                           int(d["visitors_per_daily_opp"] * d["opps_per_day"]))
    logs, truth = [], []
    for day in range(b["test"][1]):
        tr = gen.day(day)
        log = sample_log(world, econ, tr, cfg["seed"] + 1)
        split = "train" if day < b["train"][1] else ("val" if day < b["val"][1] else "test")
        log["split"] = split
        logs.append(log)
        if split == "test":
            em = expected_metrics(econ, tr.exp, tr.item_price)
            t = pd.DataFrame({"opp_id": tr.obs["opp_id"].to_numpy()})
            for k, v in em.items():
                for a in range(v.shape[1]):
                    t[f"{k}_a{a}"] = v[:, a]
            for k in tr.latent.columns:
                t[k] = tr.latent[k].to_numpy()
            truth.append(t)
    log = pd.concat(logs, ignore_index=True)
    for name, path, tables in (
        ("logs", data_dir / "logs.duckdb", {"opportunities": log,
                                            "arms": econ.arm_table(world.arm_names()),
                                            "econ": econ.global_table()}),
        ("truth", data_dir / "sim_truth.duckdb", {"truth_test": pd.concat(truth, ignore_index=True)})):
        if path.exists():
            path.unlink()
        con = duckdb.connect(str(path))
        for tname, df in tables.items():
            con.register("tmp_df", df)
            con.execute(f"CREATE TABLE {tname} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
        con.close()
    meta = dict(rows=len(log), rows_by_split=log["split"].value_counts().to_dict(),
                visitors=int(log["visitor_id"].nunique()),
                sessions=int(log["session_id"].nunique()), config=cfg["name"])
    if verbose:
        print(f"[generate] {meta}")
    return meta


def load_logs(data_dir: str | Path) -> pd.DataFrame:
    con = duckdb.connect(str(Path(data_dir) / "logs.duckdb"), read_only=True)
    df = con.execute("SELECT * FROM opportunities ORDER BY opp_id").df()
    con.close()
    return df


def load_truth(data_dir: str | Path) -> pd.DataFrame:
    con = duckdb.connect(str(Path(data_dir) / "sim_truth.duckdb"), read_only=True)
    df = con.execute("SELECT * FROM truth_test ORDER BY opp_id").df()
    con.close()
    return df


# ---- targets ---------------------------------------------------------------------------------
def targets(df: pd.DataFrame, econ: Econ) -> dict[str, np.ndarray]:
    m = money(econ, df["action"], df["valid_click"], df["svc_conv"], df["org_purchase"], df["gmv_cents"])
    f = lambda a: np.asarray(a, dtype=float)  # noqa: E731
    return dict(promo=f(m["promo_contribution_cents"]), org=f(m["org_margin_cents"]),
                net=f(m["net_cents"]), receipts=f(m["ad_receipts_cents"]), click=f(df["click"]),
                exit=f(df["early_exit"]), gmv=f(df["gmv_cents"]),
                gross=f(m["ad_receipts_cents"] + m["service_margin_cents"]))


# ---- OPE of a score matrix on a log -------------------------------------------------------------
METRIC_COL = {"net": "net", "exit": "exit", "receipts": "receipts", "click": "click", "gmv": "gmv"}


def logged_metric(df: pd.DataFrame, econ: Econ, metric: str) -> np.ndarray:
    return targets(df, econ)[metric]


def ope_policy(df: pd.DataFrame, y_all: dict[str, np.ndarray], preds: Preds, scores: np.ndarray,
               metric: str) -> dict:
    tgt = choose(scores)
    a_log = df["action"].to_numpy()
    q = getattr(preds, metric)
    n = np.arange(len(df))
    return ope.estimate(y_all[metric], df["propensity"].to_numpy(), a_log, tgt,
                        q[n, tgt], q[n, a_log], df["visitor_id"].to_numpy())


# ---- fitted bundle ----------------------------------------------------------------------------
@dataclass
class Bundle:
    kind: str
    enc: Encoder
    models: OutcomeModels
    hp: dict
    lam: float
    mu: np.ndarray
    heuristic: RevenueHeuristic
    guard_target_exit: float          # exit rate per opportunity allowed on validation
    organic_exit_val: float
    frontier: list = field(default_factory=list)
    heuristic_grid: list = field(default_factory=list)
    econ: Econ | None = None
    n_train_rows: int = 0

    def predict(self, df: pd.DataFrame) -> Preds:
        return self.models.predict(self.enc.transform(df))

    def learned(self, paced: bool) -> LearnedPolicy:
        mu = self.mu if paced else np.zeros_like(self.mu)
        return LearnedPolicy(lam=self.lam, mu=mu,
                             name=f"learned_{self.kind}" + ("" if paced else "_no_pacing"))

    def summary(self) -> dict:
        return dict(kind=self.kind, hyperparameters=self.hp, lambda_cents_per_exit=self.lam,
                    budget_duals={int(i): float(m) for i, m in enumerate(self.mu) if m > 0},
                    heuristic=dict(min_depth=self.heuristic.min_depth, rate=getattr(self.heuristic, "rate", 1.0),
                                   arm_revenue_cents_per_impression=[round(float(x), 4) for x in self.heuristic.arm_revenue]),
                    guardrail_target_exit_per_1k_val=self.guard_target_exit * 1000,
                    organic_exit_per_1k_val=self.organic_exit_val * 1000,
                    n_train_rows=self.n_train_rows, ret=getattr(self.models, "ret", {}))


class HashedHeuristic(RevenueHeuristic):
    """Revenue-ranked heuristic with a deterministic, context-free frequency cap: ads are
    allowed from `min_depth` on, for a fixed share `rate` of opportunities chosen by hashing
    the request id."""

    def __init__(self, min_depth, arm_revenue, rate, name="heuristic_ecpm"):
        super().__init__(min_depth=min_depth, arm_revenue=arm_revenue, name=name)
        self.rate = rate

    def scores(self, df, elig, preds=None) -> np.ndarray:
        s = super().scores(df, elig, preds)
        h = ((df["opp_id"].to_numpy().astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
             ).astype(np.float64) / 2**32
        off = h >= self.rate
        s[off, 1:] = -np.inf
        s[off, 0] = 10.0
        return s


def fit_bundle(train: pd.DataFrame, val: pd.DataFrame, econ: Econ, cfg: dict, kind: str = "ridge",
               reuse: "Bundle | None" = None) -> Bundle:
    """Fit models on `train`, choose hyper-parameters, the exit price lambda, budget duals
    and heuristic parameters on `val`. The test period is not accessible here."""
    assert_chronological(train, val)
    A = len(econ.cpc)
    ext = [a for a in range(A) if econ.kind[a] == EXTERNAL]
    tcfg, g = cfg["tuning"], cfg["guardrail"]
    enc = Encoder().fit(train)
    Xtr, Xva = enc.transform(train), enc.transform(val)
    ytr, yva = targets(train, econ), targets(val, econ)
    atr, ava = train["action"].to_numpy(), val["action"].to_numpy()
    hp = select_hyperparameters(kind, A, ext, Xtr, atr, ytr, Xva, ava, yva, skip_shared=reuse is not None)
    if reuse is not None:    # exit/click models do not depend on economics: share them
        hp = {**{k: reuse.hp[k] for k in ("exit", "exit_delta", "click")}, **hp}
    models = OutcomeModels(kind, A, ext, hp).fit(Xtr, atr, ytr, shared=reuse.models if reuse else None)
    pv = models.predict(Xva)
    elig_va = elig_from_mask(val["eligible_mask"], A)
    # --- guardrail target from the validation logs (organic-only exit rate, DR) -----------------
    org_est = ope_policy(val, yva, pv, OrganicOnly().scores(val, elig_va), "exit")
    org_exit = org_est["dr"]
    target = org_exit * (1 + g["max_relative_exit_increase"])
    margin = g["margin_se"]

    cl_val = val["visitor_id"].to_numpy()
    allowed = g["max_relative_exit_increase"] * org_exit      # allowed exit increase per opportunity

    def feasible(est: dict) -> bool:
        """Guardrail is on the INCREASE over organic-only: use the paired DR difference and
        its visitor-clustered SE (far tighter than the SE of either level)."""
        d, se = ope.diff_se(est["psi_dr"], org_est["psi_dr"], cl_val)
        return d + margin * se <= allowed

    # --- lambda: smallest exit price that satisfies the guardrail on validation -----------------
    frontier, lam = [], None
    for l in tcfg["lambda_grid"]:
        s = LearnedPolicy(lam=l, mu=np.zeros(A)).scores(val, elig_va, pv)
        en, ee = ope_policy(val, yva, pv, s, "net"), ope_policy(val, yva, pv, s, "exit")
        frontier.append(dict(lam=l, net_per_1k=en["dr"] * 10, net_se=en["dr_se"] * 10,
                             exit_per_1k=ee["dr"] * 1000, exit_se=ee["dr_se"] * 1000,
                             feasible=bool(feasible(ee))))
        if lam is None and feasible(ee):
            lam = l
    if lam is None:
        lam = float(tcfg["lambda_grid"][-1])
    # --- budget duals from predictions on validation traffic ------------------------------------
    daily = econ.daily_budgets(cfg["data"]["opps_per_day"])
    mu = calibrate_budget_duals(pv, elig_va, val["day"].to_numpy(), lam, daily, ext)
    # --- commercial heuristic: tuned (min_depth, rate) on validation under the same guardrail ------
    gross = ytr["gross"]
    rev = np.zeros(A)
    for a in range(1, A):
        m = atr == a
        rev[a] = gross[m].mean() if m.any() else 0.0
    best, grid = None, []
    for k in tcfg["heuristic_min_depth_grid"]:
        for r in tcfg["heuristic_rate_grid"]:
            h = HashedHeuristic(k, rev, r)
            s = h.scores(val, elig_va)
            en, ee = ope_policy(val, yva, pv, s, "net"), ope_policy(val, yva, pv, s, "exit")
            ok = feasible(ee)
            grid.append(dict(min_depth=k, rate=r, net_per_1k=en["dr"] * 10, exit_per_1k=ee["dr"] * 1000,
                             feasible=bool(ok)))
            if ok and (best is None or en["dr"] > best[0]):
                best = (en["dr"], h)
    if best is None:   # nothing feasible: most conservative option
        best = (0, HashedHeuristic(max(tcfg["heuristic_min_depth_grid"]), rev,
                                   min(tcfg["heuristic_rate_grid"])))
    return Bundle(kind=kind, enc=enc, models=models, hp=hp, lam=float(lam), mu=mu, heuristic=best[1],
                  guard_target_exit=float(target), organic_exit_val=float(org_exit), frontier=frontier,
                  heuristic_grid=grid, econ=econ, n_train_rows=len(train))


def save_json(obj, path: str | Path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default, sort_keys=True)
        fh.write("\n")
