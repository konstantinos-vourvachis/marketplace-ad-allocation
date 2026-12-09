"""Interpretable-first outcome models: action-specific expected net contribution and exit risk.

kind="ridge"  (primary)  structured: net(a|x) = promo_a(x) + base_org(x) * retention_a
                          promo_a  = per-arm ridge on the promotion's own contribution
                                     (receipts + service margin - promo variable costs)
                          base_org = ridge on organic-arm rows (downstream organic margin)
                          retention_a = shrunk ratio of observed to predicted organic margin
                                        under arm a (<= 1; cannibalization)
kind="direct"  ablation   one ridge per arm directly on realized net contribution
kind="gbm"     complex    same structure with HistGradientBoosting instead of ridge/logistic
Exit risk: exit(a|x) = exit_0(x) + uplift_a(x). exit_0 is a logistic regression on organic rows
(precise: most data), uplift_a a strongly regularized ridge on the residual (exit - exit_0) of the
rows where arm a was shown, so differences between arms are not swamped by independent noise in
separately fitted per-arm models. Click risk: per-arm logistic regression. (HGB for kind="gbm".)
No simulator import: models see only the allowlisted feature matrix, the logged arm and
accounting-derived targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
RIDGE_C = [0.01, 0.1, 1.0]
GBM_ITERS = [40, 120]
RET_PRIOR = 0.5   # shrinkage of retention toward 1 (pseudo-weight, in units of own data)


class _Const:
    def __init__(self, v: float):
        self.v = float(v)

    def predict(self, X):
        return np.full(len(X), self.v)

    def predict_proba1(self, X):
        return np.full(len(X), self.v)


class _Reg:
    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return self.m.predict(X)


class _Clf:
    def __init__(self, m):
        self.m = m

    def predict_proba1(self, X):
        return self.m.predict_proba(X)[:, 1]


def fit_reg(kind: str, X, y, hp):
    if len(y) < 20:
        return _Const(float(np.mean(y)) if len(y) else 0.0)
    if kind == "gbm":
        m = HistGradientBoostingRegressor(max_iter=int(hp), learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=100, random_state=0)
    else:
        m = Ridge(alpha=float(hp))
    return _Reg(m.fit(X, y))


def fit_clf(kind: str, X, y, hp):
    y = np.asarray(y).astype(int)
    if len(y) < 20 or y.min() == y.max():
        return _Const(float(y.mean()) if len(y) else 0.0)
    if kind == "gbm":
        m = HistGradientBoostingClassifier(max_iter=int(hp), learning_rate=0.05, max_depth=3,
                                           min_samples_leaf=100, random_state=0)
    else:
        m = LogisticRegression(alpha=1.0 / float(hp), max_iter=300)
    return _Clf(m.fit(X, y))


def _p(model, X):
    return model.predict_proba1(X)


@dataclass
class Preds:
    net: np.ndarray       # [N, A] expected net contribution (cents)
    exit: np.ndarray      # [N, A] early-exit probability
    click: np.ndarray     # [N, A] click probability (any ad/promo click)
    receipts: np.ndarray  # [N, A] expected external ad receipts (cents, uncapped)
    gmv: np.ndarray       # [N, A] expected GMV (cents)


class OutcomeModels:
    def __init__(self, kind: str, n_arms: int, ext_arms: list[int], hp: dict | None = None):
        assert kind in ("ridge", "direct", "gbm")
        self.kind, self.A, self.ext, self.hp = kind, n_arms, list(ext_arms), dict(hp or {})

    # targets: dict with promo, org, net, receipts, click, exit, gmv  (each [n])
    def fit(self, X, arm, y: dict[str, np.ndarray], shared: "OutcomeModels | None" = None) -> "OutcomeModels":
        """`shared`: reuse the economics-independent exit/click models of another fit."""
        k, hp, A = self.kind, self.hp, self.A
        h = lambda name, dflt: hp.get(name, dflt)  # noqa: E731
        self.rows = {a: int((arm == a).sum()) for a in range(A)}
        sel = {a: arm == a for a in range(A)}
        o = sel[0]
        if shared is not None:
            self.exit0, self.exit_d, self.click_m = shared.exit0, shared.exit_d, shared.click_m
        else:
            self.exit0 = fit_clf(k, X[o], y["exit"][o], h("exit", 0.1 if k != "gbm" else 40))
            res = y["exit"] - _p(self.exit0, X)
            self.exit_d = {a: fit_reg(k, X[sel[a]], res[sel[a]], h("exit_delta", 1000.0 if k != "gbm" else 40))
                           for a in range(1, A)}
            self.click_m = {a: fit_clf(k, X[sel[a]], y["click"][sel[a]], h("click", 0.1 if k != "gbm" else 40))
                            for a in range(1, A)}
        self.rec_m = {a: fit_reg(k, X[sel[a]], y["receipts"][sel[a]], h("receipts", 100.0 if k != "gbm" else 40))
                      for a in self.ext}
        if k == "direct":
            self.net_m = {a: fit_reg("ridge", X[sel[a]], y["net"][sel[a]], h("direct", 1000.0))
                          for a in range(A)}
        else:
            self.promo_m = {a: fit_reg(k, X[sel[a]], y["promo"][sel[a]], h("promo", 1000.0 if k != "gbm" else 40))
                            for a in range(1, A)}
        self.base_org = fit_reg(k, X[o], y["org"][o], h("base", 100.0 if k != "gbm" else 40))
        self.base_gmv = fit_reg(k, X[o], y["gmv"][o], h("base", 100.0 if k != "gbm" else 40))
        self.ret = {0: 1.0}
        for a in range(1, A):
            if self.rows[a] < 20:
                self.ret[a] = 1.0
                continue
            b = np.clip(self.base_org.predict(X[sel[a]]), 0, None).sum()
            r = float(y["org"][sel[a]].sum() / b) if b > 0 else 1.0
            self.ret[a] = float(np.clip((r + RET_PRIOR) / (1 + RET_PRIOR), 0.0, 1.0))
        return self

    def predict(self, X) -> Preds:
        N, A = len(X), self.A
        net, ex = np.zeros((N, A)), np.zeros((N, A))
        click, rec = np.zeros((N, A)), np.zeros((N, A))
        base = np.clip(self.base_org.predict(X), 0, None)
        gbase = np.clip(self.base_gmv.predict(X), 0, None)
        gmv = np.zeros((N, A))
        ex0 = _p(self.exit0, X)
        for a in range(A):
            ex[:, a] = ex0 if a == 0 else np.clip(ex0 + self.exit_d[a].predict(X), 0.0, 1.0)
            gmv[:, a] = gbase * self.ret[a]
            if self.kind == "direct":
                net[:, a] = self.net_m[a].predict(X)
            else:
                promo = self.promo_m[a].predict(X) if a > 0 else 0.0
                net[:, a] = promo + base * self.ret[a]
            if a > 0:
                click[:, a] = _p(self.click_m[a], X)
        for a in self.ext:
            rec[:, a] = np.clip(self.rec_m[a].predict(X), 0, None)
        return Preds(net=net, exit=ex, click=click, receipts=rec, gmv=gmv)


# ---- validation-based hyperparameter selection ---------------------------------------------
def _sse(m, X, y):
    return float(((m.predict(X) - y) ** 2).sum())


def _logloss(m, X, y):
    p = np.clip(_p(m, X), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def select_hyperparameters(kind: str, A: int, ext: list[int], Xtr, atr, ytr, Xva, ava, yva,
                           skip_shared: bool = False) -> dict:
    """Pick regularization per target group by validation loss (train rows only for fitting)."""
    regs = RIDGE_ALPHAS if kind != "gbm" else GBM_ITERS
    clfs = RIDGE_C if kind != "gbm" else GBM_ITERS
    rk = "ridge" if kind == "direct" else kind

    def best(cands, loss_fn):
        return cands[int(np.argmin([loss_fn(c) for c in cands]))]

    def reg_loss(target, arms, ytr_=ytr, yva_=yva):
        def f(c):
            tot = 0.0
            for a in arms:
                tr, va = atr == a, ava == a
                if tr.sum() < 20 or va.sum() == 0:
                    continue
                tot += _sse(fit_reg(rk, Xtr[tr], ytr_[target][tr], c), Xva[va], yva_[target][va])
            return tot
        return f

    def clf_loss(target, arms):
        def f(c):
            tot = 0.0
            for a in arms:
                tr, va = atr == a, ava == a
                if tr.sum() < 20 or va.sum() == 0:
                    continue
                tot += _logloss(fit_clf(kind, Xtr[tr], ytr[target][tr], c), Xva[va], yva[target][va])
            return tot
        return f

    paid = list(range(1, A))
    hp = {}
    if not skip_shared:
        hp["exit"] = best(clfs, clf_loss("exit", [0]))
        hp["click"] = best(clfs, clf_loss("click", paid))
        m0 = fit_clf(kind, Xtr[atr == 0], ytr["exit"][atr == 0], hp["exit"])
        ytr_r = {"res": ytr["exit"] - _p(m0, Xtr)}
        yva_r = {"res": yva["exit"] - _p(m0, Xva)}
        hp["exit_delta"] = best(regs, reg_loss("res", paid, ytr_r, yva_r))
    hp.update({"receipts": best(regs, reg_loss("receipts", ext)),
               "base": best(regs, reg_loss("org", [0]))})
    if kind == "direct":
        hp["direct"] = best(regs, reg_loss("net", list(range(A))))
    else:
        hp["promo"] = best(regs, reg_loss("promo", paid))
    return hp
