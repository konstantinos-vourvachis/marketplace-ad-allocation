"""Policies as score matrices [N, A] (higher = preferred, -inf = not allowed).

A policy never sees outcomes, latents or truth: only decision-time context, eligibility,
business inputs (prices, budgets, margins) and trained models. The sequential simulator
turns scores into actions and applies budget feasibility on top."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from adalloc.models import Preds

NEG = -np.inf


def masked(scores: np.ndarray, elig: np.ndarray) -> np.ndarray:
    return np.where(elig, scores, NEG)


def choose(scores: np.ndarray) -> np.ndarray:
    """Deterministic action per row; ties go to the lowest arm id (organic first)."""
    return np.argmax(scores, axis=1)


class OrganicOnly:
    name = "organic_only"

    def scores(self, df, elig, preds=None) -> np.ndarray:
        s = np.full(elig.shape, NEG)
        s[:, 0] = 0.0
        return s


@dataclass
class RevenueHeuristic:
    """Commercial rule of thumb: from session depth `min_depth` on, show the eligible paid
    option with the highest historical gross revenue per impression (an eCPM-style ranking
    from the training period, context-free); otherwise organic. Ignores cannibalization,
    exit risk and per-context relevance."""
    min_depth: int
    arm_revenue: np.ndarray            # cents per impression, index = arm (organic = 0)
    name: str = "heuristic_ecpm"

    def scores(self, df, elig, preds=None) -> np.ndarray:
        depth = df["session_depth"].to_numpy()
        s = np.full(elig.shape, NEG)
        paid_ok = (depth >= self.min_depth)[:, None] & elig
        s[:, 1:] = np.where(paid_ok[:, 1:], 1000.0 + self.arm_revenue[None, 1:], NEG)
        s[:, 0] = np.where(depth >= self.min_depth, 0.0, 10.0)
        return s


def fit_revenue_heuristic(arm: np.ndarray, gross_revenue_cents: np.ndarray, n_arms: int,
                          min_depth: int) -> RevenueHeuristic:
    rev = np.zeros(n_arms)
    for a in range(1, n_arms):
        m = arm == a
        rev[a] = gross_revenue_cents[m].mean() if m.any() else 0.0
    return RevenueHeuristic(min_depth=min_depth, arm_revenue=rev)


@dataclass
class LearnedPolicy:
    """argmax_a  net_hat(a|x) - lam * exit_hat(a|x) - mu_a * receipts_hat(a|x).

    lam: shadow price of one early exit (cents), tuned for the UX guardrail on validation.
    mu : per-campaign dual price of budget (cents of score per cent of predicted spend)."""
    lam: float
    mu: np.ndarray
    name: str = "learned_ridge"

    def scores(self, df, elig, preds: Preds) -> np.ndarray:
        s = preds.net - self.lam * preds.exit - self.mu[None, :] * preds.receipts
        return masked(s, elig)


@dataclass
class MetricGreedy:
    """Diagnostic policies that each maximize a single metric the business often tracks."""
    metric: str                       # "click" | "receipts" | "gmv"
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"max_{self.metric}"

    def scores(self, df, elig, preds: Preds) -> np.ndarray:
        s = getattr(preds, self.metric).copy()
        s[:, 0] = s[:, 0] if self.metric == "gmv" else 0.0
        return masked(s, elig)


def calibrate_budget_duals(preds: Preds, elig: np.ndarray, day: np.ndarray, lam: float,
                           budgets: np.ndarray, ext_arms: list[int], n_sweeps: int = 3,
                           mu_max: float = 4.0, steps: int = 18) -> np.ndarray:
    """Dual pacing on validation traffic: smallest mu_a >= 0 such that the *predicted* mean
    daily spend of campaign a does not exceed its daily budget. Uses predictions only."""
    A = elig.shape[1]
    mu = np.zeros(A)
    days = np.unique(day)
    base = masked(preds.net - lam * preds.exit, elig)

    def spend(m):
        s = base - m[None, :] * preds.receipts
        s = np.where(elig, s, NEG)
        a = choose(s)
        out = np.zeros(A)
        np.add.at(out, a, preds.receipts[np.arange(len(a)), a])
        return out / len(days)

    for _ in range(n_sweeps):
        for c in ext_arms:
            if spend(mu)[c] <= budgets[c]:
                continue
            lo, hi = mu[c], mu_max
            for _ in range(steps):
                mid = 0.5 * (lo + hi)
                trial = mu.copy()
                trial[c] = mid
                if spend(trial)[c] > budgets[c]:
                    lo = mid
                else:
                    hi = mid
            mu[c] = hi
    return mu
