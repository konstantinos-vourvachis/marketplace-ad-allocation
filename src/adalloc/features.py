"""Decision-time feature allowlist and encoder.

Only columns in FEATURES may reach a model. Everything that is an outcome, a latent
simulator variable, an identifier, a timestamp or the logged action/propensity is FORBIDDEN.
This module deliberately does not import the simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["market", "surface", "category", "device", "tenure_band", "prior_ad_click_band",
               "dwell_band", "hour_band", "dow", "demand_band", "item_price_band"]
NUMERIC = ["session_depth"]
FEATURES = CATEGORICAL + NUMERIC

OUTCOME_COLS = ["click", "valid_click", "svc_conv", "org_purchase", "gmv_cents", "early_exit",
                "ad_receipts_cents", "marketplace_margin_cents", "service_margin_cents",
                "variable_cost_cents", "net_cents"]
ID_TIME_COLS = ["opp_id", "event_time", "day", "visitor_id", "session_id", "split"]
LOGGING_COLS = ["action", "action_name", "propensity", "eligible_mask", "n_eligible"]
FORBIDDEN = set(OUTCOME_COLS + ID_TIME_COLS + LOGGING_COLS)


def is_forbidden(col: str) -> bool:
    return col in FORBIDDEN or col.startswith("lat_") or col.startswith("pot_") or col.startswith("exp_")


def check_features(cols) -> None:
    bad = [c for c in cols if is_forbidden(c)]
    unknown = [c for c in cols if c not in FEATURES]
    if bad or unknown:
        raise ValueError(f"feature leakage guard: forbidden={bad} not-allowlisted={unknown}")


class Encoder:
    """One-hot for categoricals (levels frozen on the training period), z-score for depth."""

    def fit(self, df: pd.DataFrame) -> "Encoder":
        check_features(list(FEATURES))
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}
        d = df["session_depth"].to_numpy(dtype=float)
        self.mu, self.sd = float(d.mean()), float(d.std() + 1e-9)
        self.names = [f"{c}={v}" for c in CATEGORICAL for v in self.levels[c]] + ["session_depth_z"]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in CATEGORICAL:
            v = df[c].astype(str).to_numpy()
            for lv in self.levels[c]:
                cols.append((v == lv).astype(np.float64))
        cols.append((df["session_depth"].to_numpy(dtype=float) - self.mu) / self.sd)
        return np.column_stack(cols)


def elig_from_mask(mask, n_arms: int) -> np.ndarray:
    m = np.asarray(mask, dtype=np.int64)
    return ((m[:, None] >> np.arange(n_arms)[None, :]) & 1).astype(bool)
