"""World definition: arms (organic / external campaigns / internal promotions) and calendar.

This module only parses assumptions; it contains no random draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ORGANIC, EXTERNAL, INTERNAL = "organic", "external_ad", "internal_promo"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a run config and attach the parsed world file referenced by it."""
    path = Path(path)
    cfg = load_yaml(path)
    world_path = Path(cfg["world_file"])
    if not world_path.is_absolute() and not world_path.exists():
        world_path = path.parent / world_path.name
    cfg["_world"] = load_yaml(world_path)
    cfg["_path"] = str(path)
    return cfg


@dataclass
class World:
    spec: dict[str, Any]
    shift_start_day: int
    arms: pd.DataFrame           # one row per arm (action), index = arm id
    markets: list[str]
    surfaces: list[str]
    categories: list[str]
    devices: list[str]
    tenures: list[str]
    seed: int

    @property
    def n_arms(self) -> int:
        return len(self.arms)

    @classmethod
    def build(cls, spec: dict[str, Any], shift_start_day: int, seed: int = 0) -> "World":
        cats = list(spec["categories"])
        rows = [dict(arm=0, name="organic", kind=ORGANIC, cpc_cents=0, adops_cents=0,
                     svc_price_cents=0, svc_direct_cents=0, svc_incentive_cents=0,
                     svc_support_cents=0, budget_per_1k_cents=0, base_ctr=0.0,
                     conv_rate=0.0, invalid_rate=0.0, exit_shift=0.0,
                     flight_start_day=0, flight_end_day=10**6,
                     markets=list(spec["markets"]), surfaces=list(spec["surfaces"]),
                     relevance={c: 1.0 for c in cats})]
        for c in spec["external_campaigns"]:
            rows.append(dict(
                arm=len(rows), name=c["name"], kind=EXTERNAL, cpc_cents=int(c["cpc_cents"]),
                adops_cents=int(c["adops_cents"]), svc_price_cents=0, svc_direct_cents=0,
                svc_incentive_cents=0, svc_support_cents=0,
                budget_per_1k_cents=int(c["budget_per_1k_cents"]), base_ctr=float(c["base_ctr"]),
                conv_rate=0.0, invalid_rate=float(c["invalid_rate"]),
                exit_shift=float(c["exit_shift"]),
                flight_start_day=int(c.get("flight_start_day", 0)),
                flight_end_day=int(c.get("flight_end_day", 10**6)),
                markets=list(c["markets"]), surfaces=list(c["surfaces"]),
                relevance={k: float(c["relevance"].get(k, 0.0)) for k in cats}))
        for c in spec["internal_promotions"]:
            rows.append(dict(
                arm=len(rows), name=c["name"], kind=INTERNAL, cpc_cents=0, adops_cents=0,
                svc_price_cents=int(c["price_cents"]), svc_direct_cents=int(c["direct_cost_cents"]),
                svc_incentive_cents=int(c["incentive_cents"]),
                svc_support_cents=int(c["support_cents"]), budget_per_1k_cents=0,
                base_ctr=float(c["base_ctr"]), conv_rate=float(c["conv_rate"]), invalid_rate=0.0,
                exit_shift=float(c["exit_shift"]),
                flight_start_day=int(c.get("flight_start_day", 0)),
                flight_end_day=int(c.get("flight_end_day", 10**6)),
                markets=list(c["markets"]), surfaces=list(c["surfaces"]),
                relevance={k: float(c["relevance"].get(k, 0.0)) for k in cats}))
        arms = pd.DataFrame(rows).set_index("arm", drop=False)
        return cls(spec=spec, shift_start_day=shift_start_day, arms=arms,
                   markets=list(spec["markets"]), surfaces=list(spec["surfaces"]),
                   categories=cats, devices=list(spec["devices"]),
                   tenures=list(spec["tenure"]), seed=seed)

    # ---- calendar -------------------------------------------------------------------
    def market_volume(self, day: int) -> np.ndarray:
        """Relative session volume per market on `day` (fixed calendar, seeded by world)."""
        d = self.spec["demand"]
        weekly = d["dow_mult"][day % 7]
        trend = 1.0 + d["trend_per_day"] * day
        r = self.season_ramp(day)
        season = 1.0 + (d["seasonal"]["volume_mult"] - 1.0) * r
        noise = np.exp(np.random.default_rng([self.seed, 7, day]).normal(
            0, d["market_day_noise_sd"], len(self.markets)))
        return weekly * trend * season * noise

    def season_ramp(self, day: int) -> float:
        s = self.spec["demand"]["seasonal"]
        return float(np.clip((day - self.shift_start_day + 1) / s["ramp_days"], 0.0, 1.0))

    def category_org_mult(self, day: int) -> np.ndarray:
        s = self.spec["demand"]["seasonal"]
        r = self.season_ramp(day)
        out = []
        for c in self.categories:
            m = s["org_mult"].get(c, s["org_mult_default"])
            out.append(1.0 + (m - 1.0) * r)
        return np.array(out)

    def demand_band(self, vol: np.ndarray) -> np.ndarray:
        base = float(np.mean(self.spec["demand"]["dow_mult"]))
        idx = vol / base
        return np.where(idx < 0.95, "low", np.where(idx > 1.12, "high", "mid"))

    def arm_names(self) -> list[str]:
        return list(self.arms["name"])
