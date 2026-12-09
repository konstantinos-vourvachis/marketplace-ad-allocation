"""Net-contribution accounting: the single Python definition (SQL mirror: sql/10_money.sql).

realized net contribution =
      collectible external ad receipts               (billed_cents)
    + marketplace margin   = fee revenue - payment cost on organic purchases
    + service margin       = service price - direct service cost on internal conversions
    - attributable variable costs
          = ad-ops cost per valid external click
          + (incentive + support) per internal service conversion
          + support cost per marketplace order
GMV (transaction value) is an input to the marketplace margin only and is NEVER added to
net contribution. All amounts are int64 euro cents; fees use floor division on basis points.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from adalloc.world import World


@dataclass(frozen=True)
class Econ:
    fee_bp: int
    fee_fixed_cents: int
    pay_bp: int
    pay_fixed_cents: int
    order_support_cents: int
    cpc: np.ndarray
    adops: np.ndarray
    svc_price: np.ndarray
    svc_direct: np.ndarray
    svc_incentive: np.ndarray
    svc_support: np.ndarray
    budget_per_1k: np.ndarray
    kind: np.ndarray

    @classmethod
    def from_world(cls, world: World) -> "Econ":
        e, a = world.spec["economics"], world.arms
        g = lambda c: a[c].to_numpy(dtype=np.int64)  # noqa: E731
        return cls(int(e["fee_bp"]), int(e["fee_fixed_cents"]), int(e["pay_bp"]),
                   int(e["pay_fixed_cents"]), int(e["order_support_cents"]),
                   g("cpc_cents"), g("adops_cents"), g("svc_price_cents"), g("svc_direct_cents"),
                   g("svc_incentive_cents"), g("svc_support_cents"), g("budget_per_1k_cents"),
                   a["kind"].to_numpy())

    def repriced(self, partner_mult: float = 1.0, service_margin_mult: float = 1.0,
                 fee_mult: float = 1.0, budget_mult: float = 1.0) -> "Econ":
        """What-if economics. Partner price scales CPC; service margin scales
        (price - direct cost); fee_mult scales the buyer fee rate. User behaviour is held fixed."""
        cpc = np.rint(self.cpc * partner_mult).astype(np.int64)
        margin = self.svc_price - self.svc_direct
        price = self.svc_direct + np.rint(margin * service_margin_mult).astype(np.int64)
        price = np.where(margin > 0, price, self.svc_price)
        return replace(self, cpc=cpc, svc_price=price, fee_bp=int(round(self.fee_bp * fee_mult)),
                       budget_per_1k=np.rint(self.budget_per_1k * budget_mult).astype(np.int64))

    def arm_table(self, names) -> pd.DataFrame:
        return pd.DataFrame({
            "arm": np.arange(len(self.cpc)), "name": list(names), "kind": self.kind,
            "cpc_cents": self.cpc, "adops_cost_cents": self.adops,
            "svc_price_cents": self.svc_price, "svc_direct_cost_cents": self.svc_direct,
            "svc_incentive_cents": self.svc_incentive, "svc_support_cost_cents": self.svc_support,
        })

    def global_table(self) -> pd.DataFrame:
        return pd.DataFrame([dict(fee_bp=self.fee_bp, fee_fixed_cents=self.fee_fixed_cents,
                                  pay_bp=self.pay_bp, pay_fixed_cents=self.pay_fixed_cents,
                                  order_support_cents=self.order_support_cents)])

    def daily_budgets(self, opps_per_day: int) -> np.ndarray:
        return np.rint(self.budget_per_1k * opps_per_day / 1000.0).astype(np.int64)


def marketplace_margin(econ: Econ, gmv_cents, org_purchase):
    gmv = np.asarray(gmv_cents, dtype=np.int64)
    fee = gmv * econ.fee_bp // 10000 + econ.fee_fixed_cents
    pay = gmv * econ.pay_bp // 10000 + econ.pay_fixed_cents
    return np.asarray(org_purchase, dtype=np.int64) * (fee - pay)


def money(econ: Econ, arm, valid_click, svc_conv, org_purchase, gmv_cents,
          billed_cents=None) -> dict[str, np.ndarray]:
    """Money components for event rows. `billed_cents` defaults to uncapped valid_click*cpc
    (exploration logs); the budget simulator passes the capped, collectible amount."""
    arm = np.asarray(arm, dtype=np.int64)
    v = np.asarray(valid_click, dtype=np.int64)
    s = np.asarray(svc_conv, dtype=np.int64)
    o = np.asarray(org_purchase, dtype=np.int64)
    billed = v * econ.cpc[arm] if billed_cents is None else np.asarray(billed_cents, dtype=np.int64)
    mkt = marketplace_margin(econ, gmv_cents, o)
    svc = s * (econ.svc_price[arm] - econ.svc_direct[arm])
    var = v * econ.adops[arm] + s * (econ.svc_incentive[arm] + econ.svc_support[arm]) \
        + o * econ.order_support_cents
    net = billed + mkt + svc - var
    promo = billed + svc - v * econ.adops[arm] - s * (econ.svc_incentive[arm] + econ.svc_support[arm])
    org = mkt - o * econ.order_support_cents
    return dict(ad_receipts_cents=billed, marketplace_margin_cents=mkt, service_margin_cents=svc,
                variable_cost_cents=var, net_cents=net, promo_contribution_cents=promo,
                org_margin_cents=org)


def margin_per_purchase(econ: Econ, gmv_cents) -> np.ndarray:
    """Marketplace margin (fee - payment cost) of one purchase of the given GMV."""
    gmv = np.asarray(gmv_cents, dtype=np.int64)
    return (gmv * econ.fee_bp // 10000 + econ.fee_fixed_cents) - \
           (gmv * econ.pay_bp // 10000 + econ.pay_fixed_cents)


def expected_metrics(econ: Econ, exp: dict[str, np.ndarray], gmv_cents) -> dict[str, np.ndarray]:
    """Analytic expected per-arm metrics [N, A] from simulator expectations (truth side only).

    Linear in the expected event probabilities, so any re-pricing of `econ` can be applied
    without new random draws."""
    g = np.asarray(gmv_cents, dtype=np.int64)
    mpp = margin_per_purchase(econ, g)[:, None]
    e_valid, e_svc, e_org = exp["valid"], exp["svc"], exp["org"]
    receipts = e_valid * econ.cpc[None, :]
    net = (e_valid * (econ.cpc - econ.adops)[None, :]
           + e_svc * (econ.svc_price - econ.svc_direct - econ.svc_incentive - econ.svc_support)[None, :]
           + e_org * (mpp - econ.order_support_cents))
    return dict(net=net, receipts=receipts, exit=exp["exit"], clicks=exp["click"],
                gmv=e_org * g[:, None])
