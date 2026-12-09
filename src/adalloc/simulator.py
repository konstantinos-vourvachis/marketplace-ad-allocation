"""Seeded simulator of the marketplace feed.

SIMULATOR-ONLY objects (latent visitor traits, per-arm potential outcomes, true expected
values) live in `Traffic.latent / .pot / .exp`. Training and policy modules must never import
this module (enforced by tests/test_leakage.py); only data generation and the evaluation
harness (`evaluate`, `sequential`, `validate`) may.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from adalloc.economics import Econ, money
from adalloc.world import EXTERNAL, INTERNAL, World

BASE_DATE = pd.Timestamp("2025-10-27")  # a Monday; day 35 is 1 December
DOW = np.array(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
HOUR_BAND = np.array(["night"] * 6 + ["morning"] * 6 + ["afternoon"] * 6 + ["evening"] * 6)

# Columns of the observed (decision-time) context, i.e. what a production system could see.
CONTEXT_COLS = ["market", "surface", "category", "device", "tenure_band", "prior_ad_click_band",
                "dwell_band", "hour_band", "dow", "demand_band", "item_price_band",
                "session_depth"]
ID_COLS = ["opp_id", "event_time", "day", "visitor_id", "session_id"]
# Columns that exist only inside the simulator.
LATENT_COLS = ["lat_affinity_ad", "lat_intent", "lat_svc_aff", "lat_exit_prone",
               "lat_item_price_cents", "lat_p_org_base"]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


@dataclass
class Traffic:
    obs: pd.DataFrame            # ids + decision-time context (no outcomes, no latents)
    elig: np.ndarray             # [N, A] bool
    latent: pd.DataFrame         # SIMULATOR ONLY
    item_price: np.ndarray       # [N] int64 cents, SIMULATOR ONLY (obs holds only a band)
    pot: dict[str, np.ndarray]   # SIMULATOR ONLY potential outcomes, each [N, A] int8
    exp: dict[str, np.ndarray]   # SIMULATOR ONLY expectations, each [N, A] float64

    def __len__(self) -> int:
        return len(self.obs)


def concat_traffic(chunks: list[Traffic]) -> Traffic:
    return Traffic(
        obs=pd.concat([c.obs for c in chunks], ignore_index=True),
        elig=np.concatenate([c.elig for c in chunks]),
        latent=pd.concat([c.latent for c in chunks], ignore_index=True),
        item_price=np.concatenate([c.item_price for c in chunks]),
        pot={k: np.concatenate([c.pot[k] for c in chunks]) for k in chunks[0].pot},
        exp={k: np.concatenate([c.exp[k] for c in chunks]) for k in chunks[0].exp})


class TrafficGenerator:
    """Generates feed opportunities day by day for a fixed visitor pool (repeat visitors)."""

    def __init__(self, world: World, seed: int, opps_per_day: int, n_visitors: int):
        self.w, self.seed, self.opps_per_day = world, seed, opps_per_day
        sp = world.spec
        beh = sp["behavior"]
        rng = np.random.default_rng([seed, 0])
        M = len(world.markets)
        w_m = np.array([sp["markets"][m]["weight"] for m in world.markets])
        self.market_w = w_m / w_m.sum()
        n_per_m = np.maximum(50, np.rint(n_visitors * self.market_w).astype(int))
        self.vis_market = np.repeat(np.arange(M), n_per_m)
        V = len(self.vis_market)
        self.n_visitors = V
        self.activity = rng.gamma(beh["activity_gamma_shape"], 1.0, V) + 1e-3
        sd = beh["visitor_sd"]
        self.affinity = np.exp(rng.normal(0, sd["affinity_ad"], V))
        self.intent = np.exp(rng.normal(0, sd["intent"], V))
        self.svc_aff = np.exp(rng.normal(0, sd["svc_aff"], V))
        self.exit_prone = rng.normal(0, sd["exit_prone"], V)
        dev_w = np.array([sp["devices"][d]["weight"] for d in world.devices])
        self.dev = rng.choice(len(world.devices), V, p=dev_w / dev_w.sum())
        # observed coarse tenure band: noisy function of visit frequency
        score = np.log(self.activity) + rng.normal(0, 0.7, V)
        ten_w = np.array([sp["tenure"][t]["weight"] for t in world.tenures])
        cuts = np.quantile(score, np.cumsum(ten_w / ten_w.sum())[:-1])
        self.tenure = np.searchsorted(cuts, score)
        # observed prior ad-click band: noisy function of latent affinity (pre-period history)
        prior = rng.poisson(1.5 * self.affinity)
        self.prior_band = np.where(prior == 0, 0, np.where(prior <= 2, 1, 2))
        self.vis_by_market = [np.flatnonzero(self.vis_market == m) for m in range(M)]
        A = world.arms
        self.rel = np.array([[A.loc[a, "relevance"][c] for c in world.categories] for a in A.index])
        self.hour_w = np.array(sp["hour_weights"], dtype=float)
        self.hour_w /= self.hour_w.sum()

    # ------------------------------------------------------------------------------
    def day(self, d: int) -> Traffic:
        w, sp = self.w, self.w.spec
        beh = sp["behavior"]
        A = w.n_arms
        arms = w.arms
        rng = np.random.default_rng([self.seed, 1, d])
        rng_out = np.random.default_rng([self.seed, 2, d])
        M = len(w.markets)
        vol = w.market_volume(d)
        mean_opps = 1.0 + beh["session"]["mean_extra_opps"]
        norm = float(np.mean(sp["demand"]["dow_mult"]))
        n_sess_m = rng.poisson(self.opps_per_day * self.market_w * (vol / norm) / mean_opps)
        # ---- sessions ---------------------------------------------------------------
        s_market = np.repeat(np.arange(M), n_sess_m)
        S = len(s_market)
        s_vis = np.empty(S, dtype=np.int64)
        for m in range(M):
            idx = np.flatnonzero(s_market == m)
            pool = self.vis_by_market[m]
            p = self.activity[pool] / self.activity[pool].sum()
            s_vis[idx] = rng.choice(pool, len(idx), p=p)
        s_hour = rng.choice(24, S, p=self.hour_w)
        s_start = s_hour * 3600 + rng.integers(0, 3600, S)
        s_n = 1 + np.minimum(rng.poisson(beh["session"]["mean_extra_opps"], S),
                             beh["session"]["max_opps"] - 1)
        # ---- opportunities ------------------------------------------------------------
        N = int(s_n.sum())
        o_s = np.repeat(np.arange(S), s_n)
        first = np.repeat(np.cumsum(s_n) - s_n, s_n)
        pos = np.arange(N) - first + 1
        gap = beh["session"]["gap_seconds"]
        sec = np.minimum(s_start[o_s] + (pos - 1) * gap + rng.integers(0, 10, N), 86399)
        order = np.argsort(sec, kind="stable")
        o_s, pos, sec = o_s[order], pos[order], sec[order]
        vis = s_vis[o_s]
        m_idx = s_market[o_s]
        surf_w = np.array([sp["surfaces"][s]["weight"] for s in w.surfaces])
        cat_w = np.array([sp["categories"][c]["weight"] for c in w.categories])
        surf = rng.choice(len(w.surfaces), N, p=surf_w / surf_w.sum())
        cat = rng.choice(len(w.categories), N, p=cat_w / cat_w.sum())
        dev, ten = self.dev[vis], self.tenure[vis]
        # item price (hidden) and its observed band
        med = np.array([sp["categories"][c]["median_price_eur"] for c in w.categories]) * 100.0
        pidx = np.array([sp["markets"][m]["price_index"] for m in w.markets])
        ref = med[cat] * pidx[m_idx]
        price = np.maximum(100, np.rint(ref * np.exp(rng.normal(0, 0.7, N)))).astype(np.int64)
        ratio = price / ref
        price_band = np.where(ratio < 0.7, "p1", np.where(ratio < 1.4, "p2",
                                                          np.where(ratio < 2.5, "p3", "p4")))
        dwell_s = (pos - 1) * gap * np.exp(rng.normal(0, 0.5, N))
        dwell_band = np.where(dwell_s < 30, "d0", np.where(dwell_s < 90, "d1", "d2"))
        # eligibility
        elig = np.zeros((N, A), dtype=bool)
        elig[:, 0] = True
        for a in range(1, A):
            row = arms.loc[a]
            mk = np.isin(np.array(w.markets)[m_idx], row["markets"])
            sf = np.isin(np.array(w.surfaces)[surf], row["surfaces"])
            ct = self.rel[a][cat] > 0
            active = row["flight_start_day"] <= d <= row["flight_end_day"]
            elig[:, a] = mk & sf & ct & active
        # ---- probabilities --------------------------------------------------------------
        g = lambda tbl, names, key: np.array([sp[tbl][n][key] for n in names])  # noqa: E731
        org_rate = np.array([sp["categories"][c]["org_rate"] for c in w.categories])[cat]
        p0 = (org_rate * g("surfaces", w.surfaces, "org_mult")[surf]
              * g("markets", w.markets, "org_mult")[m_idx]
              * self.intent[vis] * g("devices", w.devices, "org_mult")[dev]
              * g("tenure", w.tenures, "org_mult")[ten]
              * (1 + beh["depth_org_gain"] * (pos - 1)) * w.category_org_mult(d)[cat])
        p0 = np.clip(p0, 0, 0.6)
        ten_sens = g("tenure", w.tenures, "ad_sensitivity")[ten]
        lg0 = (logit(beh["base_exit_prob"]) + self.exit_prone[vis]
               + g("surfaces", w.surfaces, "exit_shift")[surf]
               + g("devices", w.devices, "exit_shift")[dev]
               + g("tenure", w.tenures, "exit_shift")[ten] - beh["depth_exit_decay"] * (pos - 1))
        p_exit = expit(lg0[:, None] + arms["exit_shift"].to_numpy()[None, :] * ten_sens[:, None])
        ctr_ctx = (g("surfaces", w.surfaces, "ctr_mult")[surf] * g("devices", w.devices, "ctr_mult")[dev]
                   * self.affinity[vis] * ten_sens / (1 + beh["depth_ctr_decay"] * (pos - 1)))
        ctr = np.clip(arms["base_ctr"].to_numpy()[None, :] * self.rel[:, cat].T * ctr_ctx[:, None], 0, 0.5)
        ctr = np.where(elig, ctr, 0.0)
        ctr[:, 0] = 0.0
        is_ext = (arms["kind"] == EXTERNAL).to_numpy()
        is_int = (arms["kind"] == INTERNAL).to_numpy()
        conv = np.clip(arms["conv_rate"].to_numpy()[None, :] * self.svc_aff[vis][:, None], 0, 0.6) * is_int
        valid_p = (1.0 - arms["invalid_rate"].to_numpy())[None, :] * is_ext
        dsp = beh["displacement"]
        d_view = np.where(is_ext, dsp["view_ext"], np.where(is_int, dsp["view_int"], 0.0))[None, :]
        chi = np.where(is_ext[None, :], ctr * dsp["click_ext"], ctr * conv * dsp["svc_conv"])
        # ---- expectations (truth) -------------------------------------------------------
        e_org = p0[:, None] * (1 - d_view) * (1 - chi) * (1 - p_exit * dsp["exit"])
        exp = dict(click=ctr, valid=ctr * valid_p, svc=ctr * conv, org=e_org, exit=p_exit)
        for k in exp:
            exp[k] = np.where(elig, exp[k], 0.0)
        # ---- potential outcomes, common random numbers across arms --------------------------
        u = lambda *shape: rng_out.random(shape)  # noqa: E731
        u_click, u_valid, u_conv = u(N, A), u(N, A), u(N, A)
        u_dv, u_dc = u(N, A), u(N, A)
        u_exit, u_org, u_de = u(N), u(N), u(N)
        click = (u_click < ctr) & elig
        valid = click & (u_valid < valid_p) & is_ext[None, :]
        svc = click & (u_conv < conv) & is_int[None, :]
        exit_ = (u_exit[:, None] < p_exit) & elig
        disp = ((u_dv < d_view) | (click & is_ext[None, :] & (u_dc < dsp["click_ext"]))
                | (svc & (u_dc < dsp["svc_conv"])) | (exit_ & (u_de[:, None] < dsp["exit"])))
        org = (u_org[:, None] < p0[:, None]) & ~disp & elig
        pot = {k: v.astype(np.int8) for k, v in
               dict(click=click, valid=valid, svc=svc, org=org, exit=exit_).items()}
        # ---- frames -----------------------------------------------------------------------
        band = w.demand_band(vol)[m_idx]
        sess_id = d * 10**6 + o_s
        obs = pd.DataFrame({
            "opp_id": d * 10**6 + np.arange(N, dtype=np.int64),
            "event_time": BASE_DATE + pd.to_timedelta(d * 86400 + sec, unit="s"),
            "day": np.full(N, d, dtype=np.int64),
            "visitor_id": vis.astype(np.int64) + 1,
            "session_id": sess_id.astype(np.int64),
            "market": np.array(w.markets)[m_idx], "surface": np.array(w.surfaces)[surf],
            "category": np.array(w.categories)[cat], "device": np.array(w.devices)[dev],
            "tenure_band": np.array(w.tenures)[ten],
            "prior_ad_click_band": np.array(["0", "1-2", "3+"])[self.prior_band[vis]],
            "dwell_band": dwell_band, "hour_band": HOUR_BAND[sec // 3600],
            "dow": np.full(N, DOW[d % 7]), "demand_band": band, "item_price_band": price_band,
            "session_depth": pos.astype(np.int64)})
        latent = pd.DataFrame({
            "lat_affinity_ad": self.affinity[vis], "lat_intent": self.intent[vis],
            "lat_svc_aff": self.svc_aff[vis], "lat_exit_prone": self.exit_prone[vis],
            "lat_item_price_cents": price, "lat_p_org_base": p0})
        return Traffic(obs=obs, elig=elig, latent=latent, item_price=price, pot=pot, exp=exp)

    def days(self, start: int, n: int) -> Traffic:
        return concat_traffic([self.day(d) for d in range(start, start + n)])


# ---- exploration (logging) policy -------------------------------------------------------
def logging_probs(world: World, depth: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Known assignment probabilities of the randomized exploration policy, [N, A].

    A tempered, context-dependent weighting mixed with a uniform floor over eligible arms,
    so every eligible arm has probability >= uniform_mix / n_eligible > 0."""
    lp = world.spec["logging_policy"]
    kinds = world.arms["kind"].to_numpy()
    base = np.where(kinds == EXTERNAL, lp["ext_weight"],
                    np.where(kinds == INTERNAL, lp["int_weight"], lp["organic_weight"]))
    wt = np.ones((len(depth), 1)) * base[None, :]
    wt = np.where((kinds == EXTERNAL)[None, :] & (depth >= 3)[:, None],
                  wt * (1 + lp["deep_session_ext_boost"]), wt)
    wt = np.where(elig, wt, 0.0)
    n_el = elig.sum(1, keepdims=True)
    return (1 - lp["uniform_mix"]) * wt / wt.sum(1, keepdims=True) + lp["uniform_mix"] * elig / n_el


def sample_log(world: World, econ: Econ, tr: Traffic, log_seed: int) -> pd.DataFrame:
    """Apply the exploration policy to traffic and return the OBSERVED log frame."""
    rng = np.random.default_rng([log_seed, 99, int(tr.obs["day"].iloc[0])])
    P = logging_probs(world, tr.obs["session_depth"].to_numpy(), tr.elig)
    cum = np.cumsum(P, axis=1)
    u = rng.random(len(P))[:, None]
    a = np.minimum((cum < u).sum(1), P.shape[1] - 1)
    bad = ~tr.elig[np.arange(len(a)), a]      # float round-off guard
    a[bad] = 0
    prop = P[np.arange(len(a)), a]
    take = lambda arr: np.take_along_axis(arr, a[:, None], 1)[:, 0].astype(np.int64)  # noqa: E731
    click, valid, svc, org, ex = (take(tr.pot[k]) for k in ("click", "valid", "svc", "org", "exit"))
    gmv = org * tr.item_price
    m = money(econ, a, valid, svc, org, gmv)
    log = tr.obs.copy()
    log["eligible_mask"] = (tr.elig.astype(np.int64) << np.arange(tr.elig.shape[1])).sum(1)
    log["n_eligible"] = tr.elig.sum(1)
    log["action"] = a
    log["action_name"] = np.array(world.arm_names())[a]
    log["propensity"] = prop
    log["click"], log["valid_click"], log["svc_conv"], log["org_purchase"] = click, valid, svc, org
    log["gmv_cents"] = gmv
    log["early_exit"] = ex
    for k in ("ad_receipts_cents", "marketplace_margin_cents", "service_margin_cents",
              "variable_cost_cents", "net_cents"):
        log[k] = m[k]
    return log
