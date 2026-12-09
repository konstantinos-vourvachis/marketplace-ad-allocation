"""Figures, summary.json, decision memo and README tables - all generated from saved results.

Nothing here contains hard-coded outcomes: every number comes from the CSV/JSON files written
by `adalloc run`; verdict sentences are derived from confidence intervals."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

NAMES = {
    "organic_only": "Organic only (baseline)",
    "heuristic": "Commercial heuristic (tuned)",
    "learned_ridge": "Learned: ridge + pacing (primary)",
    "learned_ridge_no_pacing": "Learned: ridge, no pacing",
    "learned_direct_ridge": "Learned: direct ridge (ablation)",
    "learned_gbm": "Learned: gradient boosting (complex)",
    "max_clicks": "Diagnostic: maximize clicks",
    "max_receipts": "Diagnostic: maximize ad receipts",
    "max_gmv": "Diagnostic: maximize GMV",
    "oracle_reference": "Simulator oracle (reference only)",
}
ORDER = list(NAMES)
C_GREY, C_BLUE, C_ORANGE, C_RED, C_TEAL = "#8a8f98", "#2c6fbb", "#d98324", "#c0392b", "#2a9d8f"
MARK_S, MARK_E = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _ci(m, lo, hi, d=2, sign=False):
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def _rows(tab: pd.DataFrame) -> pd.DataFrame:
    tab = tab.copy()
    tab["o"] = tab["policy"].map({p: i for i, p in enumerate(ORDER)})
    return tab.sort_values("o").drop(columns="o")


# ----------------------------------------------------------------------------------------------
def verdict_vs(row, label: str) -> str:
    lo, hi, m = row["net_eur_per_1k_vs_heuristic_ci_lo"], row["net_eur_per_1k_vs_heuristic_ci_hi"], row["net_eur_per_1k_vs_heuristic"]
    if lo > 0:
        return f"{label} beats the heuristic by {_ci(m, lo, hi, 2, True)} EUR per 1,000 opportunities (95% CI excludes 0)"
    if hi < 0:
        return f"{label} loses to the heuristic by {_ci(m, lo, hi, 2, True)} EUR per 1,000 opportunities (95% CI excludes 0)"
    return f"{label} is statistically indistinguishable from the heuristic ({_ci(m, lo, hi, 2, True)} EUR per 1,000, 95% CI includes 0)"


def sweep_findings(grid: pd.DataFrame) -> dict:
    p = grid[grid["policy"] == "learned_ridge"].copy()
    o = p[["partner_price_mult", "service_margin_mult", "oracle_ext_minus_int_eur_per_1k",
           "oracle_share_external", "oracle_share_internal", "oracle_share_organic"]]
    sign = np.sign(o["oracle_ext_minus_int_eur_per_1k"])
    changed = bool(sign.nunique() > 1)
    msg = []
    if changed:
        for sm, d in o.groupby("service_margin_mult"):
            d = d.sort_values("partner_price_mult")
            s = np.sign(d["oracle_ext_minus_int_eur_per_1k"].to_numpy())
            if len(set(s)) > 1:
                k = int(np.argmax(s > 0)) if s[0] <= 0 else int(np.argmax(s <= 0))
                lo, hi = d["partner_price_mult"].iloc[max(k - 1, 0)], d["partner_price_mult"].iloc[k]
                msg.append(f"at service-margin x{sm:g} the best paid type flips between partner-price x{lo:g} and x{hi:g}")
    learned_mod = p.assign(mod=np.where(p["share_external"] > p["share_internal"], "external", "internal"))
    mod_changed = learned_mod["mod"].nunique() > 1
    return dict(oracle_preferred_type_changes=changed, details=msg, learned_modal_paid_changes=bool(mod_changed),
                learned_modal=learned_mod[["partner_price_mult", "service_margin_mult", "mod"]].to_dict("records"))


# ----------------------------------------------------------------------------------------------
def fig_comparison(tab, ope, cfg, path):
    tab = _rows(tab)
    ref = tab[~tab["policy"].isin(["heuristic", "organic_only"])]
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.8), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1.05]))
    # (a) incremental net vs heuristic (paired, 95% CI)
    d = tab[tab["policy"] != "heuristic"].iloc[::-1]
    y = np.arange(len(d))
    col = [C_BLUE if p == "learned_ridge" else (C_TEAL if p.startswith("learned") else
           (C_ORANGE if p.startswith("max") else C_GREY)) for p in d["policy"]]
    m, lo, hi = d["net_eur_per_1k_vs_heuristic"], d["net_eur_per_1k_vs_heuristic_ci_lo"], d["net_eur_per_1k_vs_heuristic_ci_hi"]
    ax[0].barh(y, m, color=col, alpha=.9)
    ax[0].errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor="black", capsize=3, lw=1)
    ax[0].axvline(0, color="black", lw=.8)
    ax[0].set_yticks(y, [NAMES[p] for p in d["policy"]], fontsize=8)
    ax[0].set_xlabel("net contribution vs heuristic, EUR per 1,000 opps\n(paired over seeds, 95% CI)")
    ax[0].set_title("A. Budget-constrained sequential simulation", fontsize=10, loc="left")
    # (b) exit increase vs organic with guardrail
    e = tab.iloc[::-1]
    y2 = np.arange(len(e))
    ax[1].barh(y2, e["exit_increase_vs_organic"] * 100, color=[C_RED if v > cfg["guardrail"]["max_relative_exit_increase"] else C_GREY for v in e["exit_increase_vs_organic"]])
    ax[1].axvline(cfg["guardrail"]["max_relative_exit_increase"] * 100, color=C_RED, ls="--", lw=1)
    ax[1].text(cfg["guardrail"]["max_relative_exit_increase"] * 100, len(e) - .4, " guardrail (business target)", color=C_RED, fontsize=8, va="bottom")
    ax[1].set_yticks(y2, [NAMES[p] for p in e["policy"]], fontsize=8)
    ax[1].set_xlabel("early exits vs organic-only, % (mean over seeds)")
    ax[1].set_title("B. UX guardrail", fontsize=10, loc="left")
    # (c) OPE vs truth for net
    o = ope[ope["metric"] == "net"].copy()
    o = o[o["policy"].isin(["organic_only", "heuristic", "learned_ridge_no_pacing", "learned_direct_ridge", "learned_gbm", "max_receipts", "max_clicks"])]
    base = o.set_index("policy").loc["organic_only", "truth"]
    yy = np.arange(len(o))[::-1]
    ax[2].errorbar(o["dr"] - base, yy + .12, xerr=1.96 * o["dr_se"], fmt="o", color=C_BLUE, label="DR estimate (95% CI)", capsize=2, ms=4)
    ax[2].plot(o["truth"] - base, yy - .12, "D", color="black", ms=4, label="simulator truth")
    ax[2].set_yticks(yy, [NAMES[p].replace("Learned: ", "L: ").replace("Diagnostic: ", "D: ") for p in o["policy"]], fontsize=8)
    ax[2].axvline(0, color="black", lw=.6)
    ax[2].set_xlabel("net vs organic-only, EUR per 1,000 opps")
    ax[2].set_title("C. Row-wise OPE vs known value (fixed policies)", fontsize=10, loc="left")
    ax[2].legend(fontsize=8, loc="upper right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _viol(grid, cfg_g):
    """(partner, service) -> (heuristic violates guardrail, learned violates guardrail)."""
    h = grid[grid["policy"] == "heuristic"].set_index(["partner_price_mult", "service_margin_mult"])["exit_increase_vs_organic"]
    l = grid[grid["policy"] == "learned_ridge"].set_index(["partner_price_mult", "service_margin_mult"])["exit_increase_vs_organic"]
    return {k: (bool(h[k] > cfg_g), bool(l[k] > cfg_g)) for k in h.index}


def fig_sweeps(grid, lc, path, g=0.10):
    viol = _viol(grid, g)
    p = grid[grid["policy"] == "learned_ridge"]
    pm = sorted(p["partner_price_mult"].unique())
    sm = sorted(p["service_margin_mult"].unique())
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for k, (col, ttl, cm) in enumerate([
            ("net_vs_heuristic", "A. Learned (ridge+pacing) minus heuristic, EUR per 1,000 opps\n(* CI excludes 0; \u2020 heuristic breaks the exit guardrail; \u2021 learned does)", "RdBu"),
            ("oracle_ext_minus_int_eur_per_1k", "B. True value of best external minus best internal\n(simulator truth, no guardrail), EUR per 1,000", "PuOr")]):
        M = p.pivot(index="service_margin_mult", columns="partner_price_mult", values=col).loc[sm, pm]
        v = np.nanmax(np.abs(M.to_numpy())) or 1
        im = ax[k].imshow(M.to_numpy(), origin="lower", cmap=cm, vmin=-v, vmax=v, aspect="auto")
        ax[k].set_xticks(range(len(pm)), [f"x{x:g}" for x in pm])
        ax[k].set_yticks(range(len(sm)), [f"x{x:g}" for x in sm])
        ax[k].set_xlabel("partner price (CPC) multiplier")
        ax[k].set_ylabel("internal-service margin multiplier")
        ax[k].set_title(ttl, fontsize=10, loc="left")
        for i in range(len(sm)):
            for j in range(len(pm)):
                val = M.to_numpy()[i, j]
                star = ""
                if col == "net_vs_heuristic":
                    r = p[(p["partner_price_mult"] == pm[j]) & (p["service_margin_mult"] == sm[i])].iloc[0]
                    star = "*" if (r["net_vs_heuristic_ci_lo"] > 0 or r["net_vs_heuristic_ci_hi"] < 0) else ""
                vh, vl = viol[(pm[j], sm[i])]
                tag = (star + ("\u2020" if vh else "") + ("\u2021" if vl else "")) if col == "net_vs_heuristic" else ""
                ax[k].text(j, i, f"{val:+.2f}{tag}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax[k], fraction=.046)
    if len(lc):
        for pol, c in (("learned_ridge", C_BLUE), ("learned_gbm", C_TEAL), ("heuristic", C_GREY)):
            d = lc[lc["policy"] == pol].sort_values("train_days")
            x = d["train_rows"]
            ax[2].errorbar(x, d["net_eur_per_1k_vs_organic"], yerr=[d["net_eur_per_1k_vs_organic"] - d["net_eur_per_1k_vs_organic_ci_lo"],
                                                                  d["net_eur_per_1k_vs_organic_ci_hi"] - d["net_eur_per_1k_vs_organic"]],
                           marker="o", color=c, label=NAMES[pol], capsize=2, ms=4)
        ax[2].axhline(0, color="black", lw=.7)
        ax[2].set_xscale("log")
        ax[2].set_xlabel("logged training rows (log scale)")
        ax[2].set_ylabel("net vs organic-only, EUR per 1,000")
        ax[2].set_title("C. Failure case: too little exploration data", fontsize=10, loc="left")
        ax[2].legend(fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def build(cfg: dict, out: Path, write_docs: bool = False) -> dict:
    out = Path(out)
    tab = pd.read_csv(out / "policy_comparison.csv")
    ope = pd.read_csv(out / "ope_estimates.csv")
    opd = pd.read_csv(out / "ope_differences.csv")
    grid = pd.read_csv(out / "sweep_grid.csv")
    lc = pd.read_csv(out / "failure_learning_curve.csv")
    be = pd.read_csv(out / "budget_effect.csv")
    seeds = pd.read_csv(out / "seed_level.csv")
    bsw = pd.read_csv(out / "sweep_budget.csv") if (out / "sweep_budget.csv").exists() else pd.DataFrame()
    tuning = json.loads((out / "tuning.json").read_text())
    meta = json.loads((out / "metadata.json").read_text())
    g = cfg["guardrail"]["max_relative_exit_increase"]
    T = tab.set_index("policy")

    # ---- derived numbers ------------------------------------------------------------------
    lr, hr = T.loc["learned_ridge"], T.loc["heuristic"]
    # complexity: gbm vs ridge (both without pacing), paired by seed
    s = seeds.pivot(index="seed", columns="policy", values="net_eur_per_1k")
    d = (s["learned_gbm"] - s["learned_ridge_no_pacing"]).to_numpy()
    tc = stats.t.ppf(0.975, len(d) - 1)
    cx = dict(mean=float(d.mean()), lo=float(d.mean() - tc * d.std(ddof=1) / np.sqrt(len(d))),
              hi=float(d.mean() + tc * d.std(ddof=1) / np.sqrt(len(d))))
    d2 = (s["learned_direct_ridge"] - s["learned_ridge_no_pacing"]).to_numpy()
    cx2 = dict(mean=float(d2.mean()), lo=float(d2.mean() - tc * d2.std(ddof=1) / np.sqrt(len(d2))),
               hi=float(d2.mean() + tc * d2.std(ddof=1) / np.sqrt(len(d2))))
    sf = sweep_findings(grid)
    lcw = lc[lc["policy"] == "learned_ridge"].sort_values("train_days")
    fail = lcw[(lcw["net_eur_per_1k_vs_heuristic_ci_hi"] < 0) | (lcw["net_eur_per_1k_vs_organic_ci_hi"] < 0)]
    bw = be.set_index("policy")
    on = ope[(ope["metric"] == "net")]
    cover = int(on["dr_covers_truth"].sum()), len(on)
    cover_ipw = int(on["ipw_covers_truth"].sum()), len(on)
    cov_all = ope
    summary = dict(
        config=cfg["name"], n_seeds=int(lr["n_seeds"]),
        primary=dict(net_eur_per_1k=lr["net_eur_per_1k"], vs_heuristic=lr["net_eur_per_1k_vs_heuristic"],
                     vs_heuristic_ci=[lr["net_eur_per_1k_vs_heuristic_ci_lo"], lr["net_eur_per_1k_vs_heuristic_ci_hi"]],
                     vs_organic=lr["net_eur_per_1k_vs_organic"],
                     vs_organic_ci=[lr["net_eur_per_1k_vs_organic_ci_lo"], lr["net_eur_per_1k_vs_organic_ci_hi"]],
                     exit_increase_vs_organic=lr["exit_increase_vs_organic"],
                     seeds_within_guardrail=int(lr["seeds_within_guardrail"])),
        heuristic=dict(net_eur_per_1k=hr["net_eur_per_1k"], vs_organic=hr["net_eur_per_1k_vs_organic"],
                       vs_organic_ci=[hr["net_eur_per_1k_vs_organic_ci_lo"], hr["net_eur_per_1k_vs_organic_ci_hi"]],
                       exit_increase_vs_organic=hr["exit_increase_vs_organic"],
                       seeds_within_guardrail=int(hr["seeds_within_guardrail"])),
        verdict=verdict_vs(lr, "The learned ridge policy"),
        complexity=dict(gbm_minus_ridge=cx, direct_minus_structured_ridge=cx2),
        sweeps=sf, ope_dr_ci_covers_truth_net=cover, ope_ipw_ci_covers_truth_net=cover_ipw,
        ope_dr_ci_covers_truth_all=[int(cov_all["dr_covers_truth"].sum()), len(cov_all)],
        learning_curve_failures=fail[["train_days", "train_rows", "net_eur_per_1k_vs_heuristic", "net_eur_per_1k_vs_organic"]].to_dict("records"),
        budget_effect=be.set_index("policy")["budget_effect"].to_dict())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    fig_comparison(tab, ope, cfg, out / "policy_comparison.png")
    fig_sweeps(grid, lc, out / "assumption_sweeps.png", g)

    if write_docs:
        _write_memo(cfg, out, tab, ope, opd, grid, lc, be, bsw, tuning, meta, summary, cx, cx2, sf, fail)
        _inject_readme(cfg, out, tab, ope, opd, grid, lc, be, bsw, tuning, meta, summary, cx, cx2, sf, fail)
    return summary


# ----------------------------------------------------------------------------------------------
def _main_table(tab: pd.DataFrame) -> str:
    rows = []
    for _, r in _rows(tab).iterrows():
        rows.append({
            "Policy": NAMES[r["policy"]],
            "Net EUR / 1k": _ci(r["net_eur_per_1k"], r["net_eur_per_1k_ci_lo"], r["net_eur_per_1k_ci_hi"]),
            "vs heuristic (paired)": "-" if r["policy"] == "heuristic" else _ci(
                r["net_eur_per_1k_vs_heuristic"], r["net_eur_per_1k_vs_heuristic_ci_lo"], r["net_eur_per_1k_vs_heuristic_ci_hi"], 2, True),
            "Ad receipts": f"{r['ad_receipts_eur_per_1k']:.2f}",
            "Mkt margin": f"{r['marketplace_margin_eur_per_1k']:.2f}",
            "Svc margin": f"{r['service_margin_eur_per_1k']:.2f}",
            "Var. cost": f"{r['variable_cost_eur_per_1k']:.2f}",
            "Early exits / 1k": f"{r['early_exits_per_1k']:.2f}",
            "Exit vs organic": f"{r['exit_increase_vs_organic'] * 100:+.1f}%",
            "Mix org/ext/int %": f"{r['share_organic'] * 100:.0f}/{r['share_external'] * 100:.0f}/{r['share_internal'] * 100:.0f}",
            "Budget util.": "-" if pd.isna(r["budget_utilization"]) else f"{r['budget_utilization'] * 100:.1f}%",
            "Overspend (EUR, all seeds)": "-" if pd.isna(r["overspend_cents"]) else f"{r['overspend_cents'] * r['n_seeds'] / 100:.2f}"})
    return _md(pd.DataFrame(rows))


def _counts_table(tab: pd.DataFrame) -> str:
    rows = []
    for _, r in _rows(tab).iterrows():
        rows.append({"Policy": NAMES[r["policy"]], "Seeds": int(r["n_seeds"]), "Opportunities": f"{int(r['opportunities_total']):,}",
                     "Clicks": f"{int(r['clicks_total']):,}", "Valid ext. clicks": f"{int(r['valid_external_clicks_total']):,}",
                     "Service conv.": f"{int(r['service_conversions_total']):,}", "Organic orders": f"{int(r['organic_orders_total']):,}",
                     "Early exits": f"{int(r['early_exits_total']):,}", "Seeds within guardrail": f"{int(r['seeds_within_guardrail'])}/{int(r['n_seeds'])}",
                     "Seeds better than heuristic": "-" if r["policy"] == "heuristic" else f"{int(r['seeds_better_vs_heuristic'])}/{int(r['n_seeds'])}"})
    return _md(pd.DataFrame(rows))


def _ope_table(ope: pd.DataFrame) -> str:
    o = ope[ope["metric"] == "net"]
    rows = []
    for p in ORDER:
        r = o[o["policy"] == p]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"Policy": NAMES[p], "Known value (sim)": f"{r['truth']:.2f}",
                     "DR": _ci(r["dr"], r["dr"] - 1.96 * r["dr_se"], r["dr"] + 1.96 * r["dr_se"]),
                     "IPW": f"{r['ipw']:.2f} (SE {r['ipw_se']:.2f})", "SNIPS": f"{r['snips']:.2f}" if pd.notna(r["snips"]) else "-",
                     "DR err / SE": f"{r['dr_err_in_se']:+.2f}" if pd.notna(r["dr_err_in_se"]) else "-",
                     "Matched rows": f"{int(r['n_matched']):,}", "ESS (% of n)": f"{r['ess_share_of_n'] * 100:.1f}%",
                     "Min matched p": f"{r['min_propensity_matched']:.3f}" if pd.notna(r["min_propensity_matched"]) else "-",
                     "Max weight": f"{r['max_weight']:.1f}"})
    return _md(pd.DataFrame(rows))


def _sweep_table(grid: pd.DataFrame, g: float) -> str:
    viol = _viol(grid, g)
    p = grid[grid["policy"] == "learned_ridge"]
    pm = sorted(p["partner_price_mult"].unique())
    rows = []
    for sm in sorted(p["service_margin_mult"].unique()):
        r = {"Service margin \\ partner price": f"x{sm:g}"}
        for x in pm:
            c = p[(p["partner_price_mult"] == x) & (p["service_margin_mult"] == sm)].iloc[0]
            star = "*" if (c["net_vs_heuristic_ci_lo"] > 0 or c["net_vs_heuristic_ci_hi"] < 0) else ""
            ei = "ext" if c["oracle_ext_minus_int_eur_per_1k"] > 0 else "int"
            vh, vl = viol[(x, sm)]
            r[f"x{x:g}"] = f"{c['net_vs_heuristic']:+.2f}{star}{chr(0x2020) if vh else ''}{chr(0x2021) if vl else ''} ({ei})"
        rows.append(r)
    return _md(pd.DataFrame(rows))


def _budget_table(bsw: pd.DataFrame) -> str:
    if not len(bsw):
        return "(not run)"
    rows = []
    for _, r in bsw[bsw["policy"].isin(["heuristic", "learned_ridge", "learned_ridge_no_pacing"])].sort_values(["budget_mult", "policy"]).iterrows():
        rows.append({"Budget x": f"{r['budget_mult']:g}", "Policy": NAMES[r["policy"]],
                     "Net vs organic": _ci(r["net_vs_organic"], r["net_vs_organic_ci_lo"], r["net_vs_organic_ci_hi"], 2, True),
                     "Budget util.": f"{r['budget_utilization'] * 100:.0f}%",
                     "Overspend EUR / seed": f"{r['overspend_cents'] / 100:.2f}",
                     "Exit vs organic": f"{r['exit_increase_vs_organic'] * 100:+.1f}%"})
    return _md(pd.DataFrame(rows))


def _lc_table(lc: pd.DataFrame) -> str:
    rows = []
    for _, r in lc[lc["policy"].isin(["learned_ridge", "learned_gbm", "heuristic"])].sort_values(["train_days", "policy"]).iterrows():
        rows.append({"Train days": int(r["train_days"]), "Rows": f"{int(r['train_rows']):,}", "Policy": NAMES[r["policy"]],
                     "vs organic": _ci(r["net_eur_per_1k_vs_organic"], r["net_eur_per_1k_vs_organic_ci_lo"], r["net_eur_per_1k_vs_organic_ci_hi"], 2, True),
                     "vs heuristic": "-" if r["policy"] == "heuristic" else _ci(r["net_eur_per_1k_vs_heuristic"], r["net_eur_per_1k_vs_heuristic_ci_lo"], r["net_eur_per_1k_vs_heuristic_ci_hi"], 2, True),
                     "Exit vs organic": f"{r['exit_increase_vs_organic'] * 100:+.1f}%"})
    return _md(pd.DataFrame(rows))


def _headline(cfg, summary, tab):
    P, H = summary["primary"], summary["heuristic"]
    g = cfg["guardrail"]["max_relative_exit_increase"]
    return (f"**{summary['verdict']}.** Over {summary['n_seeds']} independent evaluation seeds the primary learned policy earns "
            f"{P['net_eur_per_1k']:.2f} EUR net contribution per 1,000 eligible opportunities "
            f"({P['vs_organic']:+.2f} vs organic-only, 95% CI {P['vs_organic_ci'][0]:+.2f} to {P['vs_organic_ci'][1]:+.2f}); the tuned heuristic earns "
            f"{H['vs_organic']:+.2f} vs organic-only (CI {H['vs_organic_ci'][0]:+.2f} to {H['vs_organic_ci'][1]:+.2f}). "
            f"Early exits rise {P['exit_increase_vs_organic'] * 100:+.1f}% (learned) and {H['exit_increase_vs_organic'] * 100:+.1f}% (heuristic) against the "
            f"+{g * 100:.0f}% guardrail (a business target, not a measurement); the learned policy is inside the guardrail in "
            f"{P['seeds_within_guardrail']}/{summary['n_seeds']} seeds, the heuristic in {H['seeds_within_guardrail']}/{summary['n_seeds']}.")


def _write_memo(cfg, out, tab, ope, opd, grid, lc, be, bsw, tuning, meta, summary, cx, cx2, sf, fail):
    P, H = summary["primary"], summary["heuristic"]
    n = summary["n_seeds"]
    g = cfg["guardrail"]["max_relative_exit_increase"]
    better = P["vs_heuristic_ci"][0] > 0
    guard_ok = P["seeds_within_guardrail"] >= 0.9 * n
    if better and guard_ok:
        rec = ("**Recommendation: run the learned policy as a guarded A/B test against the heuristic.** "
               "The simulated gain is real relative to its noise, but it is simulated: confirm it online before any rollout.")
    elif better:
        rec = ("**Recommendation: do not ship yet.** The learned policy earns more but breaks the exit guardrail in too many seeds; "
               "re-tune the exit price on a longer validation window first.")
    else:
        rec = ("**Recommendation: keep the tuned heuristic and spend the effort on exploration data, not on model complexity.** "
               "The learned policy shows no detectable advantage over it in this benchmark.")
    gb = ("gradient boosting does not pay off" if cx["hi"] <= 0 or (cx["lo"] <= 0 <= cx["hi"]) else "gradient boosting pays off")
    lr = tab.set_index("policy")
    mc, mr, mg = lr.loc["max_clicks"], lr.loc["max_receipts"], lr.loc["max_gmv"]
    txt = f"""# Decision memo: external ads vs internal promotions vs organic in the feed

*All figures are from a seeded simulation of a fictional marketplace. They are not observed business results.*

**Decision.** For each eligible feed opportunity choose a paid external ad, an internal service promotion, or the organic result, to maximise net contribution per 1,000 opportunities subject to a user-experience guardrail (early exits at most +{g * 100:.0f}% over organic-only, a business target) and daily campaign budgets.

{rec}

**Evidence** ({n} independent evaluation seeds, same traffic and random draws for every policy, paired differences):

- {summary['verdict']}.
- Net contribution per 1,000 opportunities: organic-only {lr.loc['organic_only', 'net_eur_per_1k']:.2f} EUR; heuristic {lr.loc['heuristic', 'net_eur_per_1k']:.2f}; learned {lr.loc['learned_ridge', 'net_eur_per_1k']:.2f}. The organic marketplace margin dominates the base: the learned policy adds {(lr.loc['learned_ridge', 'net_eur_per_1k'] / lr.loc['organic_only', 'net_eur_per_1k'] - 1) * 100:+.1f}% over organic-only, so absolute differences between policies are small.
- Guardrail: learned policy inside the guardrail in {P['seeds_within_guardrail']}/{n} seeds (exits {P['exit_increase_vs_organic'] * 100:+.1f}% vs organic); heuristic {H['seeds_within_guardrail']}/{n} ({H['exit_increase_vs_organic'] * 100:+.1f}%).
- Complexity: gradient boosting minus ridge = {cx['mean']:+.2f} EUR per 1,000 (95% CI {cx['lo']:+.2f} to {cx['hi']:+.2f}), so {gb} here. The structured ridge (promotion margin + retained organic margin) vs a direct per-arm ridge on net: {cx2['mean']:+.2f} ({cx2['lo']:+.2f} to {cx2['hi']:+.2f}).
- The three popular metrics answer different questions: a click maximiser reaches {mc['clicks_per_1k']:.1f} clicks per 1,000 (organic: 0) but {mc['exit_increase_vs_organic'] * 100:+.0f}% exits; a receipts maximiser earns {mr['ad_receipts_eur_per_1k']:.2f} EUR of ad receipts per 1,000 but {mr['exit_increase_vs_organic'] * 100:+.0f}% exits and cannibalises {mg['gmv_eur_per_1k'] - mr['gmv_eur_per_1k']:.0f} EUR of GMV per 1,000; GMV is highest with no ads at all ({mg['gmv_eur_per_1k']:.0f} EUR per 1,000). Only net contribution under the guardrail ranks policies by what the business keeps.

**Off-policy check.** On held-out randomized logs the doubly robust CI covered the known simulator value for {summary['ope_dr_ci_covers_truth_net'][0]}/{summary['ope_dr_ci_covers_truth_net'][1]} policies (net) and {summary['ope_dr_ci_covers_truth_all'][0]}/{summary['ope_dr_ci_covers_truth_all'][1]} policy-metric pairs overall. Row-wise estimates assume every chosen ad can be served; budget depletion changes realized net by {be.set_index('policy').loc['max_receipts', 'budget_effect']:+.2f} EUR per 1,000 for the receipts maximiser, which logs cannot reveal.

**Assumption sweeps.** {('The preferred paid action type changes inside the tested range: ' + '; '.join(sf['details']) + '.') if sf['oracle_preferred_type_changes'] else 'The preferred paid action type (external vs internal, by simulator truth) did not change anywhere in the tested ranges of partner price (x0.5 to x1.5) and service margin (x0.25 to x2).'} {('The learned policy\'s modal paid action also changes across the grid.' if sf['learned_modal_paid_changes'] else 'The learned policy\'s modal paid action did not change across the grid.')}

**Failure case.** {('With few logged days the learned ridge policy falls below the benchmark it is meant to beat (train days: ' + ', '.join(str(int(x)) for x in fail['train_days']) + '; see results/failure_learning_curve.csv).') if len(fail) else 'In the tested data volumes the learned ridge policy did not fall significantly below organic-only or the heuristic; see results/failure_learning_curve.csv for the full curve.'}

**Main risks.** (1) Everything rests on simulator assumptions (click, cannibalization, exit effects); real exit harm and long-run value are unmeasured. (2) Offline estimates have thin overlap for rarely logged ads. (3) The guardrail threshold is a business choice, not a result. (4) Test-period shift (holiday-like demand) was deliberately included and is not fully modelled.

**Next step.** Collect a small randomized exploration slice in production with the same logging fields (eligibility, action, propensity) and re-run this benchmark on it before trusting any number here.
"""
    Path("docs").mkdir(exist_ok=True)
    Path("docs/decision_memo.md").write_text(txt, encoding="utf-8")


def _inject_readme(cfg, out, tab, ope, opd, grid, lc, be, bsw, tuning, meta, summary, cx, cx2, sf, fail):
    rp = Path("README.md")
    if not rp.exists():
        return
    P = summary["primary"]
    g = cfg["guardrail"]["max_relative_exit_increase"]
    r = tuning["ridge"]
    duals = r["budget_duals"]
    duals_note = ("Budget duals calibrated on validation were all zero (predicted spend stayed under every budget), so `learned_ridge` and "
                  "`learned_ridge_no_pacing` coincide at the configured budgets; pacing is exercised by the budget-tightness test below."
                  if not duals else f"Budget duals calibrated on validation (arm: price): {duals}.")
    gg = cfg["guardrail"]["max_relative_exit_increase"]
    hv = grid[(grid["policy"] == "heuristic") & (grid["exit_increase_vs_organic"] > gg)].shape[0]
    lv = grid[(grid["policy"] == "learned_ridge") & (grid["exit_increase_vs_organic"] > gg)].shape[0]
    ncell = grid[grid["policy"] == "heuristic"].shape[0]
    block = f"""{MARK_S}
## Result at a glance

*Observed simulated outcomes only; assumptions and business targets are labelled as such below. Generated by `python -m adalloc report` from `results/`.*

**Business decision.** For each eligible feed opportunity, show a paid external ad, an internal marketplace-service promotion, or the organic result, to maximise **net contribution per 1,000 eligible opportunities** (collectible ad receipts + marketplace and service margins - attributable variable costs), subject to a user-experience guardrail and campaign budgets.

{_headline(cfg, summary, tab)}

**Measured comparison** ({summary['n_seeds']} independent seeds x {int(tab.set_index('policy').loc['organic_only', 'opportunities_total'] / summary['n_seeds']):,} test-period opportunities each; identical traffic and random draws for all policies; mean with 95% t-interval across seeds):

{_main_table(tab)}

Counts behind those rates:

{_counts_table(tab)}

**Uncertainty.** Intervals are across independent evaluation seeds; the "vs heuristic" column is a paired difference. Row-wise offline estimates on the randomized test logs (below) use visitor-clustered standard errors. Complexity check: gradient boosting minus ridge = {cx['mean']:+.2f} EUR per 1,000 (95% CI {cx['lo']:+.2f} to {cx['hi']:+.2f}).

**Offline estimates of fixed, unconstrained policies vs the simulator's known value** (net, EUR per 1,000; DR = doubly robust, IPW/SNIPS = inverse-propensity weighting; ESS = effective sample size of the matched importance weights):

{_ope_table(ope)}

**Main limitation.** Everything above is simulated. The click, cannibalization and early-exit effects are assumptions I chose, not measurements; the learned policy can only be as good as that world. See [docs/limitations.md](docs/limitations.md).

**Assumptions vs outcomes.** Assumed: prices, margins, click and exit mechanics, budgets ([configs/world.yaml](configs/world.yaml)). Business targets: the +{g * 100:.0f}% exit guardrail and the 30%-of-full-delivery budgets. Observed (simulated): every number in the tables above.

**Reproduce exactly** (about {meta['runtime_seconds'] / 60:.0f} minutes on {meta['n_jobs']} cores; Python {meta['python']}):

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m adalloc run --config configs/full.yaml
```

![comparison](results/policy_comparison.png)

![sweeps](results/assumption_sweeps.png)

{duals_note}

Tuned on train/validation only (frozen before the test period was opened): exit price lambda = {r['lambda_cents_per_exit']:g} cents per early exit; heuristic = ads only from session depth {r['heuristic']['min_depth']} on, for {r['heuristic']['rate'] * 100:.0f}% of opportunities; ridge hyper-parameters {r['hyperparameters']}.

### Assumption sweeps (learned minus heuristic, EUR per 1,000; `*` = 95% CI excludes 0; `†` = heuristic breaks the exit guardrail in that cell, `‡` = learned does; `(ext)`/`(int)` = better paid action type by simulator truth)

Rows: internal-service margin multiplier; columns: partner price (CPC) multiplier. Each cell re-tunes both policies on validation under the what-if economics. The heuristic breaks the guardrail in {hv}/{ncell} cells, the learned policy in {lv}/{ncell}; a positive entry in a `†` cell is not a like-for-like win for the heuristic.

{_sweep_table(grid, gg)}

{('Preferred paid action type changes in the tested range: ' + '; '.join(sf['details']) + '.') if sf['oracle_preferred_type_changes'] else 'No change in the preferred paid action type occurred in the tested range.'}

### Budget-tightness stress test (all daily budgets scaled; pacing duals re-calibrated on validation)

{_budget_table(bsw)}

### Failure case: logged-data volume

{_lc_table(lc)}
{MARK_E}"""
    s = rp.read_text(encoding="utf-8")
    if MARK_S in s and MARK_E in s:
        a, b = s.index(MARK_S), s.index(MARK_E) + len(MARK_E)
        s = s[:a] + block + s[b:]
        rp.write_text(s, encoding="utf-8")
