"""Off-policy evaluation on randomized logs (IPW, self-normalized IPW, doubly robust),
overlap diagnostics and visitor-clustered uncertainty. No simulator import."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_se(psi: np.ndarray, cluster: np.ndarray) -> float:
    """Cluster-robust SE of mean(psi): sqrt( G/(G-1) * sum_g (sum_{i in g}(psi_i-mean))^2 ) / n."""
    n = len(psi)
    codes, _ = pd.factorize(cluster)
    G = codes.max() + 1
    s = np.bincount(codes, weights=psi - psi.mean(), minlength=G)
    if G < 2:
        return float("nan")
    return float(np.sqrt(G / (G - 1) * (s ** 2).sum()) / n)


def overlap_diagnostics(match: np.ndarray, p: np.ndarray, thin: float = 0.02) -> dict:
    w = match / p
    sw = w.sum()
    ess = float(sw ** 2 / (w ** 2).sum()) if sw > 0 else 0.0
    n = len(p)
    return dict(n=int(n), n_matched=int(match.sum()), matched_share=float(match.mean()),
                min_propensity_matched=float(p[match > 0].min()) if match.any() else float("nan"),
                max_weight=float(w.max()), ess=ess, ess_share_of_n=ess / n,
                thin_support_share=float(((p < thin) & (match > 0)).sum() / max(match.sum(), 1)))


def estimate(y: np.ndarray, p: np.ndarray, logged: np.ndarray, target: np.ndarray,
             q_target: np.ndarray, q_logged: np.ndarray, cluster: np.ndarray) -> dict:
    """Value of a deterministic target policy.

    y        realized metric of the logged action
    p        known logging probability of the logged action (> 0)
    logged   logged arm; target: arm chosen by the target policy for the same context
    q_target model prediction of the metric under the target arm; q_logged under the logged arm
    """
    m = (logged == target).astype(float)
    n = len(y)
    psi_ipw = m * y / p
    psi_dr = q_target + m * (y - q_logged) / p
    psi_dm = q_target
    ipw, dr, dm = psi_ipw.mean(), psi_dr.mean(), psi_dm.mean()
    sw = (m / p).sum()
    snips = float((m * y / p).sum() / sw) if sw > 0 else float("nan")
    psi_sn = (m / p) * (y - snips) / ((m / p).mean()) + snips if sw > 0 else np.full(n, np.nan)
    return dict(
        ipw=ipw, ipw_se=cluster_se(psi_ipw, cluster), snips=snips, snips_se=cluster_se(psi_sn, cluster),
        dr=dr, dr_se=cluster_se(psi_dr, cluster), dm=dm, dm_se=cluster_se(psi_dm, cluster),
        psi_dr=psi_dr, psi_ipw=psi_ipw, **overlap_diagnostics(m, p))


def diff_se(psi_a: np.ndarray, psi_b: np.ndarray, cluster: np.ndarray) -> tuple[float, float]:
    d = psi_a - psi_b
    return float(d.mean()), cluster_se(d, cluster)
