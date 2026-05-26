"""
src/inference/romano_wolf.py
----------------------------
Romano-Wolf (2005) step-down multiple-testing procedure with
cluster-bootstrap resampling.

What it does
============
Controls the family-wise error rate (FWER) at level alpha across a family
of K hypotheses by using the joint dependence structure among test
statistics (estimated via the bootstrap). It is more powerful than
Bonferroni / Holm because it accounts for correlation among test
statistics, which is the realistic case in our agentic-commerce design
(many of our coefficients are estimated on the same sessions).

Reference
---------
Romano, J. P., & Wolf, M. (2005). Stepwise multiple testing as formalized
data snooping. Econometrica, 73(4), 1237-1282.

API
===
    pvals, rejected = romano_wolf_step_down(
        stats_obs    = pd.Series  (K,)         test stats (eg t-stats)
        stats_boot   = np.ndarray (B, K)       bootstrap test stats
        alpha        = 0.05
        one_sided    = bool
    )

Where in our pipeline
=====================
* H2:  family = {pos_1, ..., pos_7} position indicators.
* H3:  family = {tau_E, tau_S, tau_U, tau_UxI} signal coefficients.
* H6:  family = 15 off-diagonal pairs in the capability correlation matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _max_t_minus_p(stats_boot: np.ndarray, indices: np.ndarray, one_sided: bool) -> np.ndarray:
    """Helper: column-wise max over a subset of columns; for the recentred
    bootstrap distribution of the maximum test statistic."""
    sub = stats_boot[:, indices]
    if one_sided:
        return sub.max(axis=1)
    return np.abs(sub).max(axis=1)


def romano_wolf_step_down(
    stats_obs: pd.Series,
    stats_boot: np.ndarray,
    *,
    alpha: float = 0.05,
    one_sided: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """
    Romano-Wolf step-down procedure.

    Parameters
    ----------
    stats_obs    pd.Series of K observed test statistics (e.g. t-statistics).
    stats_boot   (B, K) array of bootstrap test statistics, centred at the
                 observed point estimates so that the bootstrap simulates
                 the null distribution.
    alpha        family-wise level.
    one_sided    if True, the test rejects for large positive stats only.

    Returns
    -------
    pvals     pd.Series of step-down adjusted p-values aligned to stats_obs.
    rejected  pd.Series of bool, True iff the i-th hypothesis is rejected at
              the FWER alpha.
    """
    K = stats_obs.shape[0]
    if one_sided:
        rank_stats = stats_obs.to_numpy()
        rank_order = np.argsort(-rank_stats)        # largest first
    else:
        rank_stats = np.abs(stats_obs.to_numpy())
        rank_order = np.argsort(-rank_stats)

    adj_p = np.full(K, np.nan)
    rejected = np.zeros(K, dtype=bool)
    active = list(rank_order)                       # indices not yet rejected

    # Step-down
    while active:
        idx_array = np.array(active, dtype=int)
        # Max of the bootstrap test stats over the active set, gives a
        # critical-value distribution for the largest observed stat.
        bs_max = _max_t_minus_p(stats_boot, idx_array, one_sided=one_sided)

        # Order of the active set by observed statistic (largest first)
        if one_sided:
            order_within = np.argsort(-stats_obs.to_numpy()[idx_array])
        else:
            order_within = np.argsort(-np.abs(stats_obs.to_numpy()[idx_array]))
        top = active[order_within[0]]

        obs_top = stats_obs.iloc[top] if not one_sided else stats_obs.iloc[top]
        if one_sided:
            p_top = (bs_max >= obs_top).mean()
        else:
            p_top = (bs_max >= abs(obs_top)).mean()

        # Enforce monotonicity: adjusted p never decreases as we step down.
        if not np.isnan(adj_p).all():
            previous_max = np.nanmax(adj_p)
            p_top = max(p_top, previous_max)

        adj_p[top] = p_top
        if p_top <= alpha:
            rejected[top] = True
            active.remove(top)
        else:
            # All remaining hypotheses inherit at least this p; stop.
            for r in active:
                adj_p[r] = max(p_top, adj_p[r] if not np.isnan(adj_p[r]) else 0.0)
            break

    return (pd.Series(adj_p, index=stats_obs.index, name="p_rw"),
            pd.Series(rejected, index=stats_obs.index, name="rejected_rw"))


# ---------------------------------------------------------------------------
# Convenience: construct centred bootstrap stats from a BootResult
# ---------------------------------------------------------------------------
def boot_centred_t_stats(boot_samples: np.ndarray,
                         point: pd.Series,
                         se: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """
    From a (B, K) matrix of bootstrap coefficient draws, produce:
        stats_obs   = point / se      (observed t-stat)
        stats_boot  = (samples - point) / se     (recentred bootstrap)
    These feed romano_wolf_step_down directly.
    """
    obs_t = (point / se).rename("t_obs")
    centred = (boot_samples - point.values[None, :]) / se.values[None, :]
    return obs_t, centred
