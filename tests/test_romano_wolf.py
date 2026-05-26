"""
tests/test_romano_wolf.py
-------------------------
FWER-control test for src/inference/romano_wolf.romano_wolf_step_down.

Setup
=====
We generate a family of K hypotheses, all of which are true nulls (all
betas = 0). We resample bootstrap test statistics from a multivariate
Normal (so the bootstrap mimics the null distribution) and check that
the empirical family-wise rejection rate at alpha = 0.05 is close to
0.05 (and never far above it, since RW is conservative under arbitrary
dependence).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference.romano_wolf import romano_wolf_step_down


def test_romano_wolf_controls_fwer_under_null():
    rng = np.random.default_rng(2026)
    K = 5
    n_rep = 200            # Monte Carlo reps
    B = 500                # Bootstrap reps per MC
    alpha = 0.05

    n_fwer_reject = 0
    for _ in range(n_rep):
        # Observed t-stats under the null
        obs = rng.standard_normal(K)
        # Bootstrap recentred (already centred at zero -> simulates the null)
        boot = rng.standard_normal((B, K))
        p_rw, rej = romano_wolf_step_down(pd.Series(obs), boot, alpha=alpha,
                                          one_sided=False)
        if rej.any():
            n_fwer_reject += 1

    fwer = n_fwer_reject / n_rep
    # RW is calibrated to alpha asymptotically; with K=5 and B=500 we accept
    # 0 <= fwer <= 0.15 as evidence that the procedure is not anti-conservative.
    assert fwer <= 0.15, f"FWER = {fwer} too high"


def test_romano_wolf_rejects_one_strong_effect():
    """One large observed t-stat should be rejected at alpha=0.05 with high
    probability even with conservative RW."""
    rng = np.random.default_rng(11)
    K = 5
    n_rep = 100
    B = 500
    n_reject_strong = 0
    for _ in range(n_rep):
        obs = rng.standard_normal(K)
        obs[0] = 4.5                    # strong effect in first slot
        boot = rng.standard_normal((B, K))
        p_rw, rej = romano_wolf_step_down(pd.Series(obs), boot, alpha=0.05,
                                          one_sided=False)
        if rej.iloc[0]:
            n_reject_strong += 1
    power = n_reject_strong / n_rep
    assert power > 0.80, f"power = {power}"


def test_one_sided_test_does_not_reject_negative_obs():
    """Under a one-sided RW (reject for large positive), a strongly
    *negative* observed stat should not lead to rejection."""
    rng = np.random.default_rng(99)
    K = 4
    obs = rng.standard_normal(K)
    obs[0] = -4.5
    boot = rng.standard_normal((500, K))
    p_rw, rej = romano_wolf_step_down(pd.Series(obs), boot,
                                      alpha=0.05, one_sided=True)
    # Strongly negative observed stat should not be rejected in the one-sided
    # (test for positive deviations) procedure.
    assert not rej.iloc[0]


def test_p_values_are_monotone_in_observed():
    """Adjusted p-values should respect the step-down monotonicity:
    smaller adjusted p-values correspond to larger absolute observed stats."""
    rng = np.random.default_rng(33)
    obs = pd.Series([3.5, 2.5, 0.5, -1.5])    # decreasing in |.|
    boot = rng.standard_normal((500, 4))
    p_rw, _ = romano_wolf_step_down(obs, boot, alpha=0.05, one_sided=False)
    # The hypothesis with the largest |t| should have the smallest adjusted p.
    order = np.argsort(-obs.abs().to_numpy())
    sorted_p = p_rw.iloc[order].to_numpy()
    assert all(sorted_p[i] <= sorted_p[i+1] + 1e-9 for i in range(len(sorted_p)-1))
