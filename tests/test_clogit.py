"""
tests/test_clogit.py
--------------------
Coefficient-recovery test for src/models/clogit.fit_clogit.

We simulate a conditional-logit data-generating process with known
parameters, fit the model, and assert that the estimated coefficients
are within sample-error tolerance of the truth. This guards against
silent regressions in the statsmodels backend or in the design-matrix
construction code.

DGP
===
    U_ij = beta1 * x1_ij + beta2 * x2_ij + alpha_i + epsilon_ij,
    epsilon_ij ~ iid Type-I Extreme Value.

We sample sessions x alternatives, draw x_1 ~ N(0,1), x_2 ~ N(0,1),
compute deterministic utilities, draw Gumbel noise, and pick the max.

Tolerance
=========
With B = 5,000 sessions and 5 alternatives per session, the MLE should
recover beta within +-0.10 of truth at p=0.99. We set a tolerance of 0.15.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.clogit import fit_clogit


def _simulate_clogit_data(beta: tuple[float, float],
                          n_sessions: int = 5_000,
                          n_alts: int = 5,
                          seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        x1 = rng.standard_normal(n_alts)
        x2 = rng.standard_normal(n_alts)
        eta = beta[0] * x1 + beta[1] * x2
        # Add iid Gumbel noise and take argmax (equivalent to softmax sampling
        # under the clogit DGP).
        eps = rng.gumbel(size=n_alts)
        choice = int(np.argmax(eta + eps))
        for k in range(n_alts):
            rows.append({"session_id": f"s_{s}",
                         "x1": float(x1[k]),
                         "x2": float(x2[k]),
                         "chosen": int(k == choice)})
    return pd.DataFrame(rows)


def test_clogit_recovers_true_betas():
    true_beta = (0.7, -0.5)
    df = _simulate_clogit_data(true_beta, n_sessions=3000, n_alts=5, seed=42)
    fit = fit_clogit(df, rhs_vars=["x1", "x2"])
    est_b1 = float(fit.params["x1"])
    est_b2 = float(fit.params["x2"])
    # 3000 sessions x 5 alternatives is plenty for ~0.15 tolerance.
    assert abs(est_b1 - true_beta[0]) < 0.15, (est_b1, true_beta[0])
    assert abs(est_b2 - true_beta[1]) < 0.15, (est_b2, true_beta[1])


def test_clogit_se_positive_and_finite():
    df = _simulate_clogit_data((0.5, 0.3), n_sessions=1000, n_alts=4, seed=7)
    fit = fit_clogit(df, rhs_vars=["x1", "x2"])
    for v in ("x1", "x2"):
        assert fit.se[v] > 0
        assert np.isfinite(fit.se[v])


def test_clogit_handles_missing_rows():
    df = _simulate_clogit_data((0.4, -0.2), n_sessions=500, n_alts=3, seed=11)
    # Inject NaNs into a few rows; fit_clogit should drop them and still fit.
    nan_idx = df.sample(20, random_state=0).index
    df.loc[nan_idx, "x1"] = np.nan
    fit = fit_clogit(df, rhs_vars=["x1", "x2"])
    assert fit.n_obs < df.shape[0]
    assert np.isfinite(float(fit.llf))


def test_clogit_with_single_covariate():
    df = _simulate_clogit_data((1.2, 0.0), n_sessions=2000, n_alts=4, seed=123)
    fit = fit_clogit(df, rhs_vars=["x1"])
    assert abs(float(fit.params["x1"]) - 1.2) < 0.2
