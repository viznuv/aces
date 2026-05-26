"""
src/models/bayesian.py
----------------------
Bayesian conditional logit using PyMC + NUTS.

Specification
=============
For session i and alternative j:

    eta_{ij} = x_{ij}' beta + alpha_i
    P(y_i = j) = exp(eta_{ij}) / sum_k exp(eta_{ik})

We absorb the session FE alpha_i by working with within-session differenced
linear utility (subtracting the chosen alternative's xv beta does the same
job). For simplicity and numerical safety we instead model the choice
likelihood directly via `pm.Categorical(p=softmax(eta))` and place
weakly informative priors on beta:

    beta_k ~ Normal(0, 1.5)            (k = 1..p)

The Normal(0, 1.5) prior is weakly informative: it dampens absurd
coefficient magnitudes (|beta| > 5 implies an extreme effect on the
log-odds within session) without driving inference.

NUTS settings
=============
  chains          = 4 (config)
  iter            = 2000 (1000 warmup + 1000 sampling)
  target_accept   = 0.95
  random_seed     = 2026 (config)

This is the Bayesian "replication" specification reported in every
hypothesis's robustness battery. It also serves as the primary estimator
for the rating-count benchmark (H4) where the posterior provides direct
shrinkage and is a more honest counterpart to the conjugate benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az


@dataclass
class BayesianFit:
    posterior: az.InferenceData
    rhs_vars: list[str]
    n_obs: int
    n_groups: int
    backend: str = "pymc.NUTS"

    def summary(self) -> pd.DataFrame:
        s = az.summary(self.posterior, var_names=["beta"], hdi_prob=0.95)
        s.index = self.rhs_vars
        return s


def fit_bayesian_clogit(
    df: pd.DataFrame,
    *,
    outcome: str = "chosen",
    group: str = "session_id",
    alt_index: str = "alt_index",
    rhs_vars: Sequence[str],
    prior_sigma: float = 1.5,
    chains: int = 4,
    draws: int = 1000,
    tune: int = 1000,
    target_accept: float = 0.95,
    seed: int = 2026,
) -> BayesianFit:
    """
    Fit a Bayesian conditional logit. Returns full posterior in
    arviz.InferenceData.
    """
    rhs_vars = list(rhs_vars)
    work = df[[outcome, group, alt_index] + rhs_vars].dropna().copy()
    work = work.sort_values([group, alt_index]).reset_index(drop=True)

    # Index groups to 0..G-1 for PyMC.
    g_codes, g_uniques = pd.factorize(work[group], sort=False)
    work["_g"] = g_codes

    # For each session, the chosen alt_index (single integer y_g per group).
    # We build the per-session design matrix into a 3-d array
    # (n_groups, max_alts, p), padding with 0 where alts < max_alts.
    max_alts = int(work.groupby("_g").size().max())
    G = int(work["_g"].nunique())
    p = len(rhs_vars)

    X = np.zeros((G, max_alts, p), dtype=float)
    mask = np.zeros((G, max_alts),   dtype=bool)   # True = real alternative
    y = np.full(G, -1, dtype=int)

    for g, sub in work.groupby("_g", sort=True):
        a = sub["alt_index"].astype(int).to_numpy()
        X[g, a, :] = sub[rhs_vars].to_numpy(dtype=float)
        mask[g, a] = True
        chosen_rows = sub.loc[sub[outcome] == 1, "alt_index"].to_numpy()
        assert chosen_rows.size == 1, f"group {g} has != 1 chosen"
        y[g] = int(chosen_rows[0])

    with pm.Model() as model:
        beta = pm.Normal("beta", mu=0.0, sigma=prior_sigma, shape=p)

        # Utilities; mask out padded alternatives by very negative utility so
        # that softmax assigns ~0 probability.
        eta = pm.math.dot(X, beta)                          # (G, max_alts)
        eta_masked = pm.math.where(mask, eta, -1.0e6)
        p_choice = pm.math.softmax(eta_masked, axis=1)

        pm.Categorical("y", p=p_choice, observed=y)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
            return_inferencedata=True,
        )

    return BayesianFit(
        posterior=idata,
        rhs_vars=rhs_vars,
        n_obs=int(work.shape[0]),
        n_groups=G,
    )
