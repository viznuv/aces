"""
src/models/mixed_logit.py
-------------------------
Mixed (random-parameter) logit estimator using xlogit.

Why a mixed logit
=================
The conditional logit imposes Independence of Irrelevant Alternatives (IIA).
For agentic-choice data this is suspect because cross-model heterogeneity
(H6) and within-session correlation across alternatives can violate it.
A random-coefficients specification on the *price* coefficient relaxes IIA
in the simplest way that is still robustly identified.

We use xlogit because:
  * It supports Halton draws (default 1,024) with a fixed seed for
    reproducibility, which scrambled-Halton MLE convergence diagnostics
    depend on.
  * It handles the long-format directly.

Reference
---------
Train (2009), "Discrete Choice Methods with Simulation", Chapters 6 and 12.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from xlogit import MixedLogit


@dataclass
class MixedFit:
    params: pd.Series
    se: pd.Series
    llf: float
    n_obs: int
    n_groups: int
    rhs_vars: list[str]
    random_vars: list[str]
    n_draws: int
    backend: str = "xlogit.MixedLogit"


def fit_mixed_logit(
    df: pd.DataFrame,
    *,
    outcome: str = "chosen",
    group: str = "session_id",
    alt_index: str = "alt_index",
    rhs_vars: Sequence[str],
    random_vars: Sequence[str],
    n_draws: int = 1024,
    seed: int = 2026,
) -> MixedFit:
    """
    Fit a mixed logit with random coefficients on `random_vars`.

    Parameters
    ----------
    df            long-format pandas DataFrame.
    outcome       binary column.
    group         session identifier.
    alt_index     alternative index within session.
    rhs_vars      all covariates.
    random_vars   subset of rhs_vars receiving a random (Normal) coefficient.
    n_draws       Halton draws per individual.
    seed          PRNG seed (must match config/default.yaml::seed).
    """
    rhs_vars = list(rhs_vars)
    random_vars = list(random_vars)
    assert set(random_vars).issubset(set(rhs_vars))

    work = df[[outcome, group, alt_index] + rhs_vars].dropna().copy()
    work = work.sort_values([group, alt_index]).reset_index(drop=True)

    model = MixedLogit()
    model.fit(
        X=work[rhs_vars].to_numpy(),
        y=work[outcome].to_numpy().astype(int),
        varnames=rhs_vars,
        ids=work[group].to_numpy(),
        alts=work[alt_index].to_numpy(),
        randvars={v: "n" for v in random_vars},   # Normal random coefficients
        n_draws=n_draws,
        halton=True,
        random_state=seed,
        verbose=0,
        maxiter=200,
    )

    # xlogit exposes coeff_ and stderr_ as ndarrays; varnames_ is the order.
    names = list(model.varnames)
    coefs = pd.Series(model.coeff_, index=names, name="coef")
    se = pd.Series(model.stderr_, index=names, name="se")

    return MixedFit(
        params=coefs,
        se=se,
        llf=float(model.loglikelihood),
        n_obs=int(work.shape[0]),
        n_groups=int(work[group].nunique()),
        rhs_vars=rhs_vars,
        random_vars=random_vars,
        n_draws=n_draws,
    )
