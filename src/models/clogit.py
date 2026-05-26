"""
src/models/clogit.py
--------------------
Conditional (multinomial) logit estimator with within-session contrast.

Theoretical background
======================
McFadden's (1974) conditional logit is the workhorse of discrete-choice
analysis. For session i and alternative j:

    P(y_i = j | x_{ij}) = exp(x_{ij}' beta) / sum_k exp(x_{ik}' beta).

With session fixed effects alpha_i, the log-likelihood is identified by
within-session attribute variation only. The session FEs drop out of the
likelihood (they are nuisance), which is the same property that makes
panel-conditional-logit attractive: it absorbs all session-level confounds
(query, instruction wording, model identity if also held constant within
session, layout) without explicit dummies.

Implementation backend
======================
We use `statsmodels.discrete.conditional_models.ConditionalMNLogit` as the
primary backend. Justification:

  * It is a well-tested implementation of the within-cluster MLE that yields
    the conditional log-likelihood, which is what we want.
  * Standard errors are model-based but can be replaced by cluster-bootstrap
    via src.inference.bootstrap.

For larger panels or when xlogit's mixed-logit is required we route through
src.models.mixed_logit instead.

Cluster-robust SE handling
==========================
statsmodels' ConditionalMNLogit does not natively support cluster-robust SE.
Our convention:

  * Report the model-based SE in the summary table (for transparency).
  * The "primary" SE used for inference in the paper is the cluster
    bootstrap SE returned by `cluster_bootstrap_se()` (see bootstrap.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalMNLogit


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------
@dataclass
class CLogitFit:
    params: pd.Series         # estimated coefficients
    se: pd.Series             # model-based SE (NOT primary inference SE)
    llf: float
    n_obs: int
    n_groups: int
    rhs_vars: list[str]
    backend: str = "statsmodels.ConditionalMNLogit"

    def summary_df(self) -> pd.DataFrame:
        z = self.params / self.se
        return pd.DataFrame({
            "coef": self.params,
            "se_modelbased": self.se,
            "z_modelbased": z,
            "p_modelbased": 2.0 * (1.0 - sm.distributions.norm.cdf(np.abs(z))),
        })


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------
def fit_clogit(
    df: pd.DataFrame,
    *,
    outcome: str = "chosen",
    group: str = "session_id",
    rhs_vars: Sequence[str],
) -> CLogitFit:
    """
    Fit a conditional MNLogit with within-`group` contrast.

    Parameters
    ----------
    df          long-format (session, alternative) pandas DataFrame.
    outcome     binary column (1 = chosen).
    group       cluster/session identifier (used as choice-set indicator).
    rhs_vars    list of column names to use as covariates.

    Returns
    -------
    CLogitFit with model-based parameters and SEs.

    Notes
    -----
    * We do NOT pass the session FE explicitly; ConditionalMNLogit derives
      its likelihood conditional on the group, so session FEs are absorbed.
    * Rows with any missing rhs value are dropped (`dropna`); the dropped
      count is logged via the caller's logger.
    """
    rhs_vars = list(rhs_vars)
    work = df[[outcome, group] + rhs_vars].dropna().copy()

    # statsmodels expects: endog = outcome, groups = session, exog = X.
    y = work[outcome].astype(int).to_numpy()
    X = work[rhs_vars].to_numpy(dtype=float)
    groups = work[group].to_numpy()

    model = ConditionalMNLogit(endog=y, exog=X, groups=groups)
    # BFGS is more numerically stable than Newton for ConditionalMNLogit's
    # log-likelihood, which can overflow on dense panels with high-variance
    # covariates. We fall back to Newton if BFGS diverges.
    try:
        result = model.fit(disp=False, method="bfgs", maxiter=300, gtol=1e-6)
    except Exception:                                       # pragma: no cover
        result = model.fit(disp=False, method="newton", maxiter=300)

    # statsmodels ConditionalMNLogit returns params with a trailing singleton
    # dimension because internally it treats the choice as (J-1) coefficients
    # against a reference. For our binary `chosen` outcome the inner dimension
    # is 1 and we squeeze. Same applies to cov_params (a (p, p, 1, 1) or
    # block-diagonal form depending on statsmodels version).
    raw_params = np.asarray(result.params).reshape(-1)
    cov = np.asarray(result.cov_params())
    if cov.ndim > 2:
        cov = cov.reshape(len(raw_params), len(raw_params))

    params = pd.Series(raw_params, index=rhs_vars, name="coef")
    se = pd.Series(np.sqrt(np.diag(cov)), index=rhs_vars, name="se")

    return CLogitFit(
        params=params,
        se=se,
        llf=float(result.llf),
        n_obs=int(len(y)),
        n_groups=int(np.unique(groups).size),
        rhs_vars=rhs_vars,
    )


# ---------------------------------------------------------------------------
# Convenience: emit choice probabilities at a fitted model
# ---------------------------------------------------------------------------
def predict_choice_probs(fit: CLogitFit, X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """
    Compute per-row predicted choice probabilities for a long-format design
    matrix X (n_obs x p) and group identifiers.
    """
    eta = X @ fit.params.values
    out = np.empty_like(eta)
    for g in np.unique(groups):
        mask = groups == g
        z = eta[mask]
        z = z - z.max()                       # softmax stability
        e = np.exp(z)
        out[mask] = e / e.sum()
    return out
