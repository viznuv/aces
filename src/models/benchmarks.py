"""
src/models/benchmarks.py
------------------------
Normative benchmarks used by individual hypotheses.

Currently included
==================

bayes_rating_weight(...)
    Conjugate posterior weight on a product's observed mean rating given
    its number of reviews. Used by H4 to construct the rational benchmark
    against which the agent's `beta_R / beta_C` ratio is compared.

attribute_rational_benchmark(...)
    Predicts choice probabilities under the textbook conditional logit with
    coefficients estimated on a "high-variance" sample (clean signal),
    against which H1's low-variance estimates are compared.

calibrated_human_choice(...)
    Used by H7. Constructs a counterfactual human choice distribution for
    the same choice set, calibrated from external coefficients (Chevalier
    & Mayzlin 2006; Ursu 2018). These are NOT estimated from ACES data,
    so they cannot be contaminated by the agent behaviour we are auditing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# H4 benchmark: posterior rating weight
# ---------------------------------------------------------------------------
@dataclass
class RatingBenchmark:
    """Conjugate-Normal posterior mean weight under:
        prior     mu_R ~ N(mu_0,   1/tau_0)
        likelihood  y_i | mu_R ~ N(mu_R, 1/tau_y) for i = 1..n
    Posterior mean = (tau_0 * mu_0 + n*tau_y * y_bar) / (tau_0 + n*tau_y)
    Effective weight on y_bar (the empirical mean rating):
        w_R(n) = n * tau_y / (tau_0 + n * tau_y).
    """
    tau_0: float
    tau_y: float
    mu_0: float = 4.0           # neutral prior centred at "average product"

    def weight(self, n: float | np.ndarray) -> float | np.ndarray:
        n = np.asarray(n, dtype=float)
        return n * self.tau_y / (self.tau_0 + n * self.tau_y)

    def posterior_mean(self, y_bar: float | np.ndarray, n: float | np.ndarray) -> float | np.ndarray:
        w = self.weight(n)
        return (1.0 - w) * self.mu_0 + w * np.asarray(y_bar, dtype=float)

    @classmethod
    def from_category(cls, df: pd.DataFrame, *, rating: str = "rating",
                      rating_count: str = "rating_count") -> "RatingBenchmark":
        """Estimate tau_y from category-level rating variance.

        Approach
        --------
        Within a query category, products are exchangeable a priori (same
        latent quality distribution). The within-category variance of mean
        rating values is a proxy for 1/tau_y (likelihood precision per
        review). We adjust for review count by:

            Var(y_bar_i) ~ 1 / (n_i * tau_y)        -->     tau_y ~ 1 / (n_i * Var(y_bar))

        We use the median across products in the category for robustness.
        """
        ys = df[rating].astype(float).to_numpy()
        ns = df[rating_count].astype(float).to_numpy()
        ns = np.maximum(ns, 1.0)            # guard against divide-by-zero
        v  = np.var(ys, ddof=1)
        if v <= 0:                          # degenerate
            tau_y = 1.0
        else:
            tau_y = float(np.median(1.0 / (ns * v)))
        return cls(tau_0=1.0, tau_y=tau_y, mu_0=float(np.nanmean(ys)) if len(ys) else 4.0)


# ---------------------------------------------------------------------------
# H1 benchmark: attribute-rational coefficients (estimated on high-variance arm)
# ---------------------------------------------------------------------------
def attribute_rational_coefficients(high_var_df: pd.DataFrame,
                                    rhs_vars: list[str]) -> pd.Series:
    """
    Estimate the "high-variance" benchmark coefficient vector by running
    a vanilla conditional logit on the high-variance subset. Used by
    H1 only (low_variance coefficient ratio).
    """
    from src.models.clogit import fit_clogit
    fit = fit_clogit(high_var_df, rhs_vars=rhs_vars)
    return fit.params


# ---------------------------------------------------------------------------
# H7 benchmark: calibrated human counterfactual
# ---------------------------------------------------------------------------
# Calibrated coefficients from the published literature. These are NOT
# estimated from ACES; they are an external comparator only. We document
# their provenance in the paper and in this module.
#
#   beta_price_human   ≈ -1.8  (Ursu 2018, Marketing Science, Table 4 column 3)
#   beta_rating_human  ≈  0.9  (Chevalier & Mayzlin 2006, JMR, on log-rating elasticity)
#   beta_count_human   ≈  0.3  (Chevalier & Mayzlin 2006; reweighted for clogit form)
#   beta_position_1    ≈  0.6  (Ursu 2018, position effects, top-of-list)
#   ...
#
# These are intended as illustrative anchors; the H7 robustness battery
# perturbs them by +- 50% to show that the headline concentration gap is
# not sensitive to the exact calibration.
HUMAN_CALIBRATION = {
    "price_log_relative":  -1.80,
    "rating_z":             0.90,
    "log1p_rating_count":   0.30,
    "endorsement_dummy":    0.40,
    "sponsored_dummy":      0.10,
    "urgency_dummy":        0.20,
    # Position premium decaying: pos1 highest, pos7 lowest (reference = pos0).
    "pos_1":               -0.10,
    "pos_2":               -0.20,
    "pos_3":               -0.30,
    "pos_4":               -0.40,
    "pos_5":               -0.50,
    "pos_6":               -0.60,
    "pos_7":               -0.70,
}


def calibrated_human_choice(long_df: pd.DataFrame,
                            rhs_vars: list[str],
                            calibration: dict[str, float] | None = None) -> pd.DataFrame:
    """
    Given a long-format dataset and a set of human-calibrated coefficients,
    return a copy with an extra column `prob_human` containing the
    counterfactual choice probability under the human model.
    """
    cal = dict(HUMAN_CALIBRATION if calibration is None else calibration)
    df = long_df.copy()
    eta = np.zeros(df.shape[0], dtype=float)
    for v in rhs_vars:
        if v in cal and v in df.columns:
            eta += df[v].astype(float).to_numpy() * cal[v]
    df["_eta_human"] = eta

    # Softmax within session
    out = []
    for sid, sub in df.groupby("session_id", sort=False):
        z = sub["_eta_human"].to_numpy()
        z = z - z.max()
        e = np.exp(z)
        p = e / e.sum()
        out.append(pd.Series(p, index=sub.index))
    df["prob_human"] = pd.concat(out).sort_index()
    return df.drop(columns=["_eta_human"])
