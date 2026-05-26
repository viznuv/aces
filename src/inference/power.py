"""
src/inference/power.py
----------------------
Ex-post statistical power analysis via Monte Carlo simulation.

Purpose
=======
Reviewers in IS / quantitative-marketing journals routinely ask for power
calculations alongside null findings. For conditional logit with cluster
bootstrap inference there is no closed-form power formula, so we simulate.

Approach
========
Given:
    - a fitted model fhat (point estimates plus design matrix),
    - an alternative effect size delta_k for parameter k,
    - the observed cluster structure,

we simulate replications under the alternative:

    1. Construct shifted parameters beta' = beta_hat with beta'_k = delta_k.
    2. Draw new outcomes y_i from the implied choice probabilities.
    3. Re-estimate the model on the simulated data.
    4. Apply the inferential procedure (cluster bootstrap + Romano-Wolf if
       part of a family).
    5. Record whether the test rejects.

Power is the fraction of replications that reject.

Implementation note
===================
For typical reviewer questions ("would this study have detected a 5%
relative effect?") we run a 200-200-200 grid: 200 alternative effect
sizes from 0.05 to 1.0 (relative to the point estimate), 200 simulated
datasets per size. With ACES sample sizes the answer is usually "yes,
amply" for the position and rating coefficients; the marginal cases tend
to be the ambiguity-by-signal interaction (H5).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from tqdm import tqdm


def simulate_choice(df: pd.DataFrame,
                    rhs_vars: list[str],
                    beta: pd.Series,
                    *,
                    group: str = "session_id",
                    seed: int = 2026) -> pd.DataFrame:
    """
    Simulate `chosen` outcomes for a long-format dataframe under conditional
    logit choice probabilities implied by `beta`.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    X = df[rhs_vars].to_numpy(dtype=float)
    eta = X @ beta.to_numpy()
    df["_eta"] = eta
    df["chosen"] = 0
    for sid, sub in df.groupby(group, sort=False):
        z = sub["_eta"].to_numpy()
        z = z - z.max()
        p = np.exp(z); p /= p.sum()
        choice = rng.choice(len(p), p=p)
        df.loc[sub.index, "chosen"] = (np.arange(len(p)) == choice).astype(int)
    return df.drop(columns=["_eta"])


def monte_carlo_power(
    df: pd.DataFrame,
    rhs_vars: list[str],
    *,
    target_var: str,
    null_beta: pd.Series,
    alt_value: float,
    fit_fn: Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]],
    n_sim: int = 200,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict:
    """
    Simulate `n_sim` datasets under beta'_k = alt_value, refit, and compute
    the rejection rate.

    Returns a dict with keys: power, rejections, alt_value, n_sim.
    """
    beta_alt = null_beta.copy()
    beta_alt[target_var] = alt_value

    n_reject = 0
    for s in tqdm(range(n_sim), desc=f"power(alt={alt_value:.2f})"):
        sim_df = simulate_choice(df, rhs_vars, beta_alt, seed=seed + s)
        est, se = fit_fn(sim_df)
        z = est[target_var] / se[target_var]
        # Two-sided test
        if abs(z) > 1.959964:                # ~ z_(1-alpha/2) for alpha=0.05
            n_reject += 1

    return {"power": n_reject / n_sim,
            "rejections": n_reject,
            "alt_value": alt_value,
            "n_sim": n_sim}
