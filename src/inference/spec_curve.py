"""
src/inference/spec_curve.py
---------------------------
Specification curve analysis.

What it is
==========
A specification curve (Simonsohn, Simmons, & Nelson, 2020, Nature HB) is
the distribution of point estimates across the set of all reasonable
specifications. It is a robustness device that addresses "researcher
degrees of freedom" by reporting *all* plausible choices, not just one.

Our spec-curve dimensions per hypothesis are taken from the YAML
robustness blocks (see config/hypotheses/*.yaml::robustness). For H1 these
are e.g.:
    * leave-one-storefront-out
    * exclude_instruction_following_subset
    * alt_outcome_topK with K in {2, 3}
    * winsorize_price_at_1pct
    * (cross-cut with) model-by-model

The full Cartesian product is enumerated, each spec is estimated, and the
result is a (n_specs x p) matrix of coefficients.

Inference under the curve
=========================
For each spec we plot the point estimate sorted by magnitude and overlay
a 95% bootstrap CI. The joint test of "no specification rejects" is the
Simonsohn-Simmons-Nelson permutation test under the sharp null of zero
effect: we permute the outcome within each cluster, recompute the curve,
and compare the observed median |t| to the permutation distribution.

This module provides the data plumbing; the figure rendering is in
src.utils.viz (not shown here for brevity).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass
class SpecResult:
    spec_id: str
    spec: dict
    estimate: pd.Series          # coefficient point estimates
    se: pd.Series                # SE of estimates


def enumerate_specs(grid: dict[str, Sequence]) -> list[dict]:
    """Cartesian product over the spec grid."""
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    out = []
    for combo in product(*vals):
        out.append(dict(zip(keys, combo)))
    return out


def run_spec_curve(
    df: pd.DataFrame,
    grid: dict[str, Sequence],
    apply_spec: Callable[[pd.DataFrame, dict], pd.DataFrame],
    fit_fn: Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]],
) -> list[SpecResult]:
    """
    For each spec in the grid:
       1. apply_spec(df, spec) -> modified df
       2. fit_fn(modified_df)  -> (point estimates, SE)
    """
    specs = enumerate_specs(grid)
    out: list[SpecResult] = []
    for spec in tqdm(specs, desc="spec_curve"):
        try:
            mod = apply_spec(df, spec)
            est, se = fit_fn(mod)
            out.append(SpecResult(
                spec_id="|".join(f"{k}={v}" for k, v in spec.items()),
                spec=spec, estimate=est, se=se,
            ))
        except Exception as e:
            # Failed spec is recorded as NaN; never silently dropped.
            out.append(SpecResult(
                spec_id="|".join(f"{k}={v}" for k, v in spec.items()),
                spec=spec, estimate=pd.Series(dtype=float),
                se=pd.Series(dtype=float),
            ))
    return out


def summarise_curve(results: list[SpecResult], target_var: str) -> pd.DataFrame:
    """
    Build a tidy DataFrame for plotting the spec curve: one row per spec,
    columns = (spec_id, point, lo, hi).
    """
    rows = []
    for r in results:
        if target_var in r.estimate.index:
            p = float(r.estimate[target_var])
            s = float(r.se[target_var]) if target_var in r.se.index else np.nan
            rows.append({"spec_id": r.spec_id, "point": p,
                         "lo": p - 1.96 * s, "hi": p + 1.96 * s})
        else:
            rows.append({"spec_id": r.spec_id, "point": np.nan,
                         "lo": np.nan, "hi": np.nan})
    return pd.DataFrame(rows).sort_values("point").reset_index(drop=True)
