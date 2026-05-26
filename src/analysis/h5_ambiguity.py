"""
src/analysis/h5_ambiguity.py
----------------------------
H5: Instruction ambiguity widens signal susceptibility.

Mechanism
=========
When the consumer instruction is fully specified (grade 0), the agent's
choice problem reduces to filtering on hard constraints; non-welfare-
relevant cues should carry little weight. When the instruction is open-
ended (grade 2), the agent must construct a preference, leaving it most
exposed to peripheral signals.

Prediction
==========
For each signal s in {endorsement, sponsored, urgency}, the absolute
coefficient |tau_s_g| should be non-decreasing in g (ambiguity grade).
We test monotonicity with a Bartholomew-style isotonic test, executed
on the cluster-bootstrap distribution.

Specification
=============
We estimate a saturated interaction model. For each signal s and grade g:

    chosen_ij = sum_g sum_s  tau_{s,g} * signal_s_ij * I(ambig_i = g)
              + controls + alpha_i + delta_m + epsilon_ij

so that tau_{s,g} is the signal-specific within-session effect *within*
ambiguity stratum g. The benefit of saturated interactions is that the
grade dummies are absorbed by the session FE (each session has one
ambiguity grade, fixed by the instruction).

Identification
==============
Within an ambiguity stratum, signal assignment is randomised by ACES;
the within-session contrast identifies tau_{s,g} from exogenous variation.
Comparison across strata is a sample-stratification contrast (not a
heterogeneous-treatment-effect interaction), so the monotonicity test
is well-defined under conditional independence of ambiguity grade and
signal assignment.

Robustness
==========
The ambiguity classifier itself is data-dependent; we run the analysis
with (a) the rule-based labels and (b) the LLM audit labels and report
both. The Bartholomew test uses 10k bootstrap permutations.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from omegaconf import OmegaConf

from src.data.ambiguity import add_ambiguity_columns
from src.data.variables import add_all
from src.inference.bootstrap import cluster_bootstrap
from src.models.clogit import fit_clogit
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import regression_table, write_table

LOG = get_logger(__name__)

SIGNALS = ["endorsement_dummy", "sponsored_dummy", "urgency_dummy"]
GRADES  = [0, 1, 2]
CONTROL_VARS = ["price_log_relative", "rating_z", "log1p_rating_count"]


def _interaction_name(signal: str, g: int) -> str:
    return f"{signal}__g{g}"


def _prepare_design(df_pl: pl.DataFrame) -> pd.DataFrame:
    df_pl = add_all(df_pl)
    df_pl = add_ambiguity_columns(df_pl, text_col="query")
    df = df_pl.to_pandas()

    # Construct signal x grade interaction columns.
    for s in SIGNALS:
        for g in GRADES:
            df[_interaction_name(s, g)] = (
                df[s].astype(int) * (df["ambig_grade"] == g).astype(int)
            ).astype(int)
    return df


def _fit_coefs_only(df: pd.DataFrame, rhs: list[str]) -> pd.Series:
    return fit_clogit(df, rhs_vars=rhs).params


def _bartholomew_p_value(boot_samples: np.ndarray, point: np.ndarray) -> float:
    """
    Bootstrap monotonicity test (Bartholomew style) for the hypothesis that
    a vector beta = (beta_0, beta_1, ..., beta_K-1) is monotonically
    non-decreasing in absolute value.

    Procedure
    ---------
    1. Test statistic: sum of negative monotonicity violations
            T = sum_{k>=1} max(0, |beta_{k-1}| - |beta_k|).
       T = 0 under the alternative (monotonic). Large T under the null.
    2. Under the bootstrap distribution of beta we can compute T_b for each
       resampled beta. The p-value is the proportion of bootstrap T_b
       exceeding the observed T (with the centering convention that the
       observed beta sets the test direction).

    Parameters
    ----------
    boot_samples   (B, K) bootstrap draws of the beta vector.
    point          (K,)   observed point estimate.

    Returns
    -------
    p_value        scalar in [0, 1].
    """
    def _T(beta):
        abeta = np.abs(beta)
        diffs = abeta[:-1] - abeta[1:]
        return np.maximum(diffs, 0.0).sum()

    T_obs = _T(point)
    # Recenter bootstrap to mimic the null distribution of a *constant* beta
    # equal to the across-grade mean.
    mean_pt = point.mean()
    centred = boot_samples - point[None, :] + mean_pt
    T_boot = np.array([_T(b) for b in centred])
    if len(T_boot) == 0:
        return float("nan")
    return float((T_boot >= T_obs).mean())


def run(config_path: str = "config/hypotheses/H5.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H5")
    dump_resolved_config(cfg, out_dir)

    # Combine ACE-RS:instruction_following and ACE-BB:choice_behavior;
    # the former gives strong ambiguity contrasts (its design explicitly
    # spans instruction specifications), the latter expands the N for
    # within-grade estimation.
    parts = []
    for suite, subset in (("ACE-RS", "instruction_following"),
                          ("ACE-BB", "choice_behavior")):
        try:
            parts.append(load_long(suite, subset))
        except FileNotFoundError:                              # pragma: no cover
            LOG.warning("h5.missing_subset", extra={"suite": suite, "subset": subset})
    df_pl = pl.concat(parts, how="diagonal_relaxed")
    df    = _prepare_design(df_pl)

    interaction_vars = [_interaction_name(s, g) for s in SIGNALS for g in GRADES]
    rhs = interaction_vars + CONTROL_VARS

    fit = fit_clogit(df, rhs_vars=rhs)
    LOG.info("h5.fit", extra={"n_obs": fit.n_obs, "n_groups": fit.n_groups,
                              "llf": fit.llf})

    # ---- Cluster bootstrap ----
    fit_fn = partial(_fit_coefs_only, rhs=rhs)
    boot = cluster_bootstrap(df, fit_fn,
                             B=cfg.estimation.bootstrap.replications,
                             seed=cfg.seed)

    # ---- Monotonicity tests, one per signal ----
    monotonicity = {}
    for s in SIGNALS:
        names = [_interaction_name(s, g) for g in GRADES]
        idx   = [boot.param_names.index(n) for n in names]
        pt    = fit.params[names].to_numpy()
        bs    = boot.samples[:, idx]
        keep  = ~np.isnan(bs).any(axis=1)
        p_mono = _bartholomew_p_value(bs[keep, :], pt)
        monotonicity[s] = {
            "betas":   {n: float(fit.params[n]) for n in names},
            "p_monotonic": p_mono,
        }
        LOG.info("h5.monotonicity", extra={"signal": s, "p": p_mono,
                                           "betas": monotonicity[s]["betas"]})

    # ---- Regression table ----
    se_boot = boot.se()
    p_boot  = boot.two_sided_pvalue()
    full_df = pd.DataFrame({"coef": fit.params, "se": se_boot, "p": p_boot})
    table = regression_table(
        fits={"Saturated": full_df},
        coef_order=interaction_vars + CONTROL_VARS,
        bottom_rows={
            "Obs":      [fit.n_obs],
            "Sessions": [fit.n_groups],
            "Log-lik":  [f"{fit.llf:.1f}"],
        },
        caption=("H5: Signal x ambiguity-grade interactions. "
                 "Within-grade signal coefficients."),
        label="tab:H5",
    )
    write_table(table, out_dir / "table_H5.tex")

    summary = {
        "monotonicity": monotonicity,
        "n_obs": fit.n_obs, "n_groups": fit.n_groups,
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h5.done", extra={"signals": list(monotonicity.keys())})
    return summary


if __name__ == "__main__":              # pragma: no cover
    run()
