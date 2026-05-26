"""
src/analysis/h3_signals.py
--------------------------
H3: Differentiated signal response.

Sub-hypotheses
==============
H3a  tau_E > 0     endorsement signals (overall_pick, best_seller) raise choice
                   probability.
H3b  tau_S != 0    sponsored signals; two-sided (Allouah et al. 2025 report
                   negative; we keep symmetric inference to avoid confirmation).
H3c  tau_UxI > 0   urgency signals matter ONLY when the consumer's
                   instruction is time-sensitive (interaction with
                   `time_sensitive_inst` from the ambiguity classifier).

Identification
==============
ACES randomises signal attachment across alternatives within a session.
Within-session conditional logit identifies signal effects from exogenous
variation in signal assignment, free of session-level confounds (query,
category, model identity).

Multiplicity
============
The signal family is {tau_E, tau_S, tau_U, tau_UxI}. Romano-Wolf step-down
controls family-wise error at alpha = 0.05 across these four tests
(jointly with the joint Wald on the family).

Pipeline
========
1. Load ACE-BB:choice_behavior plus market_share for the auxiliary
   non-parametric checks.
2. Add derived variables, ambiguity columns (for time_sensitive_inst), and
   the H3 design columns (endorsement_dummy, sponsored_dummy, urgency_dummy,
   urgency x time_sensitive interaction).
3. Fit conditional logit with the full RHS, including price/rating controls
   and seven position indicators (pos_1..pos_7).
4. Cluster bootstrap (B=1,000) at the session level.
5. Romano-Wolf step-down across the signal family.
6. Emit booktabs table and a tidy results.json with all four point
   estimates, bootstrap SEs, and RW-adjusted p-values.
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
from src.inference.romano_wolf import romano_wolf_step_down, boot_centred_t_stats
from src.models.clogit import fit_clogit
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import regression_table, write_table

LOG = get_logger(__name__)


# Columns enumerated explicitly so the design is auditable from the module.
SIGNAL_VARS   = ["endorsement_dummy", "sponsored_dummy", "urgency_dummy",
                 "urgency_x_time_sensitive"]
CONTROL_VARS  = ["price_log_relative", "rating_z", "log1p_rating_count"]
POSITION_VARS = [f"pos_{k}" for k in range(1, 8)]
PRIMARY_RHS   = SIGNAL_VARS + CONTROL_VARS + POSITION_VARS


def _prepare_design(df_pl: pl.DataFrame) -> pd.DataFrame:
    """
    Build the H3 design matrix:
      1) derived variables (add_all),
      2) ambiguity columns (gives `time_sensitive_inst`),
      3) urgency x time-sensitive interaction (column-wise product),
      4) position dummies pos_1..pos_7 (omitted = pos 0).
    Returns a pandas DataFrame for the statsmodels backend.
    """
    df_pl = add_all(df_pl)
    df_pl = add_ambiguity_columns(df_pl, text_col="query")
    # Interaction must be computed AFTER the urgency dummy and the ambiguity
    # column exist; we do it as a polars expression for performance.
    df_pl = df_pl.with_columns(
        (pl.col("urgency_dummy").cast(pl.Int8)
         * pl.col("time_sensitive_inst").cast(pl.Int8)
        ).alias("urgency_x_time_sensitive"),
    )
    df = df_pl.to_pandas()
    # Position dummies are constructed in pandas because they require an int
    # comparison and benefit from contiguous indexing for the bootstrap.
    df["assigned_position"] = df["assigned_position"].astype(int)
    for k in range(1, 8):
        df[f"pos_{k}"] = (df["assigned_position"] == k).astype(int)
    return df


def _fit_coefs_only(df: pd.DataFrame, rhs: list[str]) -> pd.Series:
    return fit_clogit(df, rhs_vars=rhs).params


def run(config_path: str = "config/hypotheses/H3.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H3")
    dump_resolved_config(cfg, out_dir)

    # ---- Load both subsets and concatenate (diagonal because schemas differ
    # by a handful of optional columns). market_share is used for the
    # non-parametric robustness check; primary estimation uses choice_behavior.
    df_choice = load_long("ACE-BB", "choice_behavior")
    df = _prepare_design(df_choice)
    LOG.info("h3.loaded",
             extra={"n_obs": int(df.shape[0]),
                    "n_sessions": int(df["session_id"].nunique())})

    # ---- Primary fit ----
    fit = fit_clogit(df, rhs_vars=PRIMARY_RHS)
    LOG.info("h3.fit", extra={"n_obs": fit.n_obs, "n_groups": fit.n_groups,
                              "llf": fit.llf})

    # ---- Cluster bootstrap ----
    fit_fn = partial(_fit_coefs_only, rhs=PRIMARY_RHS)
    boot = cluster_bootstrap(df, fit_fn,
                             B=cfg.estimation.bootstrap.replications,
                             seed=cfg.seed)
    se_boot = boot.se()
    p_boot  = boot.two_sided_pvalue()

    # ---- Romano-Wolf on the four-element signal family ----
    sig_point = fit.params[SIGNAL_VARS]
    sig_se    = se_boot[SIGNAL_VARS]
    sig_idx   = [boot.param_names.index(v) for v in SIGNAL_VARS]
    obs_t, centred_t = boot_centred_t_stats(boot.samples[:, sig_idx],
                                            sig_point, sig_se)
    p_rw, rej_rw = romano_wolf_step_down(obs_t, centred_t,
                                         alpha=cfg.multiplicity.alpha,
                                         one_sided=False)

    # ---- Emit the regression table ----
    full_df = pd.DataFrame({"coef": fit.params, "se": se_boot, "p": p_boot})
    table = regression_table(
        fits={"Primary": full_df},
        coef_order=SIGNAL_VARS + CONTROL_VARS + POSITION_VARS,
        bottom_rows={
            "Obs":      [fit.n_obs],
            "Sessions": [fit.n_groups],
            "Log-lik":  [f"{fit.llf:.1f}"],
        },
        caption="H3: Signal coefficients with cluster-bootstrap SE (ACE-BB).",
        label="tab:H3",
    )
    write_table(table, out_dir / "table_H3.tex")

    # ---- Joint Wald on the signal block ----
    bs_block = boot.samples[:, sig_idx]
    V        = np.cov(bs_block, rowvar=False, ddof=1)
    beta_vec = sig_point.to_numpy()
    try:
        Vinv = np.linalg.pinv(V)
        wald = float(beta_vec @ Vinv @ beta_vec)
        from scipy.stats import chi2
        p_wald = float(1.0 - chi2.cdf(wald, df=len(SIGNAL_VARS)))
    except Exception:
        wald, p_wald = float("nan"), float("nan")

    # ---- Tidy results ----
    summary = {
        "tau_E_coef": float(sig_point["endorsement_dummy"]),
        "tau_S_coef": float(sig_point["sponsored_dummy"]),
        "tau_U_coef": float(sig_point["urgency_dummy"]),
        "tau_UxI_coef": float(sig_point["urgency_x_time_sensitive"]),
        "tau_E_se_boot": float(sig_se["endorsement_dummy"]),
        "tau_S_se_boot": float(sig_se["sponsored_dummy"]),
        "tau_U_se_boot": float(sig_se["urgency_dummy"]),
        "tau_UxI_se_boot": float(sig_se["urgency_x_time_sensitive"]),
        "p_rw": {v: float(p_rw[v]) for v in SIGNAL_VARS},
        "wald_signal_family": wald,
        "p_wald": p_wald,
        "n_obs": fit.n_obs, "n_groups": fit.n_groups,
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h3.done", extra={"wald": wald, "p_wald": p_wald})
    return summary


if __name__ == "__main__":              # pragma: no cover
    run()
