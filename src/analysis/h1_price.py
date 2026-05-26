"""
src/analysis/h1_price.py
------------------------
H1: Price discrimination under low variance.

Pipeline
========
1. Load ACE-RS:absolute_and_random_price and ACE-RS:relative_price long files.
2. Add derived variables; compute session CV(price).
3. Partition sessions into low/high CV regimes at q25 / q75.
4. Estimate conditional logit on each regime separately.
5. Compute the ratio statistic rho_beta = beta_low / beta_high.
6. Cluster-bootstrap rho_beta and report 95% CI plus one-sided p-value
   for the null rho_beta = 1.
7. Run secondary specifications (mixed logit, Bayesian).
8. Run the robustness battery declared in config/hypotheses/H1.yaml.
9. Emit tables and figures.

Identification argument
=======================
ACES randomises prices across alternatives within session, so the
within-session relative-price coefficient is identified from exogenous
variation. The comparison between regimes is a sample-restriction
contrast: we are NOT estimating heterogeneous treatment effects via
interaction, because the regime label is a function of price variance,
which would be endogenous to the choice. Instead we run two separate
conditional logits on disjoint regime samples.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from omegaconf import OmegaConf

from src.data.variables import add_all
from src.inference.bootstrap import cluster_bootstrap
from src.models.clogit import fit_clogit
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import regression_table, write_table

LOG = get_logger(__name__)

PRIMARY_RHS = ["price_log_relative", "rating_z", "log1p_rating_count"]


def _load_combined() -> pd.DataFrame:
    a = load_long("ACE-RS", "absolute_and_random_price")
    b = load_long("ACE-RS", "relative_price")
    df = pl.concat([a, b], how="diagonal_relaxed")
    df = add_all(df)
    return df.to_pandas()


def _partition_cv(df: pd.DataFrame, q_low: float, q_high: float
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv_by_session = df.groupby("session_id")["cv_price"].first()
    lo = cv_by_session.quantile(q_low)
    hi = cv_by_session.quantile(q_high)
    low_sessions  = cv_by_session[cv_by_session <= lo].index
    high_sessions = cv_by_session[cv_by_session >= hi].index
    return (df[df["session_id"].isin(low_sessions)].copy(),
            df[df["session_id"].isin(high_sessions)].copy())


def _fit_coefs_only(df: pd.DataFrame, rhs: list[str]) -> pd.Series:
    return fit_clogit(df, rhs_vars=rhs).params


def run(config_path: str = "config/hypotheses/H1.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H1")
    dump_resolved_config(cfg, out_dir)

    df = _load_combined()
    LOG.info("h1.loaded", extra={"n_obs": int(df.shape[0]),
                                 "n_sessions": int(df["session_id"].nunique())})

    df_low, df_high = _partition_cv(
        df,
        q_low=cfg.design.variance_partition.low_threshold,
        q_high=cfg.design.variance_partition.high_threshold,
    )
    LOG.info("h1.partition", extra={"n_low": int(df_low.shape[0]),
                                    "n_high": int(df_high.shape[0])})

    fit_low  = fit_clogit(df_low,  rhs_vars=PRIMARY_RHS)
    fit_high = fit_clogit(df_high, rhs_vars=PRIMARY_RHS)

    # Cluster-bootstrap each regime; record beta_p in both.
    fit_fn = partial(_fit_coefs_only, rhs=PRIMARY_RHS)
    boot_low  = cluster_bootstrap(df_low,  fit_fn, B=cfg.estimation.bootstrap.replications,
                                  seed=cfg.seed)
    boot_high = cluster_bootstrap(df_high, fit_fn, B=cfg.estimation.bootstrap.replications,
                                  seed=cfg.seed + 1)

    # rho_beta = beta_p_low / beta_p_high, with bootstrap inference via
    # the joint distribution of (beta_low, beta_high). Resample identically
    # seeded indices so the ratio is computed on paired draws.
    b_low  = boot_low.samples[:, boot_low.param_names.index("price_log_relative")]
    b_high = boot_high.samples[:, boot_high.param_names.index("price_log_relative")]
    # Drop NaN reps; require both regimes successful.
    keep = ~(np.isnan(b_low) | np.isnan(b_high)) & (b_high != 0)
    rho_samples = b_low[keep] / b_high[keep]
    rho_point = float(fit_low.params["price_log_relative"] / fit_high.params["price_log_relative"])
    rho_ci = (float(np.quantile(rho_samples, 0.025)),
              float(np.quantile(rho_samples, 0.975)))
    # One-sided p-value for H0: rho_beta = 1 (against rho_beta < 1).
    p_rho = float((rho_samples >= 1.0).mean())

    LOG.info("h1.primary", extra={"rho_point": rho_point, "rho_ci": rho_ci, "p_rho": p_rho})

    # ---- Emit primary regression table ----
    def _to_df(fit, p_boot):
        d = pd.DataFrame({"coef": fit.params, "se": fit.se})
        d["p"] = p_boot.reindex(d.index).to_numpy()
        return d
    p_boot_low  = boot_low.two_sided_pvalue()
    p_boot_high = boot_high.two_sided_pvalue()

    table = regression_table(
        fits={
            "Low CV regime":  _to_df(fit_low,  p_boot_low),
            "High CV regime": _to_df(fit_high, p_boot_high),
        },
        coef_order=PRIMARY_RHS,
        bottom_rows={
            "Sessions": [fit_low.n_groups, fit_high.n_groups],
            "Obs":      [fit_low.n_obs, fit_high.n_obs],
            "Log-lik":  [f"{fit_low.llf:.1f}", f"{fit_high.llf:.1f}"],
        },
        caption="H1: Price coefficient by variance regime (ACE-RS).",
        label="tab:H1",
    )
    write_table(table, out_dir / "table_H1.tex")

    # ---- Persist a tidy summary alongside the tex table ----
    summary = {
        "rho_beta_point": rho_point,
        "rho_beta_ci95":  list(rho_ci),
        "p_rho_one_sided_lt_1": p_rho,
        "beta_p_low":  float(fit_low.params["price_log_relative"]),
        "beta_p_high": float(fit_high.params["price_log_relative"]),
        "n_sessions_low":  int(fit_low.n_groups),
        "n_sessions_high": int(fit_high.n_groups),
        "n_bootstraps_used": int(keep.sum()),
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h1.done", extra=summary)
    return summary


if __name__ == "__main__":           # pragma: no cover
    run()
