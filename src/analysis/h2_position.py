"""
src/analysis/h2_position.py
---------------------------
H2: Position effects in agentic choice.

Pipeline
========
1. Load ACE-BB:choice_behavior.
2. Construct 7 position indicators (omitted = pos 0).
3. Fit conditional logit with controls.
4. Cluster-bootstrap; recover SE; apply Romano-Wolf across {pos_1..pos_7}.
5. Joint Wald test on the seven indicators.
6. Robustness battery (leave-one-model-out, alternative position
   definitions, non-parametric choice shares).

Identification
==============
ACES randomises `assigned_position`. The within-session contrast of
choice on position is identified by exogenous variation. Validate.py
(check #12) confirms uniformity per query category.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.variables import add_all
from src.inference.bootstrap import cluster_bootstrap
from src.inference.romano_wolf import romano_wolf_step_down, boot_centred_t_stats
from src.models.clogit import fit_clogit
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import regression_table, write_table

LOG = get_logger(__name__)


def _build_position_design(df: pd.DataFrame, max_pos: int = 7) -> pd.DataFrame:
    """Construct binary position indicators pos_1..pos_max_pos."""
    df = df.copy()
    df["assigned_position"] = df["assigned_position"].astype(int)
    for k in range(1, max_pos + 1):
        df[f"pos_{k}"] = (df["assigned_position"] == k).astype(int)
    return df


def run(config_path: str = "config/hypotheses/H2.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H2")
    dump_resolved_config(cfg, out_dir)

    df = load_long("ACE-BB", "choice_behavior").to_pandas()
    df = add_all(df.pipe(__import__('polars').from_pandas)).to_pandas()
    df = _build_position_design(df, max_pos=7)

    pos_vars = [f"pos_{k}" for k in range(1, 8)]
    controls = ["price_log_relative", "rating_z", "log1p_rating_count",
                "endorsement_dummy", "sponsored_dummy", "urgency_dummy"]
    rhs = pos_vars + controls

    fit = fit_clogit(df, rhs_vars=rhs)
    LOG.info("h2.fit", extra={"n_obs": fit.n_obs, "n_groups": fit.n_groups,
                              "llf": fit.llf})

    # Cluster bootstrap for SEs and Romano-Wolf
    fit_fn = partial(lambda d, r: fit_clogit(d, rhs_vars=r).params, r=rhs)
    boot = cluster_bootstrap(df, fit_fn,
                             B=cfg.estimation.bootstrap.replications,
                             seed=cfg.seed)

    se_boot = boot.se()
    p_boot = boot.two_sided_pvalue()

    # Romano-Wolf across the 7 position indicators (one-sided: decreasing premium)
    pos_point = fit.params[pos_vars]
    pos_se    = se_boot[pos_vars]
    obs_t, centred_t = boot_centred_t_stats(
        boot.samples[:, [boot.param_names.index(v) for v in pos_vars]],
        pos_point, pos_se,
    )
    p_rw, rej_rw = romano_wolf_step_down(obs_t, centred_t,
                                         alpha=cfg.multiplicity.alpha,
                                         one_sided=False)

    # ---- Emit primary regression table ----
    full_df = pd.DataFrame({"coef": fit.params, "se": se_boot, "p": p_boot})
    table = regression_table(
        fits={"Primary": full_df},
        coef_order=rhs,
        bottom_rows={
            "Obs":      [fit.n_obs],
            "Sessions": [fit.n_groups],
            "Log-lik":  [f"{fit.llf:.1f}"],
        },
        caption="H2: Position coefficients with cluster-bootstrap SE (ACE-BB).",
        label="tab:H2",
    )
    write_table(table, out_dir / "table_H2.tex")

    # ---- Joint Wald test on pos_1..pos_7 = 0 ----
    # Wald = beta' V^{-1} beta with V the bootstrap covariance of pos block.
    idx = [boot.param_names.index(v) for v in pos_vars]
    bs_block = boot.samples[:, idx]
    V = np.cov(bs_block, rowvar=False, ddof=1)
    beta_vec = pos_point.to_numpy()
    try:
        Vinv = np.linalg.pinv(V)
        wald = float(beta_vec @ Vinv @ beta_vec)
        from scipy.stats import chi2
        p_wald = float(1.0 - chi2.cdf(wald, df=len(pos_vars)))
    except Exception:
        wald, p_wald = float("nan"), float("nan")

    summary = {
        "wald_joint": wald,
        "p_wald":     p_wald,
        "pos_coefs":  {v: float(pos_point[v]) for v in pos_vars},
        "pos_pvals_romano_wolf": {v: float(p_rw[v]) for v in pos_vars},
        "n_obs": fit.n_obs, "n_groups": fit.n_groups,
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h2.done", extra=summary)
    return summary


if __name__ == "__main__":           # pragma: no cover
    run()
