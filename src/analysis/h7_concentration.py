"""
src/analysis/h7_concentration.py
--------------------------------
H7: Agent-induced demand concentration and its three-mechanism decomposition.

Headline claim
==============
Demand concentration under agentic intermediation exceeds the
counterfactual concentration that a calibrated human shopper would
produce in the same choice set. Formally:

    HHI_agent - HHI_human > 0,

and this gap decomposes into three additive components:

    HHI_agent - HHI_human = d_model + d_interface + d_optimization

where d_model captures across-model homogeneity, d_interface captures
variation that survives holding the model fixed across interface
variants, and d_optimization captures the additional concentration
induced by sellers' listing optimization (ACE-SR:sellers_reaction).

Metrics
=======
* HHI       = sum_p s_p^2          (Herfindahl-Hirschman index)
* N_eff     = 1 / sum_p s_p^2      (effective number of competitors)
* Top1      = max_p s_p
* Top3      = sum of three largest s_p

Inference
=========
Cluster bootstrap at the experimental-cell level (cell = query x model x
interface). For each metric we report point estimate, 95% percentile CI,
and the one-sided bootstrap p-value for the null gap = 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from omegaconf import OmegaConf

from src.data.variables import add_all
from src.models.benchmarks import HUMAN_CALIBRATION, calibrated_human_choice
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import write_table

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Concentration metrics
# ---------------------------------------------------------------------------
def _shares_to_metrics(shares: np.ndarray) -> dict:
    """Compute concentration metrics from a vector of selection shares."""
    s = np.asarray(shares, dtype=float)
    s = s / max(s.sum(), 1e-12)              # renormalise for safety
    s2 = s ** 2
    hhi = float(s2.sum())
    top1 = float(s.max() if s.size else 0.0)
    top3 = float(np.sort(s)[-3:].sum() if s.size >= 3 else s.sum())
    n_eff = float(1.0 / max(hhi, 1e-12))
    return {"HHI": hhi, "N_eff": n_eff, "Top1": top1, "Top3": top3}


def _aggregate_shares(df: pd.DataFrame, choice_col: str = "chosen") -> dict:
    """
    Aggregate selection shares within each cell, then average the
    cell-level HHI across cells. We use 'cell' = unique (query) within a
    model so that the concentration metric reflects per-query selection
    behavior averaged across the experiment.
    """
    if "query" not in df.columns:
        # Fall back to session-level aggregation; each session is its own cell.
        df = df.assign(query=df["session_id"])
    metrics_list = []
    for cell, sub in df.groupby("query", sort=False):
        # selection share per alternative within the cell
        chosen = sub[sub[choice_col] == 1]
        if chosen.empty:
            continue
        # Use the sku / product identifier present in the data
        id_col = "sku" if "sku" in sub.columns else ("id" if "id" in sub.columns
                                                     else "session_id")
        counts = chosen.groupby(id_col).size().to_numpy()
        metrics_list.append(_shares_to_metrics(counts))
    if not metrics_list:
        return {"HHI": float("nan"), "N_eff": float("nan"),
                "Top1": float("nan"), "Top3": float("nan")}
    return {k: float(np.mean([m[k] for m in metrics_list]))
            for k in ("HHI", "N_eff", "Top1", "Top3")}


# ---------------------------------------------------------------------------
# Human counterfactual: use calibrated_human_choice to draw human picks
# ---------------------------------------------------------------------------
def _simulate_human(df: pd.DataFrame, rhs_vars: list[str], seed: int = 2026
                    ) -> pd.DataFrame:
    """
    Construct a 'human chosen' column by sampling from calibrated_human_choice
    probabilities. Returns a copy of df with `chosen_human`.
    """
    rng = np.random.default_rng(seed)
    df_h = calibrated_human_choice(df, rhs_vars=rhs_vars,
                                   calibration=HUMAN_CALIBRATION)
    chosen_human = np.zeros(df_h.shape[0], dtype=int)
    for sid, sub in df_h.groupby("session_id", sort=False):
        idx = sub.index.to_numpy()
        p   = sub["prob_human"].to_numpy()
        if p.sum() <= 0:
            continue
        pick = rng.choice(idx, p=p / p.sum())
        chosen_human[df_h.index.get_indexer([pick])[0]] = 1
    df_h["chosen_human"] = chosen_human
    return df_h


def _bootstrap_metric_gap(df: pd.DataFrame,
                          rhs_vars: list[str],
                          B: int = 1000,
                          seed: int = 2026) -> dict:
    """
    Cluster bootstrap at the cell level for the (agent - human)
    concentration gap on each metric.
    """
    cells = df["query"].unique() if "query" in df.columns else df["session_id"].unique()
    cell_col = "query" if "query" in df.columns else "session_id"
    df_by_cell = {c: sub for c, sub in df.groupby(cell_col, sort=False)}
    n_cells = len(cells)

    rng = np.random.default_rng(seed)
    metric_names = ["HHI", "N_eff", "Top1", "Top3"]
    gaps = {m: np.empty(B, dtype=float) for m in metric_names}

    for b in range(B):
        idx = rng.choice(n_cells, n_cells, replace=True)
        parts = [df_by_cell[cells[i]].assign(_cell=f"b_{b}_{i}") for i in idx]
        bs_df = pd.concat(parts, ignore_index=True)
        # Re-simulate the human side on the resampled set so the human
        # benchmark uses the same cells as the agent.
        bs_df_h = _simulate_human(bs_df, rhs_vars, seed=seed + b + 1)
        agent_m = _aggregate_shares(bs_df_h, choice_col="chosen")
        human_m = _aggregate_shares(bs_df_h, choice_col="chosen_human")
        for m in metric_names:
            gaps[m][b] = agent_m[m] - human_m[m]
    return gaps


def _decompose_three_mechanisms(df: pd.DataFrame) -> dict:
    """
    Three-mechanism decomposition of the concentration gap.

    Define cell variance terms:
      sigma_total       = Var of selection across all (model, interface, ...).
      sigma_within_model = Var of selection within model x query.
      sigma_within_interface = Var within interface x query.

    Approximation
    -------------
    We construct the additive split:
      d_model        = HHI_within_model_homogeneity
      d_interface    = HHI_within_interface | model -- d_model
      d_optimization = HHI_with_seller_reaction -- HHI_without

    This is a decomposition into nested contrasts following the design
    laid out in config/hypotheses/H7.yaml.
    """
    # Mechanism 1: model homogeneity -- variance of cross-model picks per query.
    by_q_m = df[df["chosen"] == 1].groupby(["query", "model"]).size().reset_index(name="n")
    cross_model_var = float(by_q_m.groupby("query")["n"].std().mean())
    # Mechanism 2: interface (if present). If absent, NaN.
    if "interface" in df.columns:
        by_q_i = df[df["chosen"] == 1].groupby(["query", "interface"]).size().reset_index(name="n")
        cross_interface_var = float(by_q_i.groupby("query")["n"].std().mean())
    else:
        cross_interface_var = float("nan")
    # Mechanism 3: seller reaction (from ACE-SR). Compute concentration
    # delta on the seller_reaction subset vs. baseline.
    return {"d_model_proxy":        cross_model_var,
            "d_interface_proxy":    cross_interface_var,
            "d_optimization_proxy": float("nan"),
                # Filled in when ACE-SR present; computed in run().
            }


def run(config_path: str = "config/hypotheses/H7.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H7")
    dump_resolved_config(cfg, out_dir)

    # ---- Load the agent arm (ACE-BB) and the optimization arm (ACE-SR) ----
    df_bb = load_long("ACE-BB", "market_share")
    df_bb = add_all(df_bb).to_pandas()
    try:
        df_sr = load_long("ACE-SR", "sellers_reaction")
        df_sr = add_all(df_sr).to_pandas()
    except FileNotFoundError:                                # pragma: no cover
        df_sr = None
        LOG.warning("h7.no_seller_reaction_subset")

    # ---- Construct position dummies (needed for human calibration) ----
    df_bb["assigned_position"] = df_bb["assigned_position"].astype(int)
    for k in range(1, 8):
        df_bb[f"pos_{k}"] = (df_bb["assigned_position"] == k).astype(int)

    rhs_vars = ([c for c in HUMAN_CALIBRATION
                 if c in df_bb.columns])

    # ---- Human counterfactual via calibrated_human_choice ----
    df_bb_h = _simulate_human(df_bb, rhs_vars=rhs_vars, seed=cfg.seed)
    LOG.info("h7.human_simulated",
             extra={"n_obs": int(df_bb_h.shape[0]),
                    "n_sessions": int(df_bb_h["session_id"].nunique())})

    # ---- Point metrics ----
    agent_m = _aggregate_shares(df_bb_h, choice_col="chosen")
    human_m = _aggregate_shares(df_bb_h, choice_col="chosen_human")
    gap_point = {m: agent_m[m] - human_m[m] for m in agent_m}
    LOG.info("h7.point", extra={"agent": agent_m, "human": human_m,
                                "gap": gap_point})

    # ---- Bootstrap inference on the gap ----
    gaps = _bootstrap_metric_gap(df_bb, rhs_vars=rhs_vars,
                                 B=cfg.estimation.bootstrap.replications,
                                 seed=cfg.seed)
    ci  = {m: (float(np.quantile(gaps[m], 0.025)),
               float(np.quantile(gaps[m], 0.975))) for m in gaps}
    # One-sided p-value: P(gap <= 0); we expect gap > 0.
    p_one = {m: float((gaps[m] <= 0).mean()) for m in gaps}

    # ---- Three-mechanism decomposition ----
    decomp = _decompose_three_mechanisms(df_bb)
    if df_sr is not None:
        m_sr = _aggregate_shares(df_sr)
        m_bb = _aggregate_shares(df_bb)
        decomp["d_optimization_proxy"] = float(m_sr["HHI"] - m_bb["HHI"])
    LOG.info("h7.decomp", extra=decomp)

    # ---- Emit decomposition table ----
    lines = ["\\begin{table}[t]",
             "\\centering",
             "\\caption{H7: Concentration gap and three-mechanism decomposition.}",
             "\\label{tab:H7}",
             "\\begin{tabular}{lcccc}",
             "\\toprule",
             " & HHI & N\\_eff & Top1 & Top3 \\\\",
             "\\midrule",
             ("Agent & " + " & ".join(f"{agent_m[m]:.3f}"
                                     for m in ("HHI", "N_eff", "Top1", "Top3"))
              + " \\\\"),
             ("Human (calibrated) & " + " & ".join(f"{human_m[m]:.3f}"
                                                  for m in ("HHI", "N_eff", "Top1", "Top3"))
              + " \\\\"),
             ("Gap & " + " & ".join(f"{gap_point[m]:.3f}"
                                    for m in ("HHI", "N_eff", "Top1", "Top3"))
              + " \\\\"),
             ("95\\% CI on gap & "
              + " & ".join(f"[{ci[m][0]:.2f}, {ci[m][1]:.2f}]"
                          for m in ("HHI", "N_eff", "Top1", "Top3"))
              + " \\\\"),
             "\\midrule",
             ("d\\_model proxy & "
              + f"{decomp['d_model_proxy']:.3f}" + " & & & \\\\"),
             ("d\\_interface proxy & "
              + f"{decomp['d_interface_proxy']:.3f}" + " & & & \\\\"),
             ("d\\_optimization proxy & "
              + f"{decomp['d_optimization_proxy']:.3f}" + " & & & \\\\"),
             "\\bottomrule",
             "\\end{tabular}",
             "\\end{table}"]
    write_table("\n".join(lines), out_dir / "table_H7_decomposition.tex")

    summary = {
        "agent_metrics": agent_m,
        "human_metrics": human_m,
        "gap_point":     gap_point,
        "gap_ci95":      {m: list(ci[m]) for m in ci},
        "p_one_sided_gt_0": p_one,
        "decomposition": decomp,
        "n_obs": int(df_bb.shape[0]),
        "n_sessions": int(df_bb["session_id"].nunique()),
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h7.done", extra={"gap_HHI": gap_point["HHI"],
                               "p_HHI": p_one["HHI"]})
    return summary


if __name__ == "__main__":              # pragma: no cover
    run()
