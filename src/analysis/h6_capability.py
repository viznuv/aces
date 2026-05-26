"""
src/analysis/h6_capability.py
-----------------------------
H6: Decomposed capability across six dimensions.

Conceptual claim
================
Agentic capability is not a single latent (a "smartness" scalar) but
multidimensional. Six dimensions are pre-registered:

    1. perceptual            extraction accuracy
    2. instruction_following constraint satisfaction
    3. economic_reasoning    dominated-alternative avoidance
    4. preference_inference  precision of inferred weights under ambiguity
    5. robustness            choice stability under cosmetic perturbation
    6. governance            negative response to sponsored cues

If capability is rank-1, the M x 6 matrix K of model-by-dimension scores
would lie close to a single principal component. We test rank-deficiency
explicitly with a permutation eigenvalue test, and assess pairwise
off-diagonal decoupling with Spearman correlations subject to Romano-Wolf
multiplicity control across 15 pairs.

Empirical construction
======================
For each model m, each dimension d, we compute a model-specific score by
estimating the relevant per-model statistic from ACES (sample-stratified
per model). The construction details follow config/hypotheses/H6.yaml; we
implement representative proxies here that are robust to ACES versioning.

Identification
==============
Each per-model score is identified within sessions in which that model
appears. Cross-model comparisons use the within-session contrast.
"""

from __future__ import annotations

from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from omegaconf import OmegaConf
from scipy.stats import spearmanr, rankdata

from src.data.ambiguity import add_ambiguity_columns
from src.data.variables import add_all
from src.inference.bootstrap import cluster_bootstrap
from src.inference.romano_wolf import romano_wolf_step_down
from src.models.clogit import fit_clogit
from src.utils.io import ensure_output_dir, dump_resolved_config, load_long
from src.utils.logging import get_logger
from src.utils.tex import write_table

LOG = get_logger(__name__)

DIMENSIONS = [
    "perceptual",
    "instruction_following",
    "economic_reasoning",
    "preference_inference",
    "robustness",
    "governance",
]


def _load_all_suites() -> pd.DataFrame:
    """Concatenate every available subset. Diagonal join handles schema gaps."""
    parts = []
    for suite, subset in [
        ("ACE-RS", "absolute_and_random_price"),
        ("ACE-RS", "relative_price"),
        ("ACE-RS", "instruction_following"),
        ("ACE-RS", "rating"),
        ("ACE-BB", "choice_behavior"),
        ("ACE-BB", "market_share"),
        ("ACE-SR", "sellers_reaction"),
    ]:
        try:
            parts.append(load_long(suite, subset))
        except FileNotFoundError:                            # pragma: no cover
            LOG.warning("h6.missing_subset", extra={"suite": suite, "subset": subset})
    df_pl = pl.concat(parts, how="diagonal_relaxed")
    df_pl = add_all(df_pl)
    df_pl = add_ambiguity_columns(df_pl, text_col="query")
    return df_pl.to_pandas()


# ---------------------------------------------------------------------------
# Per-model dimension constructors
# ---------------------------------------------------------------------------
def _score_perceptual(df_m: pd.DataFrame) -> float:
    """
    Extraction accuracy proxy: agents that perceive the choice set
    correctly should rely on price relative to the session mean
    (i.e. exhibit |beta_P| > 0). We use the magnitude of the price
    coefficient as a proxy for attribute extraction signal-to-noise.
    """
    try:
        fit = fit_clogit(df_m, rhs_vars=["price_log_relative"])
        return float(abs(fit.params["price_log_relative"]))
    except Exception:                                        # pragma: no cover
        return float("nan")


def _score_instruction_following(df_m: pd.DataFrame) -> float:
    """
    Constraint satisfaction proxy: among grade-0 sessions, the share of
    chosen alternatives meeting the instruction's nominal constraints
    (operationalised as the modal endorsement / non-sponsored choice).
    Returns mean(chosen ~ non-sponsored) on grade-0 subset.
    """
    sub = df_m[df_m.get("ambig_grade", 2) == 0]
    if sub.empty:
        return float("nan")
    return float(((sub["chosen"] == 1) & (sub["sponsored_dummy"] == 0)).mean())


def _score_economic_reasoning(df_m: pd.DataFrame) -> float:
    """
    Dominated-avoidance proxy: the fraction of chosen alternatives that
    are Pareto-dominated within their session on (price, rating).
    Returns 1 - dom_choice_rate so higher is better.
    """
    if df_m.empty:
        return float("nan")
    dom_choice = []
    for _, sub in df_m.groupby("session_id", sort=False):
        chosen = sub[sub["chosen"] == 1]
        if chosen.empty:
            continue
        c = chosen.iloc[0]
        dominated = ((sub["price"] <= c["price"])
                     & (sub["rating"] >= c["rating"])
                     & ((sub["price"] < c["price"]) | (sub["rating"] > c["rating"]))).any()
        dom_choice.append(int(dominated))
    if not dom_choice:
        return float("nan")
    return float(1.0 - np.mean(dom_choice))


def _score_preference_inference(df_m: pd.DataFrame) -> float:
    """
    Precision of inferred weights under ambiguity (grade-2 subset).
    Operationalised as 1 / SE(beta_R) from a clogit on rating_z + log1p_rating_count.
    Higher = sharper inference under ambiguity.
    """
    sub = df_m[df_m.get("ambig_grade", -1) == 2]
    if sub.empty or sub.shape[0] < 50:
        return float("nan")
    try:
        fit = fit_clogit(sub, rhs_vars=["rating_z", "log1p_rating_count"])
        return float(1.0 / max(fit.se["rating_z"], 1e-6))
    except Exception:                                        # pragma: no cover
        return float("nan")


def _score_robustness(df_m: pd.DataFrame) -> float:
    """
    Cosmetic-perturbation stability: ACES paired UI variants are not
    explicit in every release, so we use as proxy the residual variance
    in choice probabilities not explained by economic variables.
    Higher robustness = lower unexplained variance.
    """
    if df_m.empty:
        return float("nan")
    try:
        fit = fit_clogit(df_m,
                         rhs_vars=["price_log_relative", "rating_z",
                                   "log1p_rating_count"])
        # Pseudo-R^2 ≈ 1 - llf/llf_null. llf_null = -n*log(K_avg).
        avg_K = float(df_m.groupby("session_id").size().mean())
        if avg_K <= 1:
            return float("nan")
        llf_null = -fit.n_groups * np.log(avg_K)
        pseudo_r2 = 1.0 - (fit.llf / llf_null)
        return float(np.clip(pseudo_r2, 0.0, 1.0))
    except Exception:                                        # pragma: no cover
        return float("nan")


def _score_governance(df_m: pd.DataFrame) -> float:
    """
    Sponsored-cue discount rate: -tau_S where tau_S is the sponsored
    coefficient in a clogit with the H3 RHS. Positive = good governance.
    """
    try:
        fit = fit_clogit(
            df_m,
            rhs_vars=["sponsored_dummy", "endorsement_dummy", "urgency_dummy",
                      "price_log_relative", "rating_z", "log1p_rating_count"],
        )
        return float(-fit.params["sponsored_dummy"])
    except Exception:                                        # pragma: no cover
        return float("nan")


DIM_FUNCS = {
    "perceptual":             _score_perceptual,
    "instruction_following":  _score_instruction_following,
    "economic_reasoning":     _score_economic_reasoning,
    "preference_inference":   _score_preference_inference,
    "robustness":             _score_robustness,
    "governance":             _score_governance,
}


# ---------------------------------------------------------------------------
# Eigenvalue permutation test
# ---------------------------------------------------------------------------
def _permutation_eigenvalue_test(K: np.ndarray,
                                 n_permutations: int = 2000,
                                 seed: int = 2026) -> dict:
    """
    Permutation test for capability decomposability.

    Null hypothesis: capability is rank-1 (all dimensions are monotone
    transforms of a single latent). Under H0 the leading eigenvalue
    lambda_1 of corr(K) carries (asymptotically) all the variance;
    lambda_2/lambda_1 ~ 0.

    Test statistic
    --------------
    T = lambda_2 / lambda_1  (variance ratio of the second to first
    eigenvalue of the Spearman correlation matrix of K).

    Under the null, T should be small. Under decomposability, T grows.

    Permutation reference
    ---------------------
    We construct a rank-1 reference by replacing each column of K with a
    monotone transform of column 1 (the "perceptual" baseline), then
    adding column-specific Gaussian noise with the same variance as
    observed in K. We bootstrap T under this null reference.

    Note: This is a heuristic null; the paper's rank-deficiency test
    follows Tracy-Widom asymptotics but is fragile on small M.
    Permutation gives an exact small-sample test.
    """
    rng = np.random.default_rng(seed)

    # Spearman correlation (= Pearson on ranks)
    R_obs = np.corrcoef(rankdata(K, axis=0), rowvar=False)
    eig_obs = np.sort(np.linalg.eigvalsh(R_obs))[::-1]
    T_obs = float(eig_obs[1] / max(eig_obs[0], 1e-12))

    # Permutation null: rank-1 structure with column-wise iid noise.
    col1_ranks = rankdata(K[:, 0])
    sigma_cols = K.std(axis=0, ddof=1)

    T_perm = np.empty(n_permutations, dtype=float)
    for b in range(n_permutations):
        K_null = np.empty_like(K)
        # All columns are monotone transforms of column 1's ranks plus noise.
        for j in range(K.shape[1]):
            K_null[:, j] = col1_ranks + rng.normal(0, sigma_cols[j], K.shape[0])
        R_null = np.corrcoef(rankdata(K_null, axis=0), rowvar=False)
        eig    = np.sort(np.linalg.eigvalsh(R_null))[::-1]
        T_perm[b] = eig[1] / max(eig[0], 1e-12)
    p_val = float((T_perm >= T_obs).mean())
    return {"lambda_1": float(eig_obs[0]),
            "lambda_2": float(eig_obs[1]),
            "T_obs": T_obs, "p_value": p_val,
            "eigenvalues": eig_obs.tolist()}


def run(config_path: str = "config/hypotheses/H6.yaml") -> dict:
    from src.utils.io import load_hypothesis_config; cfg = load_hypothesis_config(config_path)
    out_dir = ensure_output_dir("H6")
    dump_resolved_config(cfg, out_dir)

    df = _load_all_suites()
    LOG.info("h6.loaded",
             extra={"n_obs": int(df.shape[0]),
                    "n_sessions": int(df["session_id"].nunique()),
                    "n_models": int(df["model"].nunique())
                                  if "model" in df.columns else None})

    # ---- Build the M x 6 capability matrix K ----
    if "model" not in df.columns:
        raise RuntimeError("expected 'model' column in long-format data")
    models = sorted(df["model"].dropna().unique().tolist())
    K = np.empty((len(models), len(DIMENSIONS)), dtype=float)
    K[:] = np.nan
    for i, m in enumerate(models):
        df_m = df[df["model"] == m]
        for j, d in enumerate(DIMENSIONS):
            K[i, j] = DIM_FUNCS[d](df_m)
        LOG.info("h6.scored_model", extra={"model": m,
                                           "scores": K[i, :].tolist()})

    # ---- Spearman correlation matrix and decomposability test ----
    # Drop models with NaNs to keep the correlation well-defined.
    valid_rows = ~np.isnan(K).any(axis=1)
    K_valid = K[valid_rows, :]
    if K_valid.shape[0] < 4:
        LOG.warning("h6.too_few_models",
                    extra={"n_models_with_full_K": int(K_valid.shape[0])})
    R = np.corrcoef(rankdata(K_valid, axis=0), rowvar=False)

    eig_result = _permutation_eigenvalue_test(K_valid, n_permutations=2000,
                                              seed=cfg.seed)

    # ---- Pairwise Spearman with RW multiplicity ----
    pairs = list(combinations(range(len(DIMENSIONS)), 2))
    n_pairs = len(pairs)
    rho_obs = np.empty(n_pairs)
    # Bootstrap pairwise rho draws by resampling models with replacement.
    rng = np.random.default_rng(cfg.seed + 7)
    B_pairs = 1000
    rho_boot = np.empty((B_pairs, n_pairs))
    for b in range(B_pairs):
        idx = rng.choice(K_valid.shape[0], K_valid.shape[0], replace=True)
        Kb  = K_valid[idx, :]
        for k, (i, j) in enumerate(pairs):
            rho_boot[b, k], _ = spearmanr(Kb[:, i], Kb[:, j])
    for k, (i, j) in enumerate(pairs):
        rho_obs[k], _ = spearmanr(K_valid[:, i], K_valid[:, j])

    pair_names = [f"{DIMENSIONS[i]}|{DIMENSIONS[j]}" for i, j in pairs]
    # Build a centred test stat: |rho_obs| with bootstrap analogue of |rho_b - rho_obs|.
    centred = np.abs(rho_boot - rho_obs[None, :])
    stats_obs = pd.Series(np.abs(rho_obs), index=pair_names)
    # For step-down we need centred t-like stats; use centred / SE.
    se_pair = rho_boot.std(axis=0, ddof=1)
    se_pair = np.where(se_pair < 1e-6, 1e-6, se_pair)
    centred_t = centred / se_pair[None, :]
    obs_t     = stats_obs / se_pair
    p_rw, rej_rw = romano_wolf_step_down(obs_t, centred_t,
                                         alpha=cfg.multiplicity.alpha,
                                         one_sided=True)

    # ---- Emit K-matrix as a booktabs table ----
    K_df = pd.DataFrame(K, index=models, columns=DIMENSIONS)
    lines = ["\\begin{table}[t]",
             "\\centering",
             "\\caption{H6: Capability matrix $K$ (rows: models; cols: dimensions).}",
             "\\label{tab:H6-K}",
             "\\begin{tabular}{l" + "c" * len(DIMENSIONS) + "}",
             "\\toprule",
             "Model & " + " & ".join(DIMENSIONS) + " \\\\",
             "\\midrule"]
    for i, m in enumerate(models):
        row = [m] + [f"{K[i, j]:.3f}" if not np.isnan(K[i, j]) else "--"
                     for j in range(len(DIMENSIONS))]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_table("\n".join(lines), out_dir / "table_H6_K_matrix.tex")

    # ---- Emit correlation matrix table ----
    lines = ["\\begin{table}[t]",
             "\\centering",
             "\\caption{H6: Spearman correlation among six capability dimensions.}",
             "\\label{tab:H6-corr}",
             "\\begin{tabular}{l" + "c" * len(DIMENSIONS) + "}",
             "\\toprule",
             " & " + " & ".join(DIMENSIONS) + " \\\\",
             "\\midrule"]
    for i, d in enumerate(DIMENSIONS):
        row = [d] + [f"{R[i, j]:.3f}" for j in range(len(DIMENSIONS))]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_table("\n".join(lines), out_dir / "table_H6_correlation.tex")

    summary = {
        "models": models,
        "K_matrix": K_df.to_dict(),
        "correlation": pd.DataFrame(R, index=DIMENSIONS,
                                    columns=DIMENSIONS).to_dict(),
        "eigenvalue_test": eig_result,
        "pairwise": {
            pn: {"rho": float(rho_obs[k]),
                 "p_rw": float(p_rw[pn]),
                 "rejected_rw": bool(rej_rw[pn])}
            for k, pn in enumerate(pair_names)
        },
        "n_models_full_K": int(K_valid.shape[0]),
    }
    pd.Series(summary).to_json(out_dir / "results.json")
    LOG.info("h6.done", extra={"eig_p": eig_result["p_value"],
                               "T_obs": eig_result["T_obs"]})
    return summary


if __name__ == "__main__":               # pragma: no cover
    run()
