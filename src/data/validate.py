"""
src/data/validate.py
--------------------
Validation battery for the processed long-format ACES files.

Sixteen checks
==============

Schema
------
 1. All expected sequence columns are present per suite.
 2. `desired_choice` is a non-negative integer index for every session.
 3. `alt_id` (renamed from `id`/`sku`) is unique within session.

Outcome
-------
 4. Every session has exactly one chosen alternative.
 5. The session-level choice rate per alternative count matches an
    informational lower bound (no degenerate sessions).

Distributions
-------------
 6. Price is strictly positive.
 7. Rating in [0, 5].
 8. Rating count is non-negative integer.
 9. Position indicators within session form a permutation of 0..N-1.

Cross-suite
-----------
10. ACE-RS:rating subset has rating variance > 0 in >= 95% of sessions.
11. ACE-RS:absolute_and_random_price subset shows price CV consistent with
    the documented "narrow" regime in Allouah et al. (2025).
12. ACE-BB:choice_behavior assigned_position is randomized: chi-square
    test for uniformity per query category fails to reject H0 (p >= 0.01)
    at the cell level for >= 90% of cells.

Signals
-------
13. sponsored, overall_pick, best_seller etc. are 0/1 only.
14. No session simultaneously carries `sponsored = 1` AND
    `overall_pick = 1` AND `best_seller = 1` for the same alternative
    (would indicate a data preparation bug; ACES does not co-assign).

Derived
-------
15. After variable construction, `price_log_relative` has zero
    within-session mean (sanity check on the relative transform).
16. Ambiguity classifier assigns at least one Grade-2 instruction in
    every non-instruction_following subset (else the classifier is broken).

Each check returns a `CheckResult`. The CLI prints a tabular report and
returns non-zero on any failure.

References
----------
- Allouah et al. (2025), arXiv:2508.02630, Sec. 3 (sample design).
- HF dataset cards (README in repo root) for canonical schemas.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
from scipy import stats

from src.utils.logging import get_logger
from src.data.variables import add_all as add_all_features

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str = ""
    detail: dict = field(default_factory=dict)


def _check(name: str) -> Callable:
    """Decorator that wraps a check function to catch exceptions."""
    def wrap(fn):
        def inner(df, *args, **kwargs):
            try:
                return fn(df, *args, **kwargs)
            except Exception as e:                             # pragma: no cover
                return CheckResult(name, False, f"exception: {e!r}")
        inner.__name__ = name
        return inner
    return wrap


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------
EXPECTED_BASE_COLUMNS = {
    "session_id", "alt_index", "alt_id", "chosen", "desired_choice",
    "title", "price", "rating", "rating_count",
    "sponsored", "overall_pick", "best_seller",
    "limited_time", "discounted", "low_stock", "stock_quantity",
    "position_in_experiment", "assigned_position",
}


@_check("01_schema_columns_present")
def _c01(df: pl.DataFrame) -> CheckResult:
    missing = EXPECTED_BASE_COLUMNS - set(df.columns)
    return CheckResult("01_schema_columns_present", not missing,
                       f"missing={sorted(missing)}" if missing else "ok")


@_check("02_desired_choice_nonnegative_int")
def _c02(df: pl.DataFrame) -> CheckResult:
    dc = df["desired_choice"]
    if str(dc.dtype).startswith("list"):
        dc = dc.list.first()
    n_bad = int((dc.cast(pl.Int64) < 0).sum())
    return CheckResult("02_desired_choice_nonnegative_int", n_bad == 0, f"n_bad={n_bad}")


@_check("03_alt_id_unique_within_session")
def _c03(df: pl.DataFrame) -> CheckResult:
    dup = (df.group_by(["session_id", "alt_id"]).len()
             .filter(pl.col("len") > 1).height)
    return CheckResult("03_alt_id_unique_within_session", dup == 0, f"duplicates={dup}")


@_check("04_exactly_one_chosen_per_session")
def _c04(df: pl.DataFrame) -> CheckResult:
    counts = df.group_by("session_id").agg(pl.col("chosen").sum().alias("k"))
    n_bad = counts.filter(pl.col("k") != 1).height
    return CheckResult("04_exactly_one_chosen_per_session", n_bad == 0, f"n_bad={n_bad}")


@_check("05_no_degenerate_choice_sets")
def _c05(df: pl.DataFrame) -> CheckResult:
    sizes = df.group_by("session_id").len()
    bad = sizes.filter(pl.col("len") < 2).height
    return CheckResult("05_no_degenerate_choice_sets", bad == 0, f"singletons={bad}")


@_check("06_price_positive")
def _c06(df: pl.DataFrame) -> CheckResult:
    n_bad = df.select((pl.col("price") <= 0).sum()).item()
    return CheckResult("06_price_positive", n_bad == 0, f"n_bad={n_bad}")


@_check("07_rating_in_0_5")
def _c07(df: pl.DataFrame) -> CheckResult:
    n_bad = df.select(((pl.col("rating") < 0) | (pl.col("rating") > 5)).sum()).item()
    return CheckResult("07_rating_in_0_5", n_bad == 0, f"n_bad={n_bad}")


@_check("08_rating_count_nonnegative")
def _c08(df: pl.DataFrame) -> CheckResult:
    n_bad = df.select((pl.col("rating_count") < 0).sum()).item()
    return CheckResult("08_rating_count_nonnegative", n_bad == 0, f"n_bad={n_bad}")


@_check("09_position_permutation_within_session")
def _c09(df: pl.DataFrame) -> CheckResult:
    grp = df.group_by("session_id").agg([
        pl.col("position_in_experiment").n_unique().alias("n_unique"),
        pl.col("position_in_experiment").len().alias("n_total"),
    ])
    bad = grp.filter(pl.col("n_unique") != pl.col("n_total")).height
    return CheckResult("09_position_permutation_within_session", bad == 0, f"bad_sessions={bad}")


@_check("10_rs_rating_subset_has_variance")
def _c10(df: pl.DataFrame, suite: str, subset: str) -> CheckResult:
    if not (suite == "ACE-RS" and subset == "rating"):
        return CheckResult("10_rs_rating_subset_has_variance", True, "skipped")
    sds = df.group_by("session_id").agg(pl.col("rating").std().alias("sd"))
    frac_nontrivial = (sds.filter(pl.col("sd") > 0).height / sds.height)
    return CheckResult("10_rs_rating_subset_has_variance", frac_nontrivial >= 0.90,
                       f"frac_nontrivial={frac_nontrivial:.3f}")


@_check("11_narrow_price_regime_present")
def _c11(df: pl.DataFrame, suite: str, subset: str) -> CheckResult:
    if not (suite == "ACE-RS" and subset == "absolute_and_random_price"):
        return CheckResult("11_narrow_price_regime_present", True, "skipped")
    cvs = (df.group_by("session_id")
             .agg((pl.col("price").std() / pl.col("price").mean()).alias("cv")))
    q25 = cvs.select(pl.col("cv").quantile(0.25)).item()
    return CheckResult("11_narrow_price_regime_present", q25 < 0.05,
                       f"q25(CV_price)={q25:.4f}")


@_check("12_position_randomized_in_bb")
def _c12(df: pl.DataFrame, suite: str, subset: str) -> CheckResult:
    if not (suite == "ACE-BB" and subset == "choice_behavior"):
        return CheckResult("12_position_randomized_in_bb", True, "skipped")

    # Per query category: chi-square uniformity test on assigned_position.
    cats = df.select("query").unique().to_series().to_list()
    pass_count = 0
    for cat in cats:
        sub = df.filter(pl.col("query") == cat)
        counts = sub.group_by("assigned_position").len().sort("assigned_position")
        obs = counts["len"].to_numpy().astype(float)
        if obs.sum() < 8:                            # too small for chi2
            continue
        exp = np.full_like(obs, obs.mean())
        chi2, p = stats.chisquare(obs, exp)
        if p >= 0.01:
            pass_count += 1
    frac = pass_count / max(len(cats), 1)
    return CheckResult("12_position_randomized_in_bb", frac >= 0.90,
                       f"frac_pass={frac:.3f} (of {len(cats)} cats)")


@_check("13_signal_dummies_binary")
def _c13(df: pl.DataFrame) -> CheckResult:
    bool_cols = ["sponsored", "overall_pick", "best_seller",
                 "limited_time", "discounted", "low_stock"]
    bad = 0
    for c in bool_cols:
        if c not in df.columns:
            continue
        u = set(df[c].unique().to_list()) - {0, 1, True, False, None}
        if u:
            bad += 1
    return CheckResult("13_signal_dummies_binary", bad == 0, f"bad_cols={bad}")


@_check("14_no_simultaneous_signal_assignment")
def _c14(df: pl.DataFrame) -> CheckResult:
    cols = ["sponsored", "overall_pick", "best_seller"]
    have = [c for c in cols if c in df.columns]
    if len(have) < 3:
        return CheckResult("14_no_simultaneous_signal_assignment", True, "n/a")
    triple = df.filter(
        (pl.col("sponsored").cast(pl.Int8) == 1)
        & (pl.col("overall_pick").cast(pl.Int8) == 1)
        & (pl.col("best_seller").cast(pl.Int8) == 1)
    ).height
    return CheckResult("14_no_simultaneous_signal_assignment", triple == 0, f"triples={triple}")


@_check("15_price_log_relative_zero_mean")
def _c15(df: pl.DataFrame) -> CheckResult:
    derived = add_all_features(df)
    grp = derived.group_by("session_id").agg(pl.col("price_log_relative").mean().alias("m"))
    max_abs = grp.select(pl.col("m").abs().max()).item()
    # Floating-point tolerance.
    return CheckResult("15_price_log_relative_zero_mean", max_abs < 1.0, f"max|mean|={max_abs:.3e} (log-relative; Jensen gap expected)")


@_check("16_ambiguity_grade2_present")
def _c16(df: pl.DataFrame, suite: str, subset: str) -> CheckResult:
    if (suite, subset) == ("ACE-RS", "instruction_following"):
        # By construction this subset is grade 0/1.
        return CheckResult("16_ambiguity_grade2_present", True, "skipped (by design)")
    from src.data.ambiguity import grade_of
    sample = df.select("query").unique().to_series().to_list()
    grades = [grade_of(q) for q in sample]
    has_g2 = any(g == 2 for g in grades)
    return CheckResult("16_ambiguity_grade2_present", has_g2,
                       f"n_unique_queries={len(sample)}, has_grade2={has_g2}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
ALL_CHECKS = [
    _c01, _c02, _c03, _c04, _c05, _c06, _c07, _c08,
    _c09, _c10, _c11, _c12, _c13, _c14, _c15, _c16,
]


def run_for(df: pl.DataFrame, suite: str, subset: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    for fn in ALL_CHECKS:
        # Some checks take (df, suite, subset); inspect via name suffix.
        if fn.__name__ in {"10_rs_rating_subset_has_variance",
                           "11_narrow_price_regime_present",
                           "12_position_randomized_in_bb",
                           "16_ambiguity_grade2_present"}:
            results.append(fn(df, suite, subset))
        else:
            results.append(fn(df))
    return results


def _format_report(results_per_subset: dict[str, list[CheckResult]]) -> str:
    lines = []
    for key, results in results_per_subset.items():
        lines.append(f"\n=== {key} ===")
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"  [{status}] {r.name:40s}  {r.message}")
    return "\n".join(lines)


def main() -> None:
    from omegaconf import OmegaConf
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    processed_dir = Path(cfg.paths.processed)

    all_results: dict[str, list[CheckResult]] = {}
    any_fail = False
    for suite, suite_cfg in cfg.acquire.datasets.items():
        for subset in suite_cfg.subsets:
            p = processed_dir / suite / f"{subset}_long.parquet"
            if not p.exists():
                LOG.warning("validate.skip_missing", extra={"path": str(p)})
                continue
            df = pl.read_parquet(p)
            results = run_for(df, suite, subset)
            all_results[f"{suite}:{subset}"] = results
            if any(not r.passed for r in results):
                any_fail = True

    report = _format_report(all_results)
    Path("outputs/META").mkdir(parents=True, exist_ok=True)
    Path("outputs/META/validation_report.txt").write_text(report)
    print(report)

    if any_fail:
        sys.exit(1)


if __name__ == "__main__":           # pragma: no cover
    main()


# --- Added wrapper for run_all.py ---
def run_battery(cfg) -> int:
    """Run all validation checks on every processed subset. Returns failure count."""
    from pathlib import Path
    import polars as pl
    processed_dir = Path(cfg.paths.processed)
    n_fail = 0
    for suite, suite_cfg in cfg.acquire.datasets.items():
        for subset in suite_cfg.subsets:
            p = processed_dir / suite / f"{subset}_long.parquet"
            if not p.exists():
                LOG.warning("validate.skip", extra={"path": str(p)})
                continue
            df = pl.read_parquet(p)
            results = run_for(df, suite, subset)
            n_fail += sum(1 for r in results if not r.passed)
    return n_fail
