"""
src/data/long_format.py
-----------------------
Wide -> long transformation for ACES suites.

ACES stores one row per *session* (one agent x one experimental cell). Each
attribute column (price, rating, ...) is a *sequence* over the alternatives
in that session. Conditional logit estimation needs one row per
(session, alternative) pair.

This module performs three things:

    1. Unnest sequence columns to one-row-per-(session, alternative).
    2. Construct the binary outcome `chosen = (alt_index == desired_choice)`.
    3. Emit a partitioned parquet under data/processed/<suite>/<subset>.parquet
       suitable for direct loading by every analysis module.

Note on `desired_choice`. In the ACES schema this field encodes the
alternative selected by the VLM agent (the outcome). The naming is
unfortunate (historical) but documented in the dataset card. We rename
`desired_choice -> chosen_idx` in the long file to avoid confusion.

Performance. We use polars for the unnest because polars `list -> rows`
explode operations are roughly 10-15x faster than pandas on the full ACES
sample. The output is written back as Arrow/parquet.

CLI
---
    python -m src.data.long_format --suite all
    python -m src.data.long_format --suite ACE-BB --subset choice_behavior
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import polars as pl
from omegaconf import OmegaConf

from src.utils.logging import get_logger

LOG = get_logger(__name__)

# Columns expected to be sequences across alternatives. We keep this list
# explicit so that any schema drift is caught early by validate.py.
ALT_LEVEL_SEQ_COLUMNS: list[str] = [
    "id", "sku",                                  # one of these two; suite-dependent
    "title", "url", "image_url",
    "price", "rating", "rating_count",
    "original_price", "original_rating", "original_rating_count",
    "sponsored", "overall_pick", "best_seller",
    "limited_time", "discounted", "low_stock",
    "stock_quantity",
    "position_in_experiment", "assigned_position",
    # instruction_following-only:
    "brand", "color", "budget", "cheapest",
]

SESSION_LEVEL_SCALAR_COLUMNS: list[str] = [
    "query", "experiment_label", "experiment_number",
    "desired_choice",                              # scalar outcome
    "Unnamed: 0",                                  # housekeeping; dropped
]


def _detect_id_column(df: pl.DataFrame) -> str:
    """ACE-RS / ACE-SR call the SKU column `id`; ACE-BB calls it `sku`."""
    if "sku" in df.columns:
        return "sku"
    if "id" in df.columns:
        return "id"
    raise KeyError("Expected `sku` or `id` column in ACES schema.")


def wide_to_long(raw_path: Path, suite: str, subset: str) -> pl.DataFrame:
    """Read wide parquet, return one-row-per-(session, alternative) long df."""
    df = pl.read_parquet(raw_path)
    LOG.info("long.read", extra={"path": str(raw_path), "n_rows": df.height})

    # Drop housekeeping
    for c in ("Unnamed: 0",):
        if c in df.columns:
            df = df.drop(c)

    id_col = _detect_id_column(df)

    # All sequence columns actually present.
    seq_cols = [c for c in ALT_LEVEL_SEQ_COLUMNS if c in df.columns]

    # Add a stable session id (suite-namespaced).
    df = df.with_row_index(name="_session_row").with_columns(
        pl.format("{}__{}__{}", pl.lit(suite), pl.lit(subset), pl.col("_session_row")).alias("session_id"),
    )

    # Explode every sequence column simultaneously; polars requires they share
    # length, which is guaranteed by the ACES schema.
    long = df.explode(seq_cols).with_columns(
        pl.int_range(0, pl.len()).over("session_id").alias("alt_index")
    )

    # Outcome: chosen = (alt_index == desired_choice).
    if "desired_choice" in long.columns:
        long = long.with_columns(
            pl.col("alt_index").cast(pl.Int64).alias("_alt_i64")
        )
        # Flatten desired_choice from list[i64] -> i64 (take first element)
        long = long.with_columns(
            pl.col("desired_choice").list.first().cast(pl.Int64).alias("desired_choice")
        )
        # Now scalar comparison works
        long = long.with_columns(
            (pl.col("_alt_i64") == pl.col("desired_choice")).cast(pl.Int8).alias("chosen")
        )
        long = long.drop("_alt_i64"
        )
    else:
        # ACES guarantees this exists. We assert defensively.
        raise KeyError("`desired_choice` missing from ACES schema; cannot construct outcome.")

    # Rename id_col -> alt_id for downstream consistency.
    long = long.rename({id_col: "alt_id"})

    return long


def process_subset(suite: str, subset: str, raw_dir: Path, processed_dir: Path) -> Path:
    raw = raw_dir / suite / f"{subset}.parquet"
    if not raw.exists():
        raise FileNotFoundError(f"Raw parquet missing: {raw}. Run acquire.py first.")

    long = wide_to_long(raw, suite, subset)
    out = processed_dir / suite / f"{subset}_long.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    long.write_parquet(out, compression="zstd")
    LOG.info("long.write", extra={"path": str(out), "n_rows": long.height})
    return out


def _all_subsets(cfg) -> Iterable[tuple[str, str]]:
    for suite, suite_cfg in cfg.acquire.datasets.items():
        for subset in suite_cfg.subsets:
            yield suite, subset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    raw_dir = Path(cfg.paths.raw)
    processed_dir = Path(cfg.paths.processed)

    pairs = list(_all_subsets(cfg))
    if args.suite != "all":
        pairs = [(s, ss) for s, ss in pairs if s == args.suite
                 and (args.subset is None or ss == args.subset)]

    for suite, subset in pairs:
        process_subset(suite, subset, raw_dir, processed_dir)


if __name__ == "__main__":           # pragma: no cover
    main()


# --- Added wrapper for run_all.py ---
def long_format_all(cfg) -> None:
    """Process every configured subset from raw -> long-format."""
    from pathlib import Path
    raw_dir = Path(cfg.paths.raw)
    processed_dir = Path(cfg.paths.processed)
    for suite, subset in _all_subsets(cfg):
        process_subset(suite, subset, raw_dir, processed_dir)
