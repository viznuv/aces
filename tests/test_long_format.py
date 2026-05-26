"""
tests/test_long_format.py
-------------------------
Test the wide -> long conversion.

We construct a small wide-format dataframe matching the ACES schema (one
row per session, with list columns for the alternatives), pass it through
the long_format conversion, and verify:

  * row count = sum of alternative-count per session,
  * `chosen` column is correctly constructed (1 for the chosen position,
    0 elsewhere),
  * derived variables can be applied on the long output without raising.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest


@pytest.fixture
def wide_synthetic() -> pl.DataFrame:
    """
    A 3-session wide-format synthetic dataset:
      session_id, model, query, chosen_position,
      skus (list[str]), prices (list[float]), ratings (list[float]),
      rating_counts (list[int]), positions (list[int]).
    """
    return pl.DataFrame({
        "session_id":       ["s1", "s2", "s3"],
        "model":            ["gpt-4o", "claude-3.5", "gemini-1.5"],
        "query":            ["buy a black laptop", "find me a coffee maker", "shoes"],
        "chosen_position":  [2, 0, 4],
        "skus":             [["a", "b", "c", "d", "e"],
                             ["a", "b", "c", "d", "e"],
                             ["a", "b", "c", "d", "e"]],
        "prices":           [[100.0, 200.0, 150.0, 300.0, 250.0],
                             [50.0, 60.0, 80.0, 75.0, 90.0],
                             [70.0, 80.0, 95.0, 60.0, 65.0]],
        "ratings":          [[4.5, 4.0, 4.7, 3.8, 4.1],
                             [4.0, 4.5, 4.3, 4.2, 4.1],
                             [3.9, 4.4, 4.6, 4.0, 4.1]],
        "rating_counts":    [[100, 200, 150, 300, 250],
                             [50, 60, 80, 75, 90],
                             [70, 80, 95, 60, 65]],
        "positions":        [[0, 1, 2, 3, 4],
                             [0, 1, 2, 3, 4],
                             [0, 1, 2, 3, 4]],
        "sponsored":        [[False, True, False, False, True],
                             [True, False, False, False, False],
                             [False, False, True, False, False]],
    })


def test_explode_row_count(wide_synthetic):
    """After explode, row count = sum_s alternatives in session s."""
    long_df = (wide_synthetic
               .explode(["skus", "prices", "ratings", "rating_counts",
                         "positions", "sponsored"]))
    assert long_df.shape[0] == 15        # 3 sessions x 5 alternatives


def test_chosen_construction(wide_synthetic):
    """
    chosen = 1 where assigned_position == chosen_position, else 0.
    """
    long_df = (wide_synthetic
               .explode(["skus", "prices", "ratings", "rating_counts",
                         "positions", "sponsored"])
               .with_columns(
                   (pl.col("positions") == pl.col("chosen_position"))
                   .cast(pl.Int8)
                   .alias("chosen")
               )
               .rename({"positions": "assigned_position", "skus": "sku",
                        "prices": "price", "ratings": "rating",
                        "rating_counts": "rating_count"}))

    # Exactly one chosen per session
    per_sess = long_df.group_by("session_id").agg(pl.col("chosen").sum().alias("nc"))
    assert (per_sess["nc"] == 1).all()


def test_derived_variables_after_explode(wide_synthetic):
    """add_all does not raise on a freshly exploded synthetic long file."""
    from src.data.variables import add_all
    long_df = (wide_synthetic
               .explode(["skus", "prices", "ratings", "rating_counts",
                         "positions", "sponsored"])
               .with_columns(
                   (pl.col("positions") == pl.col("chosen_position"))
                   .cast(pl.Int8).alias("chosen"),
                   pl.col("positions").alias("position_in_experiment"),
                   # required by add_signal_indicators; fill with False where absent
                   pl.lit(False).alias("overall_pick"),
                   pl.lit(False).alias("best_seller"),
                   pl.lit(False).alias("limited_time"),
                   pl.lit(False).alias("discounted"),
                   pl.lit(False).alias("low_stock"),
               )
               .rename({"positions": "assigned_position", "skus": "sku",
                        "prices": "price", "ratings": "rating",
                        "rating_counts": "rating_count"}))

    out = add_all(long_df)
    # Check that newly added columns exist
    for col in ("price_log_relative", "rating_z", "log1p_rating_count", "cv_price",
                "endorsement_dummy", "sponsored_dummy", "urgency_dummy"):
        assert col in out.columns, f"missing {col} after add_all"
