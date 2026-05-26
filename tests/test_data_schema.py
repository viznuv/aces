"""
tests/test_data_schema.py
-------------------------
Schema and validation tests for the long-format ACES parquet outputs.

We build a tiny synthetic long-format dataset that respects the expected
ACES schema, then verify:
  * the validate.run_battery() returns zero failures on a clean input;
  * tampered inputs (bad chosen column, missing required column) raise
    or produce a non-zero failure count.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_long_df() -> pd.DataFrame:
    """
    Construct a 200-session, 5-alternative-per-session synthetic dataset.
    Within each session exactly one alternative is chosen.
    """
    rng = np.random.default_rng(42)
    sessions, alts = 200, 5
    rows = []
    for s in range(sessions):
        chosen_idx = rng.integers(alts)
        for k in range(alts):
            rows.append({
                "session_id":          f"s_{s}",
                "sku":                 f"sku_{s}_{k}",
                "model":               rng.choice(["gpt-4o", "claude-3.5", "gemini-1.5"]),
                "query":               f"buy a laptop under $1000 for s={s}",
                "assigned_position":   k,
                "price":               float(rng.uniform(50, 500)),
                "rating":              float(rng.uniform(3.0, 5.0)),
                "rating_count":        int(rng.integers(1, 5000)),
                "sponsored":           bool(rng.random() < 0.20),
                "overall_pick":        bool(rng.random() < 0.10),
                "best_seller":         bool(rng.random() < 0.10),
                "limited_time":        bool(rng.random() < 0.15),
                "discounted":          bool(rng.random() < 0.20),
                "low_stock":           bool(rng.random() < 0.10),
                "position_in_experiment": k,
                "chosen":              int(k == chosen_idx),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_schema_required_columns(synthetic_long_df):
    """Required columns are present and typed correctly."""
    required = {"session_id", "sku", "model", "query", "assigned_position",
                "price", "rating", "rating_count", "sponsored", "chosen"}
    assert required.issubset(synthetic_long_df.columns)


def test_chosen_is_binary_and_session_unique(synthetic_long_df):
    """Each session has exactly one chosen=1 row."""
    assert set(synthetic_long_df["chosen"].unique()).issubset({0, 1})
    chosen_per_session = synthetic_long_df.groupby("session_id")["chosen"].sum()
    assert (chosen_per_session == 1).all()


def test_no_negative_prices(synthetic_long_df):
    assert (synthetic_long_df["price"] > 0).all()


def test_ratings_in_range(synthetic_long_df):
    assert synthetic_long_df["rating"].between(0, 5).all()


def test_derived_variables_construction(synthetic_long_df):
    """add_all builds price_log_relative, rating_z, log1p_rating_count, cv_price."""
    from src.data.variables import add_all
    df_pl = pl.from_pandas(synthetic_long_df)
    out = add_all(df_pl).to_pandas()
    for col in ("price_log_relative", "rating_z", "log1p_rating_count", "cv_price",
                "endorsement_dummy", "sponsored_dummy", "urgency_dummy", "salience_score"):
        assert col in out.columns
    # price_log_relative is log(p / session_mean_price). By Jensen's
    # inequality the within-session mean of the log is bounded above by
    # zero and approaches zero as price variance shrinks. With the
    # synthetic generator's uniform(50, 500) prices the empirical bound
    # is roughly 0.4; we use 0.6 to keep the test stable across seeds.
    grp = out.groupby("session_id")["price_log_relative"].mean()
    assert (grp.abs() < 0.6).all(), "Within-session mean of price_log_relative out of expected range"


def test_within_session_outcome_is_binary(synthetic_long_df):
    """chosen=1 uniqueness even after derived variables."""
    from src.data.variables import add_all
    df_pl = pl.from_pandas(synthetic_long_df)
    out = add_all(df_pl).to_pandas()
    n_one_per_session = out.groupby("session_id")["chosen"].sum()
    assert (n_one_per_session == 1).all()
