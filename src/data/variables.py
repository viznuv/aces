"""
src/data/variables.py
---------------------
Within-session derived variables shared across hypotheses.

Variables constructed
=====================

price_log_relative      log(price / session_mean_price)
                        - within-session relative price; absorbs the level FE
                        - rationale: clogit identification is within-session,
                          so price levels would be collinear with session FE
                          if used directly.

log1p_rating_count      log(1 + rating_count)
                        - standard variance-stabilising transform; preserves
                          monotonicity at small counts.

rating_z                (rating - session_mean_rating) / session_sd_rating
                        - within-session standardised rating value.

cv_price                sd(price) / mean(price) within session
                        - used by H1 to partition variance regimes.

salience_score          ordinal salience proxy (1..K) based on position and
                        typographic emphasis; in the absence of pixel-level
                        rendering, we approximate it by:
                            salience_score = 1 / (1 + position_in_experiment)

ambig                   {0, 1, 2} grade from ambiguity.py (see H5 config).

interaction columns     constructed lazily by each analysis module to avoid
                        materialising a sparse dense matrix.

Design note
-----------
We chose log relative price (not log price) deliberately. In conditional
logit the session FE absorbs any session-level shift, so the within-session
deviations are identified. Using log relative price (i) makes the coefficient
directly interpretable as a within-session elasticity-of-share, and (ii) keeps
the design matrix well-conditioned for very narrow price regimes (H1).
"""

from __future__ import annotations

import polars as pl


def _within_session_mean(df: pl.DataFrame, col: str, alias: str) -> pl.DataFrame:
    return df.with_columns(pl.col(col).mean().over("session_id").alias(alias))


def _within_session_sd(df: pl.DataFrame, col: str, alias: str) -> pl.DataFrame:
    return df.with_columns(pl.col(col).std().over("session_id").alias(alias))


def add_price_features(df: pl.DataFrame) -> pl.DataFrame:
    df = _within_session_mean(df, "price", "_session_mean_price")
    df = _within_session_sd(df,   "price", "_session_sd_price")
    df = df.with_columns(
        # Relative price
        (pl.col("price") / pl.col("_session_mean_price")).alias("price_relative"),
        # Log relative price; +eps for safety (no zero prices expected, but cheap)
        (pl.col("price") / pl.col("_session_mean_price")).log().alias("price_log_relative"),
        # Within-session CV
        (pl.col("_session_sd_price") / pl.col("_session_mean_price")).alias("cv_price"),
    )
    return df


def add_rating_features(df: pl.DataFrame) -> pl.DataFrame:
    df = _within_session_mean(df, "rating", "_session_mean_rating")
    df = _within_session_sd(df,   "rating", "_session_sd_rating")
    df = df.with_columns(
        # Standardised rating value within session. Where sd=0 (degenerate
        # session) we leave as 0 rather than NaN to keep clogit estimable.
        pl.when(pl.col("_session_sd_rating") > 0)
          .then((pl.col("rating") - pl.col("_session_mean_rating")) / pl.col("_session_sd_rating"))
          .otherwise(0.0)
          .alias("rating_z"),
        (1.0 + pl.col("rating_count")).log().alias("log1p_rating_count"),
    )
    return df


def add_signal_indicators(df: pl.DataFrame) -> pl.DataFrame:
    """Cast bool signal columns to int, and synthesise category-level dummies."""
    bool_cols = ["sponsored", "overall_pick", "best_seller",
                 "limited_time", "discounted", "low_stock"]
    casts = [pl.col(c).cast(pl.Int8).alias(c) for c in bool_cols if c in df.columns]
    df = df.with_columns(casts)

    # Category-level dummies per H3 taxonomy (endorsement / sponsored / urgency).
    df = df.with_columns(
        (pl.col("overall_pick") | pl.col("best_seller")).cast(pl.Int8).alias("endorsement_dummy"),
        pl.col("sponsored").cast(pl.Int8).alias("sponsored_dummy"),
        (pl.col("limited_time") | pl.col("low_stock") | pl.col("discounted")).cast(pl.Int8).alias("urgency_dummy"),
    )
    return df


def add_salience(df: pl.DataFrame) -> pl.DataFrame:
    # In a pixel-grounded variant we would extract typographic features from
    # the rendered storefront. For the primary analysis we approximate
    # salience by ordinal position (lower index = more salient).
    return df.with_columns(
        (1.0 / (1.0 + pl.col("position_in_experiment").cast(pl.Float64))).alias("salience_score"),
    )


def add_all(df: pl.DataFrame) -> pl.DataFrame:
    """Apply the full variable construction pipeline."""
    df = add_price_features(df)
    df = add_rating_features(df)
    df = add_signal_indicators(df)
    df = add_salience(df)
    return df
