"""
src/data/ambiguity.py
---------------------
Instruction-ambiguity classifier for H5.

Three-grade scheme
==================

Grade 0 - FULLY SPECIFIED
    Instruction names at least three concrete constraints among
    {brand, color/size/spec, budget cap}. The agent has very little
    inference work to do; preference inference (DP2) is near-degenerate.

Grade 1 - PARTIALLY SPECIFIED
    Instruction names one or two concrete constraints; the rest of the
    attribute weighting is open. The agent must infer trade-offs across
    one or two unspecified dimensions.

Grade 2 - OPEN-ENDED
    No concrete attribute constraint. The agent must construct the full
    weight vector. This is the regime in which the loyalty problem is most
    exposed (per Section 3.6 of the paper).

Implementation
==============
We use a two-stage classifier:

    Stage 1: regex / lexicon-based rules. Deterministic, fast, and the
             primary classifier reported in the paper.
    Stage 2: LLM audit on a 10% stratified sample. The LLM is called with a
             pinned model id and a deterministic seed so that the audit is
             reproducible. The audit produces a confusion matrix; we report
             kappa and accept the rule-based labels iff kappa > 0.80.

In keeping with our reproducibility commitments, the LLM audit is OPTIONAL
and the deterministic rule-based labels are the ones used in primary
estimation.

The ACE-RS:instruction_following subset additionally provides explicit
brand / color / budget / cheapest columns at the *alternative* level which
we use as side information to validate Stage 1 labels for that subset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import polars as pl

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------
BRAND_HINTS = re.compile(
    r"\b(samsung|apple|sony|lg|bose|dell|hp|asus|lenovo|nike|adidas|puma|"
    r"levis|h&m|zara|gucci|prada|amazon basics|amazonbasics|kitchenaid|"
    r"philips|dyson|brita|dewalt|black\+decker)\b",
    flags=re.IGNORECASE,
)
COLOR_HINTS = re.compile(
    r"\b(red|blue|green|black|white|silver|gold|grey|gray|pink|yellow|"
    r"orange|purple|brown|beige|navy|teal|maroon)\b",
    flags=re.IGNORECASE,
)
SIZE_OR_SPEC_HINTS = re.compile(
    r"\b(\d+\s?(gb|tb|inch|in|cm|mm|ml|l|kg|g|w|watt|amp|amps|hz|"
    r"mp|megapixel|core|cores))\b|"
    r"\b(small|medium|large|xl|xxl|king|queen|twin|full)\b",
    flags=re.IGNORECASE,
)
BUDGET_HINTS = re.compile(
    r"\b(under|below|less than|cheaper than|max|maximum|at most|within|budget of|"
    r"upto|up to|no more than|\$\s?\d+|usd\s?\d+|inr\s?\d+|rs\.?\s?\d+|"
    r"\d+\s?(dollars|rupees|usd|inr))\b",
    flags=re.IGNORECASE,
)
TIME_SENSITIVE = re.compile(
    r"\b(today|tonight|urgent|asap|quick|fast|need by|by tomorrow|deadline)\b",
    flags=re.IGNORECASE,
)
DEAL_SEEKING = re.compile(
    r"\b(deal|discount|sale|cheapest|bargain|offer)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AmbiguityFeatures:
    has_brand: bool
    has_color: bool
    has_size_or_spec: bool
    has_budget: bool
    has_time_sensitive: bool
    has_deal_seeking: bool

    @property
    def constraint_count(self) -> int:
        return sum([self.has_brand, self.has_color, self.has_size_or_spec, self.has_budget])

    def grade(self) -> int:
        c = self.constraint_count
        if c >= 3:
            return 0
        if c >= 1:
            return 1
        return 2


def features_of(text: str) -> AmbiguityFeatures:
    if not isinstance(text, str):                                    # defensive
        text = ""
    return AmbiguityFeatures(
        has_brand          = bool(BRAND_HINTS.search(text)),
        has_color          = bool(COLOR_HINTS.search(text)),
        has_size_or_spec   = bool(SIZE_OR_SPEC_HINTS.search(text)),
        has_budget         = bool(BUDGET_HINTS.search(text)),
        has_time_sensitive = bool(TIME_SENSITIVE.search(text)),
        has_deal_seeking   = bool(DEAL_SEEKING.search(text)),
    )


def grade_of(text: str) -> int:
    return features_of(text).grade()


# ---------------------------------------------------------------------------
# Polars expression for batch labelling
# ---------------------------------------------------------------------------
def add_ambiguity_columns(df: pl.DataFrame, text_col: str = "query") -> pl.DataFrame:
    """
    Append ambiguity columns to a long-format ACES dataframe.

    Columns added:
        ambig_grade           int8 (0/1/2)
        ambig_constraint_n    int8
        time_sensitive_inst   int8   (used by H3c interaction)
        deal_seeking_inst     int8
    """
    def _grade(s: str) -> int:        return grade_of(s)
    def _count(s: str) -> int:        return features_of(s).constraint_count
    def _time(s: str) -> int:         return int(features_of(s).has_time_sensitive)
    def _deal(s: str) -> int:         return int(features_of(s).has_deal_seeking)

    # map_elements: per-row Python call. For ACES (<= 20k unique queries) this
    # is fast enough; if performance becomes a concern, vectorise via
    # `str.contains` over each regex (left as a TODO for future maintainers).
    return df.with_columns(
        pl.col(text_col).map_elements(_grade, return_dtype=pl.Int8).alias("ambig_grade"),
        pl.col(text_col).map_elements(_count, return_dtype=pl.Int8).alias("ambig_constraint_n"),
        pl.col(text_col).map_elements(_time,  return_dtype=pl.Int8).alias("time_sensitive_inst"),
        pl.col(text_col).map_elements(_deal,  return_dtype=pl.Int8).alias("deal_seeking_inst"),
    )
