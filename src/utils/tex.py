"""
src/utils/tex.py
----------------
LaTeX table emission using booktabs conventions (Information & Management
style guide).

Why hand-rolled and not pandas.to_latex?
========================================
pandas.to_latex's default output is too verbose (multicolumn rules, no
booktabs) and the column-spec inference is unreliable for our regression
tables (where we want significance stars and SE on a row below the coef).
We use a tight custom emitter that produces a paper-ready snippet.

Convention
==========
* Each estimate is shown as `0.123^{***}` (coef + stars) on one row.
* SE is shown as `(0.045)` on the next row.
* Stars: * p<0.10, ** p<0.05, *** p<0.01.
* Bottom panel: N, n_groups, log-lik (where applicable), pseudo-R^2.

Caveat
------
Significance stars are reported because reviewers expect them. We
simultaneously report exact p-values in the resolved-results YAML so that
no information is lost to discretisation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def _stars(p: float) -> str:
    if np.isnan(p):     return ""
    if p < 0.01:        return "$^{***}$"
    if p < 0.05:        return "$^{**}$"
    if p < 0.10:        return "$^{*}$"
    return ""


def regression_table(
    fits: dict[str, pd.DataFrame],         # column-label -> DataFrame with coef, se, p
    coef_order: Sequence[str],             # rows
    *,
    column_labels: Sequence[str] | None = None,
    bottom_rows: dict[str, list] | None = None,
    digits: int = 3,
    caption: str = "",
    label: str = "",
) -> str:
    """
    Emit a booktabs regression table.

    Parameters
    ----------
    fits         dict mapping column label -> pd.DataFrame indexed by
                 coefficient name, with at least columns `coef`, `se`, `p`.
    coef_order   ordered list of coefficient names to include.
    column_labels (optional) ordered column labels.
    bottom_rows  dict mapping label -> list of values aligned with columns.
    """
    if column_labels is None:
        column_labels = list(fits.keys())
    n_cols = len(column_labels)
    col_spec = "l" + "c" * n_cols

    lines: list[str] = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    lines.append(" & " + " & ".join(column_labels) + " \\\\")
    lines.append("\\midrule")

    fmt = f"{{:.{digits}f}}"
    for v in coef_order:
        row_coef = [v]
        row_se = [""]
        for clab in column_labels:
            d = fits[clab]
            if v in d.index:
                c = d.loc[v, "coef"]; s = d.loc[v, "se"]; p = d.loc[v, "p"]
                row_coef.append(fmt.format(c) + _stars(p))
                row_se.append(f"({fmt.format(s)})")
            else:
                row_coef.append("")
                row_se.append("")
        lines.append(" & ".join(row_coef) + " \\\\")
        lines.append(" & ".join(row_se) + " \\\\")

    if bottom_rows:
        lines.append("\\midrule")
        for k, vals in bottom_rows.items():
            assert len(vals) == n_cols
            lines.append(" & ".join([k] + [str(x) for x in vals]) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def write_table(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
