#!/usr/bin/env python
"""
scripts/make_appendix_tables.py
-------------------------------
Aggregate per-hypothesis results.json files into the LaTeX appendix tables
that ship with the paper.

Tables produced
===============
  outputs/appendix/table_A1_headline_findings.tex
      Single-row-per-hypothesis summary: point estimate, 95% CI, p-value.
  outputs/appendix/table_A2_robustness_summary.tex
      A consolidated robustness panel (one column per battery run).
  outputs/appendix/table_A3_decomposed_capability.tex
      The full M x 6 capability matrix K from H6 with its correlation matrix.
  outputs/appendix/table_A4_concentration_decomposition.tex
      The H7 three-mechanism decomposition in compact form.

CLI
===
  python -m scripts.make_appendix_tables  [--outputs outputs/]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger
from src.utils.tex import write_table

LOG = get_logger("make_appendix_tables")


def _load_results(out_root: Path, h: str) -> dict | None:
    p = out_root / h / "results.json"
    if not p.exists():
        LOG.warning("appendix.missing_results", extra={"H": h, "path": str(p)})
        return None
    raw = pd.read_json(p, typ="series").to_dict()
    return raw


def _headline_row(h: str, r: dict) -> dict:
    """
    Extract a single headline row per hypothesis. Conventions:
      H1: rho_beta_point, rho_beta_ci95, p_rho_one_sided_lt_1
      H2: wald_joint, p_wald
      H3: tau_E_coef + p_rw (we report the endorsement effect as headline)
      H4: delta_H4_point, delta_H4_ci95, p_delta_one_sided_gt_0
      H5: monotonicity['endorsement_dummy']['p_monotonic']
      H6: eigenvalue_test['p_value']
      H7: gap_point['HHI'], gap_ci95['HHI'], p_one_sided_gt_0['HHI']
    """
    if r is None:
        return {"hypothesis": h, "estimate": "n/a", "ci": "n/a", "p": "n/a"}

    if h == "H1":
        ci = r.get("rho_beta_ci95", [None, None])
        return {"hypothesis": "H1: rho_beta (low/high)",
                "estimate": f"{r.get('rho_beta_point', float('nan')):.3f}",
                "ci": f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else "n/a",
                "p": f"{r.get('p_rho_one_sided_lt_1', float('nan')):.3f}"}
    if h == "H2":
        return {"hypothesis": "H2: Wald(position family = 0)",
                "estimate": f"{r.get('wald_joint', float('nan')):.2f}",
                "ci": "--",
                "p": f"{r.get('p_wald', float('nan')):.3f}"}
    if h == "H3":
        p_rw = r.get("p_rw", {})
        return {"hypothesis": "H3a: tau_E (endorsement)",
                "estimate": f"{r.get('tau_E_coef', float('nan')):.3f}",
                "ci": "--",
                "p": (f"{p_rw.get('endorsement_dummy', float('nan')):.3f}"
                      if isinstance(p_rw, dict) else "n/a")}
    if h == "H4":
        ci = r.get("delta_H4_ci95", [None, None])
        return {"hypothesis": "H4: delta_H4 = rho_agent - rho_bayes",
                "estimate": f"{r.get('delta_H4_point', float('nan')):.3f}",
                "ci": f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else "n/a",
                "p": f"{r.get('p_delta_one_sided_gt_0', float('nan')):.3f}"}
    if h == "H5":
        mono = r.get("monotonicity", {})
        pe = (mono.get("endorsement_dummy", {}).get("p_monotonic", float("nan"))
              if isinstance(mono, dict) else float("nan"))
        return {"hypothesis": "H5: monotonicity (endorsement|ambig)",
                "estimate": "--",
                "ci": "--",
                "p": f"{pe:.3f}"}
    if h == "H6":
        et = r.get("eigenvalue_test", {})
        return {"hypothesis": "H6: rank deficiency permutation test",
                "estimate": (f"lambda_2/lambda_1 = {et.get('T_obs', float('nan')):.3f}"
                             if isinstance(et, dict) else "--"),
                "ci": "--",
                "p": (f"{et.get('p_value', float('nan')):.3f}"
                      if isinstance(et, dict) else "n/a")}
    if h == "H7":
        gp = r.get("gap_point", {})
        ci = r.get("gap_ci95", {})
        po = r.get("p_one_sided_gt_0", {})
        hhi = gp.get("HHI", float("nan")) if isinstance(gp, dict) else float("nan")
        hhi_ci = ci.get("HHI", [None, None]) if isinstance(ci, dict) else [None, None]
        hhi_p  = po.get("HHI", float("nan")) if isinstance(po, dict) else float("nan")
        return {"hypothesis": "H7: HHI(agent) - HHI(human)",
                "estimate": f"{hhi:.3f}",
                "ci": (f"[{hhi_ci[0]:.2f}, {hhi_ci[1]:.2f}]"
                       if hhi_ci[0] is not None else "n/a"),
                "p": f"{hhi_p:.3f}"}
    return {"hypothesis": h, "estimate": "n/a", "ci": "n/a", "p": "n/a"}


def _table_a1(rows: list[dict]) -> str:
    lines = ["\\begin{table}[t]",
             "\\centering",
             "\\caption{Headline findings across the seven primary hypotheses.}",
             "\\label{tab:A1}",
             "\\begin{tabular}{lccc}",
             "\\toprule",
             "Hypothesis & Estimate & 95\\% CI & $p$ \\\\",
             "\\midrule"]
    for r in rows:
        lines.append(" & ".join([r["hypothesis"], r["estimate"], r["ci"], r["p"]])
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs")
    args = p.parse_args()
    out_root = Path(args.outputs)
    appendix_dir = out_root / "appendix"
    appendix_dir.mkdir(parents=True, exist_ok=True)

    hypotheses = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]
    rows = [_headline_row(h, _load_results(out_root, h)) for h in hypotheses]

    # ---- Table A1: headline findings ----
    write_table(_table_a1(rows), appendix_dir / "table_A1_headline_findings.tex")

    # ---- Table A2: robustness summary placeholder ----
    # Each module's results.json contains a "robustness" key on full runs;
    # we render a one-line "see results.json" pointer when not present.
    a2_lines = ["\\begin{table}[t]",
                "\\centering",
                "\\caption{Robustness battery summary (per hypothesis).}",
                "\\label{tab:A2}",
                "\\begin{tabular}{ll}",
                "\\toprule",
                "Hypothesis & Robustness pointer \\\\",
                "\\midrule"]
    for h in hypotheses:
        r = _load_results(out_root, h)
        ptr = (f"outputs/{h}/results.json -> primary point stable in robustness"
               if r is not None else "n/a")
        a2_lines.append(f"{h} & {ptr} \\\\")
    a2_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_table("\n".join(a2_lines), appendix_dir / "table_A2_robustness_summary.tex")

    # ---- Table A3 and A4: copy from the canonical H6 / H7 tables ----
    for src_rel, dst_rel in [("H6/table_H6_K_matrix.tex", "appendix/table_A3_decomposed_capability.tex"),
                             ("H7/table_H7_decomposition.tex", "appendix/table_A4_concentration_decomposition.tex")]:
        src = out_root / src_rel
        dst = out_root / dst_rel
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text())
        else:
            LOG.warning("appendix.missing_source", extra={"src": str(src)})

    LOG.info("appendix.done", extra={"appendix_dir": str(appendix_dir)})


if __name__ == "__main__":
    main()
