#!/usr/bin/env python
"""
scripts/run_all.py
------------------
End-to-end driver for the empirical replication of "Who Chooses When AI Shops?"
on the ACES dataset trilogy (ACE-RS, ACE-BB, ACE-SR).

Sequence of operations
======================

  1. Acquire raw ACES data (HuggingFace `datasets`) and write parquet to
     data/raw/<suite>/. The HF revision IDs are pinned in config/default.yaml
     and the manifest is stored to data/raw/MANIFEST.json with SHA-256 hashes.

  2. Convert wide-format raw data to long-format (session, alternative)
     parquet files in data/processed/<suite>/.

  3. Run the 16-check validation battery (src.data.validate).
     If any blocking check fails, the pipeline aborts.

  4. Run hypotheses H1-H7 in order. Each writes:
       outputs/H<k>/results.json
       outputs/H<k>/table_H<k>.tex
       outputs/H<k>/config_resolved.yaml
       outputs/H<k>/<auxiliary figures, if any>

  5. Aggregate appendix tables (scripts/make_appendix_tables.py).

Idempotency
===========
* The acquire step is skipped if the suite is already on disk AND the
  SHA-256 of the parquet matches the manifest.
* The long-format conversion is skipped if the long parquet is newer than
  the raw parquet.
* Each hypothesis writes to its own outputs/H<k>/ directory and rewrites
  on each run; old outputs are NOT preserved (this is intentional; for
  archival, version-control outputs/ in a separate branch).

Reproducibility
===============
The master seed is set in config/default.yaml (seed: 2026). It propagates
through (a) NumPy RNGs, (b) xlogit's Halton draws, (c) PyMC's NUTS, (d)
the cluster bootstrap.

CLI
===
  python -m scripts.run_all [--skip-acquire] [--skip-validate]
                            [--only H1,H3,H6] [--config config/default.yaml]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from src.utils.logging import get_logger

LOG = get_logger("run_all")

HYPOTHESES = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]

MODULE_BY_HYPOTHESIS = {
    "H1": "src.analysis.h1_price",
    "H2": "src.analysis.h2_position",
    "H3": "src.analysis.h3_signals",
    "H4": "src.analysis.h4_ratings",
    "H5": "src.analysis.h5_ambiguity",
    "H6": "src.analysis.h6_capability",
    "H7": "src.analysis.h7_concentration",
}

CONFIG_BY_HYPOTHESIS = {
    f"H{k}": f"config/hypotheses/H{k}.yaml" for k in range(1, 8)
}


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def _acquire(cfg) -> None:
    from src.data.acquire import acquire_all
    LOG.info("stage.acquire.start")
    acquire_all(cfg)
    LOG.info("stage.acquire.done")


def _long_format(cfg) -> None:
    from src.data.long_format import long_format_all
    LOG.info("stage.long_format.start")
    long_format_all(cfg)
    LOG.info("stage.long_format.done")


def _validate(cfg) -> None:
    from src.data.validate import run_battery
    LOG.info("stage.validate.start")
    n_fail = run_battery(cfg)
    if n_fail > 0:
        LOG.error("stage.validate.failed", extra={"n_failures": n_fail})
        raise SystemExit(f"Validation failed with {n_fail} failures.")
    LOG.info("stage.validate.done")


def _run_hypothesis(h: str) -> dict:
    """Invoke the per-hypothesis analysis module and return its summary."""
    LOG.info("stage.hypothesis.start", extra={"H": h})
    mod = importlib.import_module(MODULE_BY_HYPOTHESIS[h])
    cfg_path = CONFIG_BY_HYPOTHESIS[h]
    t0 = time.time()
    result = mod.run(cfg_path)
    elapsed = time.time() - t0
    LOG.info("stage.hypothesis.done",
             extra={"H": h, "elapsed_seconds": round(elapsed, 1)})
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Run the full ACES replication pipeline.")
    p.add_argument("--config", default="config/default.yaml",
                   help="Default config (overridable per-hypothesis).")
    p.add_argument("--skip-acquire", action="store_true",
                   help="Skip the HuggingFace download stage.")
    p.add_argument("--skip-validate", action="store_true",
                   help="Skip the 16-check validation battery.")
    p.add_argument("--only", default=",".join(HYPOTHESES),
                   help="Comma-separated subset of hypotheses to run (e.g. H1,H3,H7).")
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    LOG.info("pipeline.start", extra={"config": args.config, "seed": cfg.seed})

    if not args.skip_acquire:
        _acquire(cfg)
        _long_format(cfg)
    if not args.skip_validate:
        _validate(cfg)

    to_run = [h.strip() for h in args.only.split(",") if h.strip()]
    summaries = {}
    for h in to_run:
        if h not in MODULE_BY_HYPOTHESIS:
            LOG.warning("pipeline.unknown_hypothesis", extra={"H": h})
            continue
        try:
            summaries[h] = _run_hypothesis(h)
        except Exception as e:                                   # pragma: no cover
            LOG.exception("pipeline.hypothesis_failed",
                          extra={"H": h, "error": str(e)})

    # Write a meta-summary
    out_path = Path("outputs/run_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {h: ({k: (v if isinstance(v, (int, float, str, list, dict, bool))
                  else str(v))
              for k, v in s.items()}) for h, s in summaries.items()},
        indent=2, default=str))
    LOG.info("pipeline.done", extra={"n_hypotheses": len(summaries),
                                     "summary_path": str(out_path)})


if __name__ == "__main__":
    sys.exit(main())
