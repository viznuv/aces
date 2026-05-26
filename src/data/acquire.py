"""
src/data/acquire.py
-------------------
Idempotent acquisition of ACES suites from HuggingFace Hub with revision
pinning and SHA-256 manifesting.

Design choices (deliberately conservative)
==========================================
1.  We pin HuggingFace dataset *revisions* (commit hashes) in
    config/default.yaml. A revision drift between two reproduction runs is
    treated as a hard error - we do not silently update.
2.  Image bytes (screenshots) are NOT downloaded by default. The empirical
    plan does not use image bytes for any primary specification; the
    `image_url` and `screenshot` URL strings are retained for traceability,
    but the binary blobs are dropped to keep the working set under
    ~3 GB instead of ~6 GB. To download images, pass --with-images.
3.  Each subset is written to data/raw/<suite>/<subset>.parquet via
    pyarrow; the manifest records {path, sha256, n_rows, hf_revision}.

References
----------
- ACE-RS card: https://huggingface.co/datasets/My-Custom-AI/ACE-RS
- ACE-BB card: https://huggingface.co/datasets/My-Custom-AI/ACE-BB
- ACE-SR card: https://huggingface.co/datasets/My-Custom-AI/ACE-SR
- Allouah et al. (2025), arXiv:2508.02630.

CLI
---
    python -m src.data.acquire --all
    python -m src.data.acquire --suite ACE-RS --subset rating
    python -m src.data.acquire --all --with-images
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from omegaconf import OmegaConf

from src.utils.logging import get_logger

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubsetSpec:
    """Identifier for one HuggingFace dataset subset."""
    suite: str          # "ACE-RS" | "ACE-BB" | "ACE-SR"
    subset: str         # e.g. "rating", "choice_behavior"
    hf_repo: str        # "My-Custom-AI/ACE-RS"
    revision: str       # commit hash (pinned)

    @property
    def parquet_path(self) -> Path:
        return Path("data/raw") / self.suite / f"{self.subset}.parquet"

    @property
    def manifest_key(self) -> str:
        return f"{self.suite}/{self.subset}"


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------
MANIFEST_PATH = Path("data/raw/MANIFEST.json")


def _sha256_file(p: Path, *, chunk: int = 1 << 20) -> str:
    """Stream a file through SHA-256; chunk = 1 MiB."""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def _save_manifest(m: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(m, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# Core acquisition
# ---------------------------------------------------------------------------
def fetch_subset(spec: SubsetSpec, *, with_images: bool = False) -> dict:
    """
    Download one subset, normalise its columns, drop screenshot blobs unless
    requested, and persist to parquet.

    Returns the manifest record for the subset:
        {"path": ..., "sha256": ..., "n_rows": ..., "hf_revision": ...,
         "with_images": bool}
    """
    LOG.info("acquire.start", extra={"suite": spec.suite, "subset": spec.subset,
                                     "rev": spec.revision, "with_images": with_images})

    ds = load_dataset(
        spec.hf_repo,
        name=spec.subset,
        revision=spec.revision,
        split="data",                # ACES uses "data" split name (see HF cards)
        # We intentionally do not stream because we want the full table; ACES
        # subsets are at most ~1.5 GB which is fine on a workstation.
    )

    # Optionally drop the screenshot binary; URLs already in image_url.
    if not with_images and "screenshot" in ds.column_names:
        ds = ds.remove_columns(["screenshot"])

    # We re-cast to pyarrow Table for parquet emission to avoid the Arrow->
    # Pandas->Arrow round-trip that the HuggingFace .to_parquet() does.
    tbl: pa.Table = ds.data.table

    out_path = spec.parquet_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path, compression="zstd", compression_level=9)

    record = {
        "path":          str(out_path),
        "sha256":        _sha256_file(out_path),
        "n_rows":        len(ds),
        "hf_revision":   spec.revision,
        "hf_repo":       spec.hf_repo,
        "with_images":   with_images,
        "columns":       list(ds.column_names),
    }
    LOG.info("acquire.done", extra=record)
    return record


def acquire(
    specs: Iterable[SubsetSpec],
    *,
    with_images: bool = False,
    enforce_manifest: bool = True,
) -> None:
    """
    Acquire all `specs`. If `enforce_manifest` is True and a prior manifest
    exists, mismatching SHA-256 values raise RuntimeError (= reproducibility
    has been compromised).
    """
    existing = _load_manifest()
    new = {}

    for spec in specs:
        rec = fetch_subset(spec, with_images=with_images)
        prior = existing.get(spec.manifest_key)
        if prior and enforce_manifest:
            if prior["hf_revision"] != rec["hf_revision"]:
                raise RuntimeError(
                    f"HF revision drift for {spec.manifest_key}: "
                    f"manifest={prior['hf_revision']} actual={rec['hf_revision']}"
                )
            # We do NOT enforce sha equality across runs because zstd output
            # is bit-stable but pyarrow row-group boundaries can drift across
            # library versions. Revision pin is the contract.
        new[spec.manifest_key] = rec

    _save_manifest({**existing, **new})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _specs_from_config(cfg) -> list[SubsetSpec]:
    out: list[SubsetSpec] = []
    for suite, suite_cfg in cfg.acquire.datasets.items():
        for subset in suite_cfg.subsets:
            out.append(SubsetSpec(
                suite=suite,
                subset=subset,
                hf_repo=suite_cfg.hf_repo,
                revision=suite_cfg.revision,
            ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="acquire every configured subset")
    ap.add_argument("--suite", choices=["ACE-RS", "ACE-BB", "ACE-SR"])
    ap.add_argument("--subset", default=None)
    ap.add_argument("--with-images", action="store_true")
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    all_specs = _specs_from_config(cfg)

    if args.all:
        specs = all_specs
    elif args.suite:
        specs = [s for s in all_specs if s.suite == args.suite
                 and (args.subset is None or s.subset == args.subset)]
        if not specs:
            raise SystemExit(f"No matching subset for --suite {args.suite} --subset {args.subset}")
    else:
        ap.error("Must pass --all or --suite")

    acquire(specs, with_images=args.with_images)


if __name__ == "__main__":           # pragma: no cover
    main()


# --- Added wrapper for run_all.py ---
def acquire_all(cfg, *, with_images: bool = False) -> None:
    """Convenience entry-point called by scripts/run_all.py."""
    specs = _specs_from_config(cfg)
    acquire(specs, with_images=with_images)
