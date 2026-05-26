"""
src/utils/io.py
---------------
I/O helpers: parquet read/write, output paths, manifest helpers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl


def load_long(suite: str, subset: str, processed_dir: str = "data/processed") -> pl.DataFrame:
    """Load the long-format parquet for one suite/subset."""
    p = Path(processed_dir) / suite / f"{subset}_long.parquet"
    return pl.read_parquet(p)


def load_long_pandas(suite: str, subset: str, processed_dir: str = "data/processed") -> pd.DataFrame:
    """Same, returned as pandas (statsmodels backend wants pandas)."""
    return load_long(suite, subset, processed_dir).to_pandas()


def ensure_output_dir(hypothesis: str, base: str = "outputs") -> Path:
    """Create and return outputs/<H>/ directory."""
    p = Path(base) / hypothesis
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_resolved_config(cfg, output_dir: Path) -> None:
    """Dump the Hydra-resolved config alongside results for provenance."""
    from omegaconf import OmegaConf
    (output_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))


def load_hypothesis_config(config_path: str):
    """Load hypothesis YAML merged with base config (replaces Hydra defaults)."""
    from omegaconf import OmegaConf
    hyp = OmegaConf.load(config_path)
    if "defaults" in hyp:
        OmegaConf.set_struct(hyp, False)
        del hyp["defaults"]
    base = OmegaConf.load("config/default.yaml")
    return OmegaConf.merge(base, hyp)
