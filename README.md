# ACES Empirical Analysis — Replication Package

**Paper.** Prasad, V., & Roy, S. (2026). *Who Chooses When AI Shops? Agentic
Market Intermediation and the Reconfiguration of Online Commerce.*
Target venue: **Information & Management** (FT50 / ABS 4* / ABDC A*),
special issue *Transformative AI in Online Markets*. Submission: 1 June 2026.

**Substrate.** ACES (Allouah, Besbes, Figueroa, Kanoria, & Kumar, 2025),
arXiv:2508.02630, MIT licence. Three public HuggingFace suites:

| Suite | URL | Sessions |
|---|---|---|
| ACE-RS | <https://huggingface.co/datasets/My-Custom-AI/ACE-RS> | ~5,900 (4 subsets) |
| ACE-BB | <https://huggingface.co/datasets/My-Custom-AI/ACE-BB> | ~9,000 (2 subsets) |
| ACE-SR | <https://huggingface.co/datasets/My-Custom-AI/ACE-SR> | ~2,000 |

This repository operationalises the empirical plan in `empirical_plan.pdf`.
It is a **theory-testing** package: ACES generates the evidence; the code here
estimates the seven hypotheses (H1–H7) that follow from the *delegated decision
actor* framework. All choices that would be normally made silently by the
analyst (variable transformations, identification assumptions, robustness
choices) are made explicit in the configuration files under `config/`.

---

## Quick start

```bash
# 1. Environment (Python 3.11)
conda env create -f environment.yml
conda activate aces

# 2. Acquire raw data from HuggingFace (idempotent; pins revisions)
python -m src.data.acquire --all

# 3. Build derived long-format files used by all hypotheses
python -m src.data.long_format --suite all

# 4. Run validation battery (16 checks; non-zero exit on failure)
python -m src.data.validate

# 5. Run all hypotheses (writes to outputs/)
python -m scripts.run_all

# 6. Or one hypothesis at a time:
python -m src.analysis.h1_price        config=config/hypotheses/H1.yaml
python -m src.analysis.h2_position     config=config/hypotheses/H2.yaml
python -m src.analysis.h3_signals      config=config/hypotheses/H3.yaml
python -m src.analysis.h4_ratings      config=config/hypotheses/H4.yaml
python -m src.analysis.h5_ambiguity    config=config/hypotheses/H5.yaml
python -m src.analysis.h6_capability   config=config/hypotheses/H6.yaml
python -m src.analysis.h7_concentration config=config/hypotheses/H7.yaml
```

## Reproducibility commitments

1. **Pinned data revisions.** `src/data/acquire.py` records every HuggingFace
   `revision` hash and writes a SHA-256 manifest of downloaded files to
   `data/raw/MANIFEST.json`. A re-run that finds the manifest hash matching
   skips download; a mismatch aborts.
2. **Single seed surface.** `seed=2026` is set in `config/default.yaml` and
   propagates to NumPy, PyTorch (if used), `xlogit` (Halton sequences),
   PyMC, and every bootstrap call. Each module re-seeds before its first
   stochastic line.
3. **Hydra config composition.** Each hypothesis composes a hypothesis-level
   YAML on top of `config/default.yaml`. The resolved config is dumped to
   `outputs/<H>/config_resolved.yaml` alongside results.
4. **Pre-registration alignment.** The list of *primary* specifications,
   *primary* test statistic, and *family-wise* multiplicity correction is
   declared in each `config/hypotheses/H*.yaml` under `preregistered:`. Any
   spec not declared `preregistered: true` is reported as *exploratory*.
5. **Software stack.** Locked versions in `environment.yml` and
   `pyproject.toml`. Estimation summary table in `outputs/META/stack.txt`.

## Repository layout

```
code/
├── README.md
├── environment.yml          # conda env (Python 3.11)
├── pyproject.toml           # PEP 621 metadata + locked deps
├── config/
│   ├── default.yaml         # base config (seed, paths, default estimator)
│   └── hypotheses/
│       ├── H1.yaml          # price discrimination
│       ├── H2.yaml          # position effects
│       ├── H3.yaml          # signal differentiation (H3a/b/c)
│       ├── H4.yaml          # rating value vs. count
│       ├── H5.yaml          # instruction ambiguity
│       ├── H6.yaml          # decomposed capability
│       └── H7.yaml          # agent-induced concentration
├── src/
│   ├── data/
│   │   ├── acquire.py       # HuggingFace download + manifest
│   │   ├── long_format.py   # wide→long transformation
│   │   ├── variables.py     # within-session derived variables
│   │   ├── ambiguity.py     # grade-0/1/2 classifier for H5
│   │   └── validate.py      # 16-check validation battery
│   ├── models/
│   │   ├── clogit.py        # conditional logit (statsmodels backend)
│   │   ├── mixed_logit.py   # mixed logit (xlogit; 1,024 Halton draws)
│   │   ├── bayesian.py      # PyMC NUTS estimator
│   │   └── benchmarks.py    # Bayesian rating benchmark for H4
│   ├── analysis/
│   │   ├── h1_price.py
│   │   ├── h2_position.py
│   │   ├── h3_signals.py
│   │   ├── h4_ratings.py
│   │   ├── h5_ambiguity.py
│   │   ├── h6_capability.py
│   │   └── h7_concentration.py
│   ├── inference/
│   │   ├── bootstrap.py     # cluster bootstrap (sessions are clusters)
│   │   ├── romano_wolf.py   # Romano–Wolf step-down FWER
│   │   ├── power.py         # ex-post power via Monte Carlo
│   │   └── spec_curve.py    # specification curve aggregation
│   └── utils/
│       ├── io.py            # parquet I/O, manifest, output paths
│       ├── logging.py       # structured logger
│       └── tex.py           # LaTeX table emission (booktabs)
├── scripts/
│   ├── run_all.py
│   └── make_appendix_tables.py
├── tests/
│   ├── test_data_schema.py
│   ├── test_long_format.py
│   ├── test_clogit.py
│   ├── test_bootstrap.py
│   └── test_romano_wolf.py
├── notebooks/
│   └── exploratory.ipynb     # exploratory only; no inferential analyses
├── data/                     # gitignored; populated by acquire.py
├── outputs/                  # one subdir per hypothesis + META/
└── logs/                     # structured run logs
```

## Pre-registration

Pre-registration will be deposited on the AEA RCT Registry before any
inferential analysis is executed on the full sample. Until that filing all
runs are confined to a 10 % held-out exploration sample defined in
`config/default.yaml::exploration_sample`. The corresponding hash is stored
in `outputs/META/exploration_hash.txt`.

## Author roles (CRediT)

- **Vishnu Prasad V** — conceptualisation, methodology, formal analysis,
  software, writing (original draft), writing (review & editing).
- **Sudipta Roy** — conceptualisation, methodology, validation, writing
  (review & editing), supervision.

## Licence

Code: MIT. Data: subject to upstream ACES MIT licence
(<https://huggingface.co/datasets/My-Custom-AI/ACE-RS>).
