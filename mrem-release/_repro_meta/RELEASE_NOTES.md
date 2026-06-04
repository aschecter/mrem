# Release v1.0 — MREM replication package

Replication code for *"A Mixture Relational Event Model for Latent Behavioral
Types in Sequential Trace Data."*

## Overview

The Mixture Relational Event Model (MREM) addresses *population-average mechanism
bias*: when latent subpopulations follow different, possibly opposing,
history-dependent decision rules, a pooled relational event model can recover a
population-composition summary that does not match the behavioral mechanism
invoked by theory. The MREM jointly estimates class-conditional initiation and
choice parameters together with latent actor membership via an EM algorithm.

## What's included

- The MREM estimator and simulation machinery (Python).
- The controlled simulation study (Sections 5–6).
- Two empirical study pipelines: GitHub developer activity (Section 7) and
  WikiProject Medicine editor activity (Section 8).
- Diagnostics, robustness checks, and a multilevel-REM comparison.
- An independent R re-implementation and model-free validation checks.
- A getting-started vignette and a self-contained Section 4 illustration.

## What's not included

- **Data.** The traces are multiple GB and keyed to public-platform usernames,
  so they are regenerated from public sources rather than redistributed. See the
  README for acquisition instructions.

## Reproducibility

The methodological core runs with no external data:

```bash
pip install -r requirements.txt
python illustration_toy.py        # Section 4 cancellation illustration
python mrem_simulate.py           # Sections 5-6 simulation sweep
python vignettes/getting_started.py
```

These entry points were verified in a clean Python 3.13.9 virtual environment
built from `requirements.txt`. The empirical studies are reproduced by first
regenerating their inputs from the public sources documented in the README.

## Requirements

- Python 3.13.9 (`requirements.txt`; notebooks use `requirements-notebooks.txt`).
- R 4.3+ for the validation scripts (`install_R_packages.R`). The R pipeline was
  not re-executed during packaging.

## License

MIT (code). Any separately released data would be CC-BY 4.0.

## Before you make this public

- Confirm the author list, ORCIDs, year, venue, and DOI in `CITATION.cff`.
- Complete the funding/acknowledgments section and verify any federal-funding
  rights language with your grants office.
- Update the citation status in `README.md` once the paper is accepted.
