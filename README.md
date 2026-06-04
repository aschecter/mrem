# A Mixture Relational Event Model for Latent Behavioral Types in Sequential Trace Data

Replication code for the paper *"A Mixture Relational Event Model for Latent
Behavioral Types in Sequential Trace Data."*

> **Status:** working paper / under review. Citation details (authors, year,
> venue, DOI) in `CITATION.cff` are placeholders pending acceptance — please
> update them before any public release.

## What this repository provides

This is a **code-only** replication package. It contains the Python and R source
for the Mixture Relational Event Model (MREM) and the full analysis pipeline
behind the paper: a controlled simulation study, two empirical applications
(GitHub developer activity and WikiProject Medicine editor activity), and the
diagnostics and robustness checks reported in the paper and online supplement.

The MREM addresses *population-average mechanism bias*: when latent
subpopulations follow different, possibly opposing, history-dependent decision
rules, a pooled relational event model can recover a population-composition
summary that does not correspond to the behavioral mechanism invoked by theory.
The MREM jointly estimates class-conditional initiation and choice parameters
together with latent actor membership via an EM algorithm.

No data files are included (see [Data](#data) below). The methodological core
runs on synthetic data with no downloads; the empirical studies are reproduced
by regenerating their inputs from public sources.

## Quick start

```bash
# 1. Create and activate a Python 3.13 environment
python -m venv .venv
source .venv/bin/activate            # macOS / Linux
# .venv\Scripts\activate             # Windows PowerShell

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Run the self-contained illustration (no data needed, ~30s)
python illustration_toy.py
#   or:  make toy

# 4. Walk through a minimal MREM fit
python vignettes/getting_started.py
```

The toy illustration reproduces the Section 4 cancellation example: a flat model
estimates a near-zero effect, while the MREM recovers two opposing
class-conditional mechanisms (betas near -0.8 and +0.8) and perfectly recovers
class membership (ARI = 1.0).

## Repository map

The repository is organized to mirror the paper. Python files sit at the root so
that the modules import one another directly; R scripts implement an independent
model-free / latent-class validation pipeline.

**Core model (Python)**
- `mrem_core.py` — conditional-logit likelihoods, the two-part EM estimator, multistart fitting.
- `mrem_simulate.py` — simulation data-generating process and the simulation sweep (run as a script).
- `mrem_oss.py` — builders that assemble OSS trace data into the model's choice/initiation containers.
- `mrem_hierarchical.py`, `mrem_hier_recompare.py` — multilevel (continuous random-effects) REM used for comparison.
- `mrem_k2_diag.py`, `mrem_modality_test.py`, `cancellation_diag.py` — class-separation, modality, and cancellation diagnostics.

**Section 4 — embedded illustration**
- `illustration_toy.py` — the self-contained two-class cancellation illustration (no data).
- `section4_bot_human_illustration.py`, `section4_diagnostics.py`, `section4_k2_se.py`, `section4_sensitivity.py` — the bot-vs-human pilot and its diagnostics (require regenerated data).

**Sections 5–6 — simulation study**
- `mrem_simulate.py` and `sim_bootstrap_validate.py`, `sim_bootstrap_diagnose.py`, `sim_bootstrap_D_sweep.py`, `sim_bootstrap_sweep_k3.py`, `sim_profile_compare.py` — recovery, bootstrap inference, and failure-mode studies (synthetic data).

**Section 7 — Study 2, GitHub OSS**
- `section7_oss_data.py` → `section7_phase2.py` → `section7_phase3.py` → `section7_phase4.py` → `section7_phase5.py` — assemble data, pooled baseline, MREM fit, label recovery, inference.
- `section7_robust_long_window.py`, `section7_robust_big_riskset.py` — robustness checks.

**Section 8 — Study 3, Wikipedia WP:MED**
- `section8_phase1_acquire.py` → `section8_phase2_build.py` → `section8_phase3_fit.py` → `section8_phase4_recovery.py` → `section8_phase5_inference.py` — acquire revisions, build rows, fit, recover, infer.

**Data acquisition (Jupyter notebooks)**
- `data_pull.ipynb`, `data_pull_burnin.ipynb` — pull GitHub issue/PR traces from the public HuggingFace dataset.
- `choice_set.ipynb`, `choice_set_update.ipynb`, `choice_set_update_burnin.ipynb` — construct choice sets and event histories.

**R validation pipeline**
- `01_load_and_describe.R`, `02_conditional_logit.R`, `03_latent_class_choice_model.R`, `03_two_part_em.R`, `03_two_part_em_respec.R`, `04_plots_model_free.R`, `latent_class_plots.R`, `validate_latent_classes_model_free.R` — an independent R re-implementation and model-free checks of the latent-class structure.

**Other**
- `_smoke.py` — fast end-to-end smoke test of the fitting pipeline on a small data subset (requires Study 2 data).
- `vignettes/` — getting-started walkthrough.
- `Makefile` — convenience targets (`toy`, `simulate`, `study2`, `study3`).

## Reproducing the results

### Self-contained (no data required)

| Target | Command | Reproduces |
|---|---|---|
| Toy illustration | `python illustration_toy.py` | Section 4 cancellation example |
| Simulation sweep | `python mrem_simulate.py` | Sections 5–6 recovery results |
| Bootstrap inference | `python sim_bootstrap_validate.py` | Section 6 inference validation |

### Empirical studies (regenerate data first)

The empirical inputs are not redistributed. Regenerate them from the public
sources, then run the corresponding pipeline:

- **Study 2 (GitHub).** Run `data_pull*.ipynb` and `choice_set*.ipynb` to pull
  traces from the HuggingFace dataset `bigcode/the-stack-github-issues` and build
  the choice/event parquet files, then `make study2`.
- **Study 3 (Wikipedia).** Run `section8_phase1_acquire.py` to pull the 2023
  WikiProject Medicine revision history via the public MediaWiki API (no
  credentials; deterministic sample with `SAMPLE_SEED = 42`), then `make study3`.

Exact results depend on the upstream data snapshot; the acquisition scripts use
fixed seeds for the sampling steps so the construction is deterministic given the
same source data.

## Software requirements

- **Python 3.13.9.** Core analysis: `requirements.txt`. Data-acquisition
  notebooks: `requirements-notebooks.txt` (install in a separate environment).
  `python_version.txt` records the tested interpreter.
- **R 4.3+** for the validation pipeline. Install dependencies with
  `Rscript install_R_packages.R`. Note: R was not available on the machine used
  to prepare this release, so the R scripts were not re-executed during
  packaging and R package versions are not pinned.

## Data

No data is included in this repository. The traces are large (multiple GB) and
are keyed to public-platform usernames, so they are regenerated rather than
redistributed:

- **GitHub:** the public HuggingFace dataset `bigcode/the-stack-github-issues`.
- **Wikipedia:** the public MediaWiki API (WikiProject Medicine, calendar 2023).

The acquisition scripts and notebooks document the exact queries, filters, and
sampling seeds. Should the authors later publish a packaged dataset, it would be
released under CC-BY 4.0.

## License

Code is released under the **MIT License** (see `LICENSE`). Any data released
separately by the authors would be licensed **CC-BY 4.0**.

## Citing

If you use this code, please cite the paper. See `CITATION.cff` for the
machine-readable record (citation details are placeholders pending acceptance).

## Contact

Aaron Schecter — please direct questions and issues to the corresponding author
listed on the paper, or open an issue on the repository.

## Acknowledgments

Funding and acknowledgments to be completed before public release (verify any
federal-funding rights language with your grants office).
