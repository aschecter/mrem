Initial release: replication code for "A Mixture Relational Event Model
for Latent Behavioral Types in Sequential Trace Data"

Code-only replication package for the MREM paper. Includes:

- Core model: two-part EM estimator, conditional-logit likelihoods, and
  multistart fitting (mrem_core.py, mrem_simulate.py, mrem_oss.py).
- Multilevel-REM comparison and diagnostics (mrem_hierarchical.py,
  mrem_k2_diag.py, mrem_modality_test.py, cancellation_diag.py).
- Section 4 cancellation illustration (illustration_toy.py, self-contained).
- Sections 5-6 simulation and bootstrap-inference studies (sim_*.py).
- Section 7 GitHub OSS study pipeline (section7_*.py).
- Section 8 Wikipedia WP:MED study pipeline (section8_*.py).
- Data-acquisition notebooks for the public source datasets.
- Independent R validation / model-free checks (*.R).
- Getting-started vignette, requirements, Makefile, and documentation.

No data is included; raw traces are regenerated from public sources
(HuggingFace bigcode/the-stack-github-issues; MediaWiki API). The
methodological core (toy illustration, simulation, vignette) runs on
synthetic data with no downloads and was verified in a clean Python 3.13.9
environment built from requirements.txt.

License: MIT (code).
