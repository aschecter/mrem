# Reproduction targets for the MREM replication package.
#
# The methodological core runs with NO external data:
#   make toy        - two-class cancellation illustration (Section 4)
#   make simulate   - simulation study (Sections 5-6)
#
# The empirical studies require regenerating data from public sources first
# (see README.md, "Reproducing the empirical studies"):
#   make study2     - Study 2, GitHub OSS (Section 7)
#   make study3     - Study 3, Wikipedia WP:MED (Section 8)
#
# Override the interpreter if needed:  make toy PY=python3

PY ?= python

.PHONY: help toy simulate study2 study3 smoke clean

help:
	@echo "Self-contained (no data needed):"
	@echo "  make toy        Section 4 two-class cancellation illustration"
	@echo "  make simulate   Sections 5-6 simulation sweep"
	@echo ""
	@echo "Require regenerated data (see README.md):"
	@echo "  make study2     Section 7  (GitHub OSS)"
	@echo "  make study3     Section 8  (Wikipedia WP:MED)"

# --- Self-contained, synthetic-data entry points ---
toy:
	$(PY) illustration_toy.py

simulate:
	$(PY) mrem_simulate.py

# --- Empirical studies: each step writes intermediate artifacts the next reads ---
study2:
	$(PY) section7_oss_data.py
	$(PY) section7_phase2.py
	$(PY) section7_phase3.py
	$(PY) section7_phase4.py
	$(PY) section7_phase5.py

study3:
	$(PY) section8_phase1_acquire.py
	$(PY) section8_phase2_build.py
	$(PY) section8_phase3_fit.py
	$(PY) section8_phase4_recovery.py
	$(PY) section8_phase5_inference.py

# Smoke test of the fitting pipeline on a small data subset (needs Study 2 parquet data).
smoke:
	$(PY) _smoke.py

clean:
	rm -rf __pycache__ *.pyc
