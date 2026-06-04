"""
mrem_k2_diag.py

Reconstruct the K=2 fit from saved coefficients and run the three theory-claim
diagnostics on it: counterfactual prediction divergence, cross-repo class share
stability, within-actor split-half consistency.

Usage:
  python mrem_k2_diag.py [out_dir] [spec_version]
    spec_version in {v1, v2, v3}; defaults to whatever mrem_oss.py currently has.
"""

from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import mrem_core as mc
import mrem_oss as mo

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "py_outputs_mrem"
SPEC = sys.argv[2] if len(sys.argv) > 2 else None  # v1 / v2 / v3 / None=current

# Override predictor specs based on which version's CSVs we're loading
if SPEC == "v1":
    mo.INIT_PREDICTORS_BASE = [
        "s02_dev_degree_halflife7d",
        "s16_inter_event_time_sec",
        "tenure_nonentrant",
        "s19_repo_familiarity_halflife7d",
        "s21_cross_project_events_halflife7d",
        "s17_hour_sin", "s17_hour_cos",
        "s17_dow_sin", "s17_dow_cos",
        "new_entrant",
    ]
    mo.INIT_LOG1P = [
        "s02_dev_degree_halflife7d",
        "s16_inter_event_time_sec",
        "s19_repo_familiarity_halflife7d",
        "s21_cross_project_events_halflife7d",
    ]
elif SPEC == "v2":
    mo.INIT_PREDICTORS_BASE = [
        "s02_dev_degree_halflife7d",
        "s16_inter_event_time_sec",
        "tenure_nonentrant",
        "s19_repo_familiarity_halflife7d",
        "s21_cross_project_events_halflife7d",
        "dev_global_events_before",
        "is_off_hours",
        "same_day_return",
        "s17_dow_sin", "s17_dow_cos",
    ]
    mo.INIT_LOG1P = [
        "s02_dev_degree_halflife7d",
        "s16_inter_event_time_sec",
        "s19_repo_familiarity_halflife7d",
        "s21_cross_project_events_halflife7d",
        "dev_global_events_before",
    ]
# v3 = whatever mrem_oss.py currently has, no override


def load_k2_fit(out_dir: str, choice: mc.CondLogitData, init: mc.CondLogitData) -> mc.MREMFit:
    """Load saved K=2 betas/alphas/pi and reconstruct an MREMFit (with E-step)."""
    bdf = pd.read_csv(f"{out_dir}/K2_choice_coefficients.csv", index_col=0)
    adf = pd.read_csv(f"{out_dir}/K2_init_coefficients.csv", index_col=0)
    sdf = pd.read_csv(f"{out_dir}/K2_class_shares.csv")
    # Align by predictor names from current data prep
    # (Order in CSV should match the prep's predictor order)
    betas = bdf.values.astype(float)
    alphas = adf.values.astype(float)
    # Sanity-check shapes
    if betas.shape[0] != choice.P:
        raise RuntimeError(f"choice predictor count mismatch: csv={betas.shape[0]} vs current={choice.P}")
    if alphas.shape[0] != init.P:
        raise RuntimeError(f"init predictor count mismatch: csv={alphas.shape[0]} vs current={init.P}")
    pi = sdf["share"].values.astype(float)
    # Run E-step to get responsibilities
    resp, ll_dev, obs_ll = mc.e_step(choice, init, betas, alphas, pi)
    return mc.MREMFit(
        K=2, pi=pi, betas=betas, alphas=alphas,
        responsibilities=resp, ll_dev=ll_dev, obs_loglik=obs_ll,
        converged=True, n_iter=0, trace=[obs_ll], best_start=0,
        choice_predictors=choice.predictor_names,
        init_predictors=init.predictor_names,
    )


def main():
    print(f"Loading data and reconstructing K=2 fit from {OUT_DIR}/ ...")
    choice_df = pq.read_table(mo.CHOICE_PATH).to_pandas()
    events_df = pq.read_table(mo.EVENTS_PATH).to_pandas()
    choice_df = mo.respec_choice(choice_df)
    events_df = mo.respec_events(events_df)
    common_devs = sorted(set(choice_df["developer"]) & set(events_df["developer"]))
    choice, choice_dat = mo.build_choice_data(choice_df, common_devs, common_devs)
    init, init_dat = mo.build_init_data(events_df, common_devs, common_devs)

    fit2 = load_k2_fit(OUT_DIR, choice, init)
    print(f"K=2 fit loaded. logLik = {fit2.obs_loglik:.2f}, "
          f"avg max-posterior = {fit2.responsibilities.max(axis=1).mean():.3f}")
    print(f"class shares: {np.round(fit2.pi, 3).tolist()}")

    print("\n--- CLAIM 1: counterfactual prediction divergence ---")
    cf = mo.counterfactual_divergence(choice, fit2)
    if cf:
        print(f"argmax-disagree: {cf['pct_disagree']:.1f}%  (over {cf['n_valid']} sampled choice sets)")
        print(f"mean JS divergence: {cf['mean_js']:.3f}  (max log K = {cf['log_K']:.2f})")
        if cf['pct_disagree'] < 10:
            print("WARNING: Claim 1 is empirically thin.")
        elif cf['pct_disagree'] < 30:
            print("CAUTION: Claim 1 defensible but not strong.")
        else:
            print("OK: Claim 1 has empirical traction.")

    print("\n--- STABILITY: cross-repo class share ---")
    rs = mo.cross_repo_shares(fit2, init_dat, common_devs)
    if not rs.empty:
        share_cols = [c for c in rs.columns if c.startswith("share_class_")]
        for c in share_cols:
            v = rs[c]
            print(f"{c}: mean={v.mean():.3f}, sd={v.std():.3f}, "
                  f"min={v.min():.3f}, max={v.max():.3f}")
        max_sd = max(rs[c].std() for c in share_cols)
        print(f"Max across-repo SD: {max_sd:.3f}")

    print("\n--- STABILITY: within-actor split-half consistency ---")
    sh = mo.split_half_consistency(fit2, choice, init)
    if sh:
        print(f"agreement = {sh['agreement']:.3f} over {sh['n_valid']} devs")
        print(f"crosstab:\n{sh['crosstab']}")


if __name__ == "__main__":
    main()
