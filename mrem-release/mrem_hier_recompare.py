"""
Re-run only the hierarchical-vs-MREM comparison on already-saved hierarchical
per-dev coefficients, using the corrected unsupervised GMM-on-cloud test.
Avoids refitting the hierarchical model.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import mrem_oss as mo
import mrem_core as mc
import mrem_hierarchical as mh
import mrem_k2_diag as kd

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "py_outputs_mrem"


def main():
    print(f"Loading data + already-saved hierarchical per-dev coefficients from {OUT_DIR}/ ...")
    choice_df = pq.read_table(mo.CHOICE_PATH).to_pandas()
    events_df = pq.read_table(mo.EVENTS_PATH).to_pandas()
    choice_df = mo.respec_choice(choice_df)
    events_df = mo.respec_events(events_df)
    common_devs = sorted(set(choice_df["developer"]) & set(events_df["developer"]))
    choice, _ = mo.build_choice_data(choice_df, common_devs, common_devs)
    init, _ = mo.build_init_data(events_df, common_devs, common_devs)

    bdev = pd.read_csv(f"{OUT_DIR}/hier_beta_dev.csv").values
    adev = pd.read_csv(f"{OUT_DIR}/hier_alpha_dev.csv").values
    pop_df = pd.read_csv(f"{OUT_DIR}/hier_population.csv")
    n_c = len(choice.predictor_names)
    beta_pop = pop_df["pop_mean"].values[:n_c]
    alpha_pop = pop_df["pop_mean"].values[n_c:]
    sigma_beta_sq = pop_df["prior_var"].values[:n_c]
    sigma_alpha_sq = pop_df["prior_var"].values[n_c:]

    # Build a minimal HierarchicalFit-like object for compare_to_mrem
    hf = mh.HierarchicalFit(
        beta_pop=beta_pop, alpha_pop=alpha_pop,
        sigma_beta_sq=sigma_beta_sq, sigma_alpha_sq=sigma_alpha_sq,
        beta_dev=bdev, alpha_dev=adev,
        H_diag_beta=np.zeros_like(bdev),  # not used by compare_to_mrem
        H_diag_alpha=np.zeros_like(adev),
        obs_loglik=np.nan, marginal_loglik_laplace=np.nan,
        n_iter=0,
        choice_predictors=choice.predictor_names,
        init_predictors=init.predictor_names,
    )

    print("\nLoading MREM K=2 fit ...")
    mrem_fit = kd.load_k2_fit(OUT_DIR, choice, init)
    print(f"MREM K=2 logLik = {mrem_fit.obs_loglik:.2f}")
    print(f"MREM K=2 class shares: {np.round(mrem_fit.pi, 3).tolist()}")

    cmp = mh.compare_to_mrem(hf, mrem_fit, choice, init,
                             out_csv=f"{OUT_DIR}/hier_vs_mrem_k2_gmm_betweenwithin.csv")
    pd.DataFrame([cmp]).to_csv(f"{OUT_DIR}/hier_vs_mrem_k2_gmm_summary.csv", index=False)
    print("\nWrote outputs.")


if __name__ == "__main__":
    main()
