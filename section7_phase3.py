"""
Section 7 (Study 2) Phase 3: multi-K two-part MREM with multistart.

Loads the Phase 2 pooled fit as warm-start for K >= 2, then runs the full
two-part EM machinery from mrem_core for K = 2, 3, 4. Per K we run 4 random
starts and keep the run with the highest observed-data log-likelihood.

Outputs:
  section7_outputs/phase3_fits.pkl       -- all fits keyed by K
  section7_outputs/phase3_summary.csv    -- AIC/BIC/ICL/entropy per K
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

import mrem_core as mc
from section7_phase2 import (
    CHOICE_PREDS, INIT_PREDS, build_clogit, fit_clogit, cluster_robust_se,
)

OUT_DIR = "section7_outputs"
SEED = 42
N_STARTS = 10
MAX_EM_ITER = 40         # reduce from default 150 -- two-part EM is expensive
EM_TOL = 1e-5
INIT_NOISE_SD = 0.30
RIDGE = 1e-4
K_VALUES = [2, 3, 4]


def main():
    print("Loading section7_outputs/oss_data.pkl + phase2_pooled.pkl ...", flush=True)
    t0 = time.time()
    d = pd.read_pickle(f"{OUT_DIR}/oss_data.pkl")
    pooled = pd.read_pickle(f"{OUT_DIR}/phase2_pooled.pkl")
    choice_rows = d["choice_rows"]
    init_rows = d["init_rows"]
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    # Build choice and init CondLogitData. KEY: the actor index space must be
    # consistent between the two so that group_dev aligns. The simplest fix is
    # to use the *union* of actors across both rows tables as the dev index.
    # Both choice and init contain the same actor universe (the 478 actors
    # from Phase 1), but choice_rows lost two actors during choice-set
    # construction (no valid alternatives). We reindex by the union.
    print("Reindexing actors to a shared universe ...", flush=True)
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    n_actors_total = len(all_actors)
    actor_label = (
        init_rows.drop_duplicates("contributor").set_index("contributor")["label"]
        .reindex(all_actors).values
    )
    print(f"  union actor count: {n_actors_total}", flush=True)
    print(f"    bots: {(actor_label == 'bot').sum()}", flush=True)
    print(f"    humans: {(actor_label == 'human').sum()}", flush=True)

    # Build CondLogitData but force dev_idx via the union mapping
    print("Building choice CondLogitData ...", flush=True)
    t1 = time.time()
    cd_choice, _, _ = build_clogit(choice_rows, CHOICE_PREDS, "event_id", "chosen")
    # Remap group_dev using the union mapping
    df_c = choice_rows.copy().reset_index(drop=True)
    df_c["g"] = pd.Categorical(df_c["event_id"], ordered=True).codes
    df_c = df_c.iloc[np.argsort(df_c["g"].values, kind="mergesort")].reset_index(drop=True)
    df_c["dev_idx_union"] = df_c["contributor"].map(actor_to_idx).astype(int)
    cd_choice = mc.CondLogitData(
        X=cd_choice.X, offsets=cd_choice.offsets, chosen_idx=cd_choice.chosen_idx,
        group_dev=df_c["dev_idx_union"].values[cd_choice.chosen_idx],
        n_groups=cd_choice.G, n_predictors=cd_choice.P,
        n_devs=n_actors_total, predictor_names=cd_choice.predictor_names,
    )
    print(f"  cd_choice: G={cd_choice.G:,}  P={cd_choice.P}  D={cd_choice.D}  "
          f"({time.time()-t1:.1f}s)", flush=True)

    print("Building init CondLogitData ...", flush=True)
    t1 = time.time()
    cd_init, _, _ = build_clogit(init_rows, INIT_PREDS, "event_id", "is_initiator")
    df_i = init_rows.copy().reset_index(drop=True)
    df_i["g"] = pd.Categorical(df_i["event_id"], ordered=True).codes
    df_i = df_i.iloc[np.argsort(df_i["g"].values, kind="mergesort")].reset_index(drop=True)
    df_i["dev_idx_union"] = df_i["contributor"].map(actor_to_idx).astype(int)
    cd_init = mc.CondLogitData(
        X=cd_init.X, offsets=cd_init.offsets, chosen_idx=cd_init.chosen_idx,
        group_dev=df_i["dev_idx_union"].values[cd_init.chosen_idx],
        n_groups=cd_init.G, n_predictors=cd_init.P,
        n_devs=n_actors_total, predictor_names=cd_init.predictor_names,
    )
    print(f"  cd_init: G={cd_init.G:,}  P={cd_init.P}  D={cd_init.D}  "
          f"({time.time()-t1:.1f}s)", flush=True)

    pooled_beta = np.asarray(pooled["pooled_beta_choice"], dtype=float)
    pooled_alpha = np.asarray(pooled["pooled_beta_init"], dtype=float)
    ll_pool = pooled["ll_choice"] + pooled["ll_init"]
    print(f"\nWarm-start pooled logLik = {ll_pool:.2f}", flush=True)
    print(f"  pooled_beta_choice: {pooled_beta}", flush=True)
    print(f"  pooled_alpha_init:  {pooled_alpha}", flush=True)

    # Storage for fits and summary
    fits = {1: dict(
        K=1, obs_loglik=float(ll_pool),
        pi=np.array([1.0]),
        betas=pooled_beta.reshape(-1, 1),
        alphas=pooled_alpha.reshape(-1, 1),
        responsibilities=np.ones((n_actors_total, 1)),
        converged=True, n_iter=0,
    )}
    summary_rows = []
    n_params_per_K = lambda K: K * (cd_choice.P + cd_init.P) + (K - 1)
    bic1 = -2 * ll_pool + np.log(n_actors_total) * n_params_per_K(1)
    aic1 = -2 * ll_pool + 2 * n_params_per_K(1)
    summary_rows.append(dict(
        K=1, n_params=n_params_per_K(1), logLik=float(ll_pool),
        AIC=aic1, BIC=bic1, ICL=bic1, classification_entropy=0.0,
        avg_max_posterior=1.0, n_iter=0,
    ))

    for K in K_VALUES:
        print(f"\n=== Fitting K={K} two-part MREM ===", flush=True)
        t_K = time.time()
        fit = mc.run_em_multistart(
            cd_choice, cd_init, K, pooled_beta, pooled_alpha,
            n_starts=N_STARTS, init_noise_sd=INIT_NOISE_SD,
            max_iter=MAX_EM_ITER, tol=EM_TOL, ridge=RIDGE, seed=SEED,
            verbose=True,
        )
        print(f"  K={K} multi-start finished in {time.time()-t_K:.1f}s; "
              f"best obs_loglik = {fit.obs_loglik:.2f}", flush=True)
        for k in range(K):
            n_hard = (fit.responsibilities.argmax(axis=1) == k).sum()
            n_h = int(((actor_label == "human")
                       & (fit.responsibilities.argmax(axis=1) == k)).sum())
            n_b = int(((actor_label == "bot")
                       & (fit.responsibilities.argmax(axis=1) == k)).sum())
            print(f"    class {k}: pi={fit.pi[k]:.3f}  hard_n={n_hard}  "
                  f"({n_h} humans + {n_b} bots)", flush=True)
            print(f"      choice beta: " + ", ".join(
                f"{n}={fit.betas[j,k]:+.3f}"
                for j, n in enumerate(cd_choice.predictor_names)), flush=True)
            print(f"      init   alpha:" + ", ".join(
                f"{n}={fit.alphas[j,k]:+.3f}"
                for j, n in enumerate(cd_init.predictor_names)), flush=True)
        fits[K] = fit

        n_p = n_params_per_K(K)
        D = n_actors_total
        bic = -2 * fit.obs_loglik + np.log(D) * n_p
        aic = -2 * fit.obs_loglik + 2 * n_p
        r = np.clip(fit.responsibilities, 1e-12, 1.0)
        ent = -float(np.sum(fit.responsibilities * np.log(r)))
        icl = bic + 2 * ent
        avg_max = float(fit.responsibilities.max(axis=1).mean())
        summary_rows.append(dict(
            K=K, n_params=n_p, logLik=float(fit.obs_loglik),
            AIC=aic, BIC=bic, ICL=icl,
            classification_entropy=ent, avg_max_posterior=avg_max,
            n_iter=fit.n_iter,
        ))

    summary = pd.DataFrame(summary_rows)
    print("\n=== Phase 3 summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(f"{OUT_DIR}/phase3_summary.csv", index=False)
    pd.to_pickle(fits, f"{OUT_DIR}/phase3_fits.pkl")
    print(f"\nSaved {OUT_DIR}/phase3_summary.csv and phase3_fits.pkl", flush=True)


if __name__ == "__main__":
    main()
