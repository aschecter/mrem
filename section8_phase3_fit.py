"""Section 8 (Study 3) Phase 3: pooled (K=1) baseline + multi-K MREM fit.

Direct parallel of section7_phase3.py. Loads the choice/init data built in
Phase 2, fits the pooled two-part REM as warm-start, then runs the full
two-part EM via mrem_core for K=2,3,4, retaining the highest-likelihood
multi-start fit per K.

Outputs (in section8_outputs/):
  - phase3_fits.pkl: dict keyed by K of MREMFit (and a K=1 stub dict)
  - phase3_summary.csv: AIC/BIC/ICL/entropy/avg-max-posterior per K
  - phase3_pooled.pkl: pooled K=1 betas/alphas (for downstream use)
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc
from section7_phase2 import build_clogit

OUT_DIR = "section8_outputs"
SEED = 42
N_STARTS = 10
MAX_EM_ITER = 60
EM_TOL = 1e-5
INIT_NOISE_SD = 0.30
RIDGE = 1e-4
K_VALUES = [2, 3, 4]

CHOICE_PREDS = ["actor_prior_on_article", "others_recent_on_article",
                "article_age_days"]
INIT_PREDS = ["actor_log_total", "actor_log_recent"]


def cluster_robust_se(cd, beta, ridge=RIDGE):
    """Cluster-robust sandwich SE at the actor level for a pooled CL MLE."""
    P = cd.P
    A = np.zeros((P, P))
    score_per_group = np.zeros((cd.G, P))
    eta = cd.X @ beta
    for gi in range(cd.G):
        s, e = cd.offsets[gi], cd.offsets[gi + 1]
        Xg = cd.X[s:e]
        eta_g = eta[s:e] - eta[s:e].max()
        p = np.exp(eta_g); p /= p.sum()
        Wg = np.diag(p) - np.outer(p, p)
        A += Xg.T @ Wg @ Xg
        score_per_group[gi] = Xg[cd.chosen_idx[gi] - s] - (p[:, None] * Xg).sum(axis=0)
    A += ridge * np.eye(P)
    cluster_score = np.zeros((cd.D, P))
    for gi in range(cd.G):
        cluster_score[cd.group_dev[gi]] += score_per_group[gi]
    B = cluster_score.T @ cluster_score
    cov = np.linalg.pinv(A) @ B @ np.linalg.pinv(A)
    return np.sqrt(np.maximum(np.diag(cov), 0.0))


def fit_clogit(cd, ridge=RIDGE):
    res = so.minimize(
        mc.cond_logit_neg_loglik_weighted,
        np.zeros(cd.P),
        args=(cd.X, cd.offsets, cd.chosen_idx, np.ones(cd.G), ridge),
        jac=mc.cond_logit_grad_weighted,
        method="L-BFGS-B",
        options=dict(maxiter=400, ftol=1e-10, gtol=1e-8),
    )
    return res.x, float(-res.fun)


def main():
    t_total = time.time()
    print("Loading choice / init rows ...", flush=True)
    choice_rows = pd.read_parquet(f"{OUT_DIR}/choice_rows.parquet")
    init_rows = pd.read_parquet(f"{OUT_DIR}/init_rows.parquet")
    # section7_phase2.build_clogit expects a 'label' column (Section 7 used
    # bot/human). For Section 8 we add a placeholder; the actual editor
    # benchmarks live in editor_label.parquet and are used in Phase 4.
    if "label" not in choice_rows.columns:
        choice_rows["label"] = "editor"
    if "label" not in init_rows.columns:
        init_rows["label"] = "editor"
    print(f"  choice_rows: {len(choice_rows):,}  init_rows: {len(init_rows):,}",
          flush=True)

    # Union actor index, parallel to Section 7 phase 3
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    n_actors = len(all_actors)
    print(f"  union actors: {n_actors:,}", flush=True)

    cd_choice, _, _ = build_clogit(choice_rows, CHOICE_PREDS, "event_id", "chosen")
    df_c = choice_rows.copy().reset_index(drop=True)
    df_c["g"] = pd.Categorical(df_c["event_id"], ordered=True).codes
    df_c = df_c.iloc[np.argsort(df_c["g"].values, kind="mergesort")].reset_index(drop=True)
    df_c["dev_idx_union"] = df_c["contributor"].map(actor_to_idx).astype(int)
    cd_choice = mc.CondLogitData(
        X=cd_choice.X, offsets=cd_choice.offsets,
        chosen_idx=cd_choice.chosen_idx,
        group_dev=df_c["dev_idx_union"].values[cd_choice.chosen_idx],
        n_groups=cd_choice.G, n_predictors=cd_choice.P,
        n_devs=n_actors, predictor_names=cd_choice.predictor_names,
    )
    print(f"  cd_choice: G={cd_choice.G:,}  P={cd_choice.P}  D={cd_choice.D}",
          flush=True)

    cd_init, _, _ = build_clogit(init_rows, INIT_PREDS, "event_id", "is_initiator")
    df_i = init_rows.copy().reset_index(drop=True)
    df_i["g"] = pd.Categorical(df_i["event_id"], ordered=True).codes
    df_i = df_i.iloc[np.argsort(df_i["g"].values, kind="mergesort")].reset_index(drop=True)
    df_i["dev_idx_union"] = df_i["contributor"].map(actor_to_idx).astype(int)
    cd_init = mc.CondLogitData(
        X=cd_init.X, offsets=cd_init.offsets, chosen_idx=cd_init.chosen_idx,
        group_dev=df_i["dev_idx_union"].values[cd_init.chosen_idx],
        n_groups=cd_init.G, n_predictors=cd_init.P,
        n_devs=n_actors, predictor_names=cd_init.predictor_names,
    )
    print(f"  cd_init:   G={cd_init.G:,}  P={cd_init.P}  D={cd_init.D}",
          flush=True)

    # Pooled K=1 fit on each side
    print("\nFitting pooled K=1 choice ...", flush=True)
    pb, ll_c = fit_clogit(cd_choice)
    se_c = cluster_robust_se(cd_choice, pb)
    print(f"  logLik = {ll_c:.2f}", flush=True)
    for n, b, s in zip(CHOICE_PREDS, pb, se_c):
        z = b / s if s > 0 else 0.0
        print(f"    {n:32s} {b:+.4f}  SE {s:.4f}  z {z:+.2f}", flush=True)

    print("\nFitting pooled K=1 init ...", flush=True)
    pa, ll_i = fit_clogit(cd_init)
    se_i = cluster_robust_se(cd_init, pa)
    print(f"  logLik = {ll_i:.2f}", flush=True)
    for n, b, s in zip(INIT_PREDS, pa, se_i):
        z = b / s if s > 0 else 0.0
        print(f"    {n:32s} {b:+.4f}  SE {s:.4f}  z {z:+.2f}", flush=True)

    ll_pool = ll_c + ll_i
    pooled = dict(
        pooled_beta_choice=pb, pooled_se_choice=se_c, ll_choice=ll_c,
        pooled_beta_init=pa,   pooled_se_init=se_i,   ll_init=ll_i,
        n_actors=n_actors,
    )
    pd.to_pickle(pooled, f"{OUT_DIR}/phase3_pooled.pkl")
    print(f"\nPooled two-part logLik = {ll_pool:.2f}", flush=True)

    # Multi-K MREM
    fits = {1: dict(K=1, obs_loglik=float(ll_pool),
                    pi=np.array([1.0]),
                    betas=pb.reshape(-1, 1), alphas=pa.reshape(-1, 1),
                    responsibilities=np.ones((n_actors, 1)),
                    converged=True, n_iter=0)}
    summary_rows = []
    n_params_per_K = lambda K: K * (cd_choice.P + cd_init.P) + (K - 1)
    bic1 = -2 * ll_pool + np.log(n_actors) * n_params_per_K(1)
    aic1 = -2 * ll_pool + 2 * n_params_per_K(1)
    summary_rows.append(dict(K=1, n_params=n_params_per_K(1), logLik=float(ll_pool),
                              AIC=aic1, BIC=bic1, ICL=bic1,
                              classification_entropy=0.0, avg_max_posterior=1.0,
                              n_iter=0))

    for K in K_VALUES:
        print(f"\n=== Fitting K={K} two-part MREM ===", flush=True)
        t_K = time.time()
        fit = mc.run_em_multistart(
            cd_choice, cd_init, K, pb, pa,
            n_starts=N_STARTS, init_noise_sd=INIT_NOISE_SD,
            max_iter=MAX_EM_ITER, tol=EM_TOL, ridge=RIDGE, seed=SEED,
            verbose=True,
        )
        print(f"  K={K} finished in {time.time()-t_K:.0f}s; "
              f"best obs_loglik = {fit.obs_loglik:.2f}", flush=True)
        for k in range(K):
            n_hard = (fit.responsibilities.argmax(axis=1) == k).sum()
            print(f"    class {k}: pi={fit.pi[k]:.3f}  hard_n={n_hard}",
                  flush=True)
            print(f"      choice beta: " + ", ".join(
                f"{n}={fit.betas[j,k]:+.3f}"
                for j, n in enumerate(cd_choice.predictor_names)), flush=True)
            print(f"      init   alpha:" + ", ".join(
                f"{n}={fit.alphas[j,k]:+.3f}"
                for j, n in enumerate(cd_init.predictor_names)), flush=True)
        fits[K] = fit

        n_p = n_params_per_K(K)
        D = n_actors
        bic = -2 * fit.obs_loglik + np.log(D) * n_p
        aic = -2 * fit.obs_loglik + 2 * n_p
        r = np.clip(fit.responsibilities, 1e-12, 1.0)
        ent = -float(np.sum(fit.responsibilities * np.log(r)))
        icl = bic + 2 * ent
        avg_max = float(fit.responsibilities.max(axis=1).mean())
        summary_rows.append(dict(K=K, n_params=n_p, logLik=float(fit.obs_loglik),
                                  AIC=aic, BIC=bic, ICL=icl,
                                  classification_entropy=ent,
                                  avg_max_posterior=avg_max, n_iter=fit.n_iter))

    summary = pd.DataFrame(summary_rows)
    print("\n=== Phase 3 summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(f"{OUT_DIR}/phase3_summary.csv", index=False)
    pd.to_pickle(fits, f"{OUT_DIR}/phase3_fits.pkl")
    print(f"\nSaved phase3_summary.csv and phase3_fits.pkl", flush=True)
    print(f"\nPhase 3 wall time: {time.time()-t_total:.0f}s", flush=True)


if __name__ == "__main__":
    main()
