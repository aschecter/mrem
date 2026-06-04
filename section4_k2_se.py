"""
Compute cluster-robust SEs at the actor level for the K=2 MREM class-conditional
coefficients in the Section 4 pilot.

We treat the EM converged responsibilities as fixed and compute the weighted
conditional-logit cluster-robust SE for each class. This is the M-step plug-in
SE: it assumes the responsibilities are known and treats the class-k coefficient
as the solution to a responsibility-weighted MLE problem. With avg_max_posterior
near 1.0 (essentially deterministic class assignments at K=2), the approximation
is conservative.

Outputs section4_outputs/k2_with_se.csv.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

import mrem_core as mc
from section4_diagnostics import (
    LEGIT_PREDICTORS, fit_pooled_standardizer, standardize,
    build_clogit_with_X, fit_clogit_weighted, run_em_multistart_choice,
)

OUT_DIR = "section4_outputs"
SEED = 42
RIDGE = 1e-4


def cluster_robust_se_weighted(cd, beta_k, weights_g, ridge=RIDGE):
    """Cluster-robust SE for a weighted conditional logit.

    weights_g[g] is the responsibility of the group's chosen actor for class k.
    """
    P = cd.P
    A = np.zeros((P, P))
    score_per_group = np.zeros((cd.G, P))
    eta = cd.X @ beta_k
    for gi in range(cd.G):
        s, e = cd.offsets[gi], cd.offsets[gi+1]
        Xg = cd.X[s:e]
        eta_g = eta[s:e]
        eta_g = eta_g - eta_g.max()
        p = np.exp(eta_g); p /= p.sum()
        Wg = np.diag(p) - np.outer(p, p)
        A += weights_g[gi] * (Xg.T @ Wg @ Xg)
        score_per_group[gi] = weights_g[gi] * (
            Xg[cd.chosen_idx[gi] - s] - (p[:, None] * Xg).sum(axis=0)
        )
    A += ridge * np.eye(P)
    n_actors = cd.D
    cluster_score = np.zeros((n_actors, P))
    for gi in range(cd.G):
        cluster_score[cd.group_dev[gi]] += score_per_group[gi]
    B = cluster_score.T @ cluster_score
    A_inv = np.linalg.pinv(A)
    cov = A_inv @ B @ A_inv
    return np.sqrt(np.diag(cov)), cov


def main():
    choice_df = pd.read_pickle(f"{OUT_DIR}/choice_df.pkl")
    means, sds = fit_pooled_standardizer(choice_df, LEGIT_PREDICTORS)
    Xp = standardize(choice_df, LEGIT_PREDICTORS, means, sds)
    cd, actors, actor_label = build_clogit_with_X(choice_df, Xp, LEGIT_PREDICTORS)

    # Pooled warm-start
    pooled_beta, ll_pool = fit_clogit_weighted(cd, np.ones(cd.G))
    print(f"Pooled K=1 logLik = {ll_pool:.2f}", flush=True)

    # K=2 multistart (we know it's stable)
    fit = run_em_multistart_choice(cd, K=2, pooled_beta=pooled_beta,
                                   n_starts=4, seed=SEED, verbose=False)
    print(f"K=2 obs_loglik = {fit['obs_loglik']:.2f}", flush=True)
    for k in range(2):
        n_h = int(((actor_label == "human") & (fit['resp'].argmax(axis=1) == k)).sum())
        n_b = int(((actor_label == "bot") & (fit['resp'].argmax(axis=1) == k)).sum())
        print(f"  Class {k}: pi={fit['pi'][k]:.3f}  n_humans={n_h}  n_bots={n_b}", flush=True)

    # Compute cluster-robust SE for each class
    rows = []
    for k in range(2):
        weights_g = fit['resp'][cd.group_dev, k]
        se_k, _ = cluster_robust_se_weighted(cd, fit['betas'][:, k], weights_g)
        for j, n in enumerate(LEGIT_PREDICTORS):
            rows.append(dict(
                class_idx=k, pi=float(fit['pi'][k]),
                predictor=n,
                beta=float(fit['betas'][j, k]),
                se=float(se_k[j]),
                z=float(fit['betas'][j, k] / max(se_k[j], 1e-12)),
            ))

    df = pd.DataFrame(rows)
    print("\nK=2 class-conditional coefficients with cluster-robust SEs:", flush=True)
    print(df.to_string(index=False), flush=True)
    df.to_csv(f"{OUT_DIR}/k2_with_se.csv", index=False)
    print(f"\nSaved {OUT_DIR}/k2_with_se.csv", flush=True)


if __name__ == "__main__":
    main()
