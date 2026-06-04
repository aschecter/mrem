"""
Section 7 (Study 2) Phase 2: pooled (K=1) two-part fit baseline.

Loads oss_data.pkl from Phase 1 and fits the pooled relational event model
with both initiation and choice components. Uses cluster-robust SEs at the
actor level. The pooled fit serves three purposes:

  1. Sanity check that the data are well-conditioned (no extreme coefficients
     suggesting structural-zero quasi-separation per Section 5.7).
  2. Warm-start values for the multi-K EM in Phase 3.
  3. Baseline log-likelihood for BIC comparisons against K >= 2.

Outputs section7_outputs/phase2_baseline.csv.
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc

OUT_DIR = "section7_outputs"
SEED = 42
RIDGE = 1e-4

# Both components use pooled-sample standardization (already saved in Phase 1
# under the 'choice_stats' and 'init_stats' keys).
# NB: actor_log_tenure was dropped after the initial Phase 3 fits exhibited
# structural-zero quasi-separation (per Section 5.7): K=3 and K=4 mixtures
# isolated a small subset where tenure perfectly identifies the chosen actor,
# yielding extreme init coefficients (alpha ~= +87 at K=3, +70 at K=4). The
# Section 5.7 procedure is to respecify by dropping the offending predictor.
CHOICE_PREDS = ["actor_prior_on_target", "others_recent_on_target", "target_age_days"]
INIT_PREDS   = ["actor_log_total",       "actor_log_recent"]


def build_clogit(rows_df, pred_names, group_col, chosen_col):
    """Build a mrem_core.CondLogitData from long-form rows.

    rows_df: must already have z_<pred> columns (pre-standardized).
    group_col: column whose values define choice sets / risk sets (event_id).
    chosen_col: 0/1 column flagging the chosen alternative within each group.
    """
    df = rows_df.copy().reset_index(drop=True)
    df["g"] = pd.Categorical(df[group_col], ordered=True).codes
    sort_idx = np.argsort(df["g"].values, kind="mergesort")
    df = df.iloc[sort_idx].reset_index(drop=True)
    X = df[[f"z_{n}" for n in pred_names]].values.astype(float)

    g = df["g"].values
    chosen = df[chosen_col].values
    offsets = mc.group_offsets(g)
    n_groups = len(offsets) - 1
    chosen_idx = np.zeros(n_groups, dtype=int)
    for gi in range(n_groups):
        s, e = offsets[gi], offsets[gi+1]
        local = np.where(chosen[s:e] == 1)[0]
        chosen_idx[gi] = s + local[0]
    actors = sorted(df["contributor"].unique())
    actor_to_idx = {a: i for i, a in enumerate(actors)}
    df["dev_idx"] = df["contributor"].map(actor_to_idx).astype(int)
    group_dev = df["dev_idx"].values[chosen_idx]
    cd = mc.CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx,
        group_dev=group_dev,
        n_groups=n_groups, n_predictors=X.shape[1], n_devs=len(actors),
        predictor_names=pred_names,
    )
    actor_label = df.drop_duplicates("dev_idx").sort_values("dev_idx")["label"].values
    return cd, actors, actor_label


def fit_clogit(cd, ridge=RIDGE):
    res = so.minimize(
        mc.cond_logit_neg_loglik_weighted,
        np.zeros(cd.P),
        args=(cd.X, cd.offsets, cd.chosen_idx, np.ones(cd.G), ridge),
        jac=mc.cond_logit_grad_weighted,
        method='L-BFGS-B',
        options=dict(maxiter=400, ftol=1e-10, gtol=1e-8),
    )
    return res.x, float(-res.fun)


def cluster_robust_se(cd, beta_hat, ridge=RIDGE):
    P = cd.P
    A = np.zeros((P, P))
    score_per_group = np.zeros((cd.G, P))
    eta = cd.X @ beta_hat
    for gi in range(cd.G):
        s, e = cd.offsets[gi], cd.offsets[gi+1]
        Xg = cd.X[s:e]
        eta_g = eta[s:e]
        eta_g = eta_g - eta_g.max()
        p = np.exp(eta_g); p /= p.sum()
        Wg = np.diag(p) - np.outer(p, p)
        A += Xg.T @ Wg @ Xg
        score_per_group[gi] = Xg[cd.chosen_idx[gi] - s] - (p[:, None] * Xg).sum(axis=0)
    A += ridge * np.eye(P)
    n_actors = cd.D
    cluster_score = np.zeros((n_actors, P))
    for gi in range(cd.G):
        cluster_score[cd.group_dev[gi]] += score_per_group[gi]
    B = cluster_score.T @ cluster_score
    A_inv = np.linalg.pinv(A)
    cov = A_inv @ B @ A_inv
    se = np.sqrt(np.diag(cov))
    return se, cov


def main():
    print("Loading section7_outputs/oss_data.pkl ...", flush=True)
    t0 = time.time()
    d = pd.read_pickle(f"{OUT_DIR}/oss_data.pkl")
    choice_rows = d["choice_rows"]
    init_rows = d["init_rows"]
    print(f"  choice rows: {len(choice_rows):,}  init rows: {len(init_rows):,} "
          f"({time.time()-t0:.1f}s)", flush=True)
    print(f"  unique choice events: {choice_rows.event_id.nunique():,}", flush=True)
    print(f"  unique init events:   {init_rows.event_id.nunique():,}", flush=True)
    print(f"  unique actors:        {choice_rows.contributor.nunique():,}", flush=True)

    # --- Choice side ---
    print("\nBuilding choice CondLogitData ...", flush=True)
    t1 = time.time()
    cd_choice, actors_c, label_c = build_clogit(
        choice_rows, CHOICE_PREDS, "event_id", "chosen"
    )
    print(f"  cd_choice: G={cd_choice.G:,}  N_rows={len(cd_choice.X):,}  "
          f"P={cd_choice.P}  D={cd_choice.D}  ({time.time()-t1:.1f}s)", flush=True)
    print("Fitting pooled choice REM ...", flush=True)
    t1 = time.time()
    beta_c, ll_c = fit_clogit(cd_choice)
    print(f"  logLik={ll_c:.2f}  ({time.time()-t1:.1f}s)", flush=True)
    se_c, _ = cluster_robust_se(cd_choice, beta_c)
    print("  Choice coefs (cluster-robust SE at actor):", flush=True)
    for n, b, s in zip(cd_choice.predictor_names, beta_c, se_c):
        z = b / max(s, 1e-12)
        print(f"    {n:30s} {b:+.4f}  (SE {s:.4f}, z={z:+.2f})", flush=True)

    # --- Initiation side ---
    print("\nBuilding initiation CondLogitData ...", flush=True)
    t1 = time.time()
    cd_init, actors_i, label_i = build_clogit(
        init_rows, INIT_PREDS, "event_id", "is_initiator"
    )
    print(f"  cd_init: G={cd_init.G:,}  N_rows={len(cd_init.X):,}  "
          f"P={cd_init.P}  D={cd_init.D}  ({time.time()-t1:.1f}s)", flush=True)
    print("Fitting pooled initiation REM ...", flush=True)
    t1 = time.time()
    beta_i, ll_i = fit_clogit(cd_init)
    print(f"  logLik={ll_i:.2f}  ({time.time()-t1:.1f}s)", flush=True)
    se_i, _ = cluster_robust_se(cd_init, beta_i)
    print("  Init coefs (cluster-robust SE at actor):", flush=True)
    for n, b, s in zip(cd_init.predictor_names, beta_i, se_i):
        z = b / max(s, 1e-12)
        print(f"    {n:30s} {b:+.4f}  (SE {s:.4f}, z={z:+.2f})", flush=True)

    total_ll = ll_c + ll_i
    print(f"\nTotal pooled two-part logLik (choice + init): {total_ll:.2f}", flush=True)
    n_params = cd_choice.P + cd_init.P  # K=1, no pi
    D = cd_choice.D
    bic = -2 * total_ll + np.log(D) * n_params
    aic = -2 * total_ll + 2 * n_params
    print(f"K=1 baseline AIC = {aic:.2f}, BIC = {bic:.2f} (D={D} actors)", flush=True)

    # Check for extreme magnitudes (Section 5.7 structural-zero quasi-separation check)
    flagged = []
    for n, b in zip(CHOICE_PREDS, beta_c):
        if abs(b) > 5:
            flagged.append(("choice", n, float(b)))
    for n, b in zip(INIT_PREDS, beta_i):
        if abs(b) > 5:
            flagged.append(("init", n, float(b)))
    print("\nMagnitude diagnostic (|beta| > 5 indicates possible quasi-separation):",
          flush=True)
    if flagged:
        for side, n, b in flagged:
            print(f"  FLAGGED  {side:6s}  {n:30s}  beta={b:+.3f}", flush=True)
    else:
        print("  All standardized coefficients within plausible range (|beta| <= 5).",
              flush=True)

    # Save
    out_rows = []
    for n, b, s in zip(CHOICE_PREDS, beta_c, se_c):
        out_rows.append(dict(component="choice", predictor=n, beta=float(b),
                              se=float(s), z=float(b)/float(s) if s > 0 else 0.0))
    for n, b, s in zip(INIT_PREDS, beta_i, se_i):
        out_rows.append(dict(component="init", predictor=n, beta=float(b),
                              se=float(s), z=float(b)/float(s) if s > 0 else 0.0))
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(f"{OUT_DIR}/phase2_baseline.csv", index=False)
    print(f"\nSaved {OUT_DIR}/phase2_baseline.csv", flush=True)

    # Persist pooled fits for Phase 3 warm-start
    pd.to_pickle(
        dict(pooled_beta_choice=beta_c, pooled_beta_init=beta_i,
             ll_choice=ll_c, ll_init=ll_i,
             se_choice=se_c, se_init=se_i,
             n_groups_choice=cd_choice.G, n_groups_init=cd_init.G,
             n_actors=cd_choice.D),
        f"{OUT_DIR}/phase2_pooled.pkl",
    )
    print(f"Saved {OUT_DIR}/phase2_pooled.pkl", flush=True)


if __name__ == "__main__":
    main()
