"""
Validation 2 robustness: re-run with longer recency window.
- Choice-side WINDOW_RECENT_DAYS: 7 -> 14
- Initiation-side WINDOW_ACTOR_RECENT_DAYS: 7 -> 14
- Choice-set window WINDOW_CHOICE_DAYS: 30 (unchanged)
- N_ALT_CHOICE, N_ALT_INIT: 8 (unchanged)

Builds new oss_data into section7_robust_long/ and fits K=2 only
(robustness, not full multi-K). Reports class composition + class-conditional
coefficients to verify the partition is qualitatively similar.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

# Override config before importing
import section7_oss_data as oss
oss.OUT_DIR = "section7_robust_long"
oss.WINDOW_RECENT_DAYS = 14
oss.WINDOW_ACTOR_RECENT_DAYS = 14

os.makedirs(oss.OUT_DIR, exist_ok=True)


def main():
    print("=" * 60, flush=True)
    print("Validation 2 robustness: LONGER recency window (14d)", flush=True)
    print("=" * 60, flush=True)
    if not os.path.exists(f"{oss.OUT_DIR}/oss_data.pkl"):
        oss.main()
    else:
        print(f"Found cached {oss.OUT_DIR}/oss_data.pkl; skipping data construction", flush=True)

    # Fit K=2 pooled and mixture using existing phase2/3 machinery
    import mrem_core as mc
    from section7_phase2 import build_clogit, fit_clogit, cluster_robust_se
    CHOICE_PREDS = ["actor_prior_on_target", "others_recent_on_target", "target_age_days"]
    INIT_PREDS = ["actor_log_total", "actor_log_recent"]

    d = pd.read_pickle(f"{oss.OUT_DIR}/oss_data.pkl")
    print(f"\nSample: {len(d['events']):,} events, {d['events'].contributor.nunique()} actors",
          flush=True)

    # Pooled choice + init
    cd_c, _, _ = build_clogit(d['choice_rows'], CHOICE_PREDS, "event_id", "chosen")
    beta_c, ll_c = fit_clogit(cd_c)
    se_c, _ = cluster_robust_se(cd_c, beta_c)
    cd_i, _, _ = build_clogit(d['init_rows'], INIT_PREDS, "event_id", "is_initiator")
    beta_i, ll_i = fit_clogit(cd_i)
    se_i, _ = cluster_robust_se(cd_i, beta_i)
    print("\nPooled K=1 (longer-window):", flush=True)
    for n, b, s in zip(CHOICE_PREDS, beta_c, se_c):
        print(f"  choice {n:35s}  {b:+.3f}  (SE {s:.3f}, z={b/max(s,1e-12):+.2f})", flush=True)
    for n, b, s in zip(INIT_PREDS, beta_i, se_i):
        print(f"  init   {n:35s}  {b:+.3f}  (SE {s:.3f}, z={b/max(s,1e-12):+.2f})", flush=True)

    # K=2 mixture (build union actor universe to align components)
    all_actors = sorted(set(d['choice_rows'].contributor.unique())
                        | set(d['init_rows'].contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    actor_label = (
        d['init_rows'].drop_duplicates("contributor").set_index("contributor")["label"]
        .reindex(all_actors).values
    )
    n_actors_total = len(all_actors)

    # Remap dev indices for both components
    df_c = d['choice_rows'].copy().reset_index(drop=True)
    df_c["g"] = pd.Categorical(df_c["event_id"], ordered=True).codes
    df_c = df_c.iloc[np.argsort(df_c["g"].values, kind="mergesort")].reset_index(drop=True)
    cd_c2 = mc.CondLogitData(
        X=cd_c.X, offsets=cd_c.offsets, chosen_idx=cd_c.chosen_idx,
        group_dev=df_c["contributor"].map(actor_to_idx).astype(int).values[cd_c.chosen_idx],
        n_groups=cd_c.G, n_predictors=cd_c.P, n_devs=n_actors_total,
        predictor_names=CHOICE_PREDS,
    )
    df_i = d['init_rows'].copy().reset_index(drop=True)
    df_i["g"] = pd.Categorical(df_i["event_id"], ordered=True).codes
    df_i = df_i.iloc[np.argsort(df_i["g"].values, kind="mergesort")].reset_index(drop=True)
    cd_i2 = mc.CondLogitData(
        X=cd_i.X, offsets=cd_i.offsets, chosen_idx=cd_i.chosen_idx,
        group_dev=df_i["contributor"].map(actor_to_idx).astype(int).values[cd_i.chosen_idx],
        n_groups=cd_i.G, n_predictors=cd_i.P, n_devs=n_actors_total,
        predictor_names=INIT_PREDS,
    )

    fit = mc.run_em_multistart(cd_c2, cd_i2, K=2, pooled_beta=beta_c, pooled_alpha=beta_i,
                                n_starts=10, init_noise_sd=0.3, max_iter=40,
                                tol=1e-5, ridge=1e-4, seed=42, verbose=True)
    print(f"\nK=2 obs_loglik = {fit.obs_loglik:.2f}", flush=True)
    hard = fit.responsibilities.argmax(axis=1)
    for k in range(2):
        n_h = int(((actor_label == "human") & (hard == k)).sum())
        n_b = int(((actor_label == "bot") & (hard == k)).sum())
        print(f"  class {k}: pi={fit.pi[k]:.3f}  n={int((hard == k).sum())}  ({n_h} humans + {n_b} bots)",
              flush=True)
        print(f"    choice beta: " + ", ".join(f"{n}={fit.betas[j,k]:+.3f}" for j, n in enumerate(CHOICE_PREDS)),
              flush=True)
        print(f"    init   alpha: " + ", ".join(f"{n}={fit.alphas[j,k]:+.3f}" for j, n in enumerate(INIT_PREDS)),
              flush=True)

    from sklearn.metrics import adjusted_rand_score
    label_int = np.array([1 if l == "bot" else 0 for l in actor_label])
    ari = adjusted_rand_score(label_int, hard)
    print(f"\nARI vs bot/human label: {ari:.3f}", flush=True)

    pd.to_pickle(fit, f"{oss.OUT_DIR}/k2_fit.pkl")
    print(f"\nSaved {oss.OUT_DIR}/k2_fit.pkl", flush=True)


if __name__ == "__main__":
    main()
