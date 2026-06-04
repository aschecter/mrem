"""
Section 4 sensitivity: does the K=2 negative-attachment class survive when
we (a) exclude the top-N most active bots, (b) exclude the top-N most
active repos, or (c) exclude the bots that touch each target exactly once
(deterministic one-touch behavior)?
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc
from section4_diagnostics import (
    LEGIT_PREDICTORS, fit_pooled_standardizer, standardize,
    build_clogit_with_X, fit_clogit_weighted,
    e_step_choice, m_step_choice, run_em_multistart_choice,
)

OUT_DIR = "section4_outputs"
SEED = 42


def fit_k2_mrem(choice_df, label_tag):
    """Standardize against pooled, fit pooled (K=1), then K=2 multi-start."""
    means, sds = fit_pooled_standardizer(choice_df, LEGIT_PREDICTORS)
    Xp = standardize(choice_df, LEGIT_PREDICTORS, means, sds)
    cd, actors, actor_label = build_clogit_with_X(choice_df, Xp, LEGIT_PREDICTORS)
    pooled_beta, ll_pool = fit_clogit_weighted(cd, np.ones(cd.G))
    print(f"\n[{label_tag}] n_events={cd.G}, n_actors={cd.D}, pooled logLik={ll_pool:.2f}", flush=True)
    print(f"[{label_tag}] pooled beta: " + ", ".join(
        f"{n}={b:+.3f}" for n, b in zip(LEGIT_PREDICTORS, pooled_beta)), flush=True)
    fit2 = run_em_multistart_choice(cd, K=2, pooled_beta=pooled_beta, n_starts=4,
                                    seed=SEED, verbose=False)
    print(f"[{label_tag}] K=2 logLik={fit2['obs_loglik']:.2f}", flush=True)
    # find class with negative actor_prior_on_target
    j_attach = LEGIT_PREDICTORS.index("actor_prior_on_target")
    for k in range(2):
        n_h = int(((actor_label == "human")
                   & (fit2['resp'].argmax(axis=1) == k)).sum())
        n_b = int(((actor_label == "bot")
                   & (fit2['resp'].argmax(axis=1) == k)).sum())
        print(f"  class {k}: pi={fit2['pi'][k]:.3f}  n_humans={n_h}  n_bots={n_b}  beta="
              + ", ".join(f"{n}={fit2['betas'][j,k]:+.3f}" for j, n in enumerate(LEGIT_PREDICTORS)),
              flush=True)
    # negative-attachment class summary
    classes_with_neg = [k for k in range(2) if fit2['betas'][j_attach, k] < 0]
    if classes_with_neg:
        k = classes_with_neg[0]
        return dict(
            label=label_tag,
            k_neg=k,
            beta_neg_attach=fit2['betas'][j_attach, k],
            beta_neg_age=fit2['betas'][LEGIT_PREDICTORS.index("target_age_days"), k],
            pi_neg=float(fit2['pi'][k]),
            n_actors_total=int(cd.D),
            ll_k2=float(fit2['obs_loglik']),
        )
    else:
        return dict(label=label_tag, k_neg=None, beta_neg_attach=None,
                    beta_neg_age=None, pi_neg=None, n_actors_total=int(cd.D),
                    ll_k2=float(fit2['obs_loglik']))


def main():
    print("Loading choice_df ...", flush=True)
    choice_df = pd.read_pickle(f"{OUT_DIR}/choice_df.pkl")
    print(f"  rows: {len(choice_df):,}; events: {choice_df.event_id.nunique():,}", flush=True)

    rows = []
    # (a) baseline (already known but rerun for control)
    rows.append(fit_k2_mrem(choice_df, "baseline"))

    # (b) exclude top-2 most active bots
    bot_counts = (choice_df.loc[choice_df.label == 'bot']
                  .groupby('contributor')['event_id'].nunique()
                  .sort_values(ascending=False))
    top2_bots = bot_counts.index[:2].tolist()
    print(f"\nTop-2 bots: {top2_bots}", flush=True)
    print(f"  events: {bot_counts.iloc[0]:,} and {bot_counts.iloc[1]:,}", flush=True)
    df_no_top2 = choice_df[~choice_df.contributor.isin(top2_bots)].copy()
    rows.append(fit_k2_mrem(df_no_top2, "drop_top2_bots"))

    # (c) exclude top-1 most active repo
    repo_counts = (choice_df.groupby('repo')['event_id'].nunique()
                   .sort_values(ascending=False))
    top1_repo = repo_counts.index[:1].tolist()
    print(f"\nTop-1 repo: {top1_repo}  ({repo_counts.iloc[0]:,} events)", flush=True)
    df_no_top1_repo = choice_df[~choice_df.repo.isin(top1_repo)].copy()
    rows.append(fit_k2_mrem(df_no_top1_repo, "drop_top1_repo"))

    # (d) exclude top-2 most active repos
    top2_repos = repo_counts.index[:2].tolist()
    print(f"\nTop-2 repos: {top2_repos}", flush=True)
    df_no_top2_repos = choice_df[~choice_df.repo.isin(top2_repos)].copy()
    rows.append(fit_k2_mrem(df_no_top2_repos, "drop_top2_repos"))

    # (e) exclude bots whose chosen-event share with prior_engagement>0 is < 5%
    # (one-touch bots: rarely engage same target twice)
    chosen = choice_df[choice_df.chosen == 1]
    repeat_rate = (chosen.groupby('contributor')
                   .apply(lambda g: float((g['_raw_actor_prior_on_target'] > 0).mean())))
    one_touch_bots = repeat_rate[(repeat_rate < 0.05)
                                  & (chosen.groupby('contributor')['label'].first() == 'bot')].index.tolist()
    print(f"\nOne-touch bots (chosen-events repeat rate < 5%): {len(one_touch_bots)} actors", flush=True)
    if one_touch_bots:
        df_no_onetouch = choice_df[~choice_df.contributor.isin(one_touch_bots)].copy()
        rows.append(fit_k2_mrem(df_no_onetouch, "drop_onetouch_bots"))

    summary = pd.DataFrame(rows)
    print("\n=================================================================", flush=True)
    print("Sensitivity summary: negative-attachment class survival", flush=True)
    print("=================================================================", flush=True)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(f"{OUT_DIR}/sensitivity_summary.csv", index=False)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
