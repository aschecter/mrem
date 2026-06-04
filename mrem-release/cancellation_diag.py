"""
Cancellation diagnostics for §7 and §8.

For each Validation's K=4 fit, compute:
  (a) Event share by class (alongside actor share). The pooled
      estimator's score is summed over events, not actors, so the
      relevant weighting for understanding the pooled estimate is
      event-weighted, not actor-weighted.
  (b) Actor-weighted vs event-weighted mean of class-conditional
      coefficients, compared against the pooled MLE. If the pooled
      MLE were a simple class-share-weighted average of class-
      conditional coefficients, these would agree. They do not.
  (c) Counterfactual pooled estimate at altered class proportions
      (e.g., equal shares 1/K each). Refit the pooled MLE with
      events reweighted so that each class contributes the target
      share of total events. Reports how much the pooled coefficient
      moves under reweighting.

Outputs:
  section7_outputs/cancellation_diag.csv
  section8_outputs/cancellation_diag.csv
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import scipy.optimize as so

import mrem_core as mc


def cd_from_rows(rows_df, pred_names, group_col, chosen_col, contributor_col="contributor"):
    """Lightweight CondLogitData builder. Returns (cd, group_dev, df_sorted)."""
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
    actors = sorted(df[contributor_col].unique())
    actor_to_idx = {a: i for i, a in enumerate(actors)}
    df["dev_idx"] = df[contributor_col].map(actor_to_idx).astype(int)
    group_dev = df["dev_idx"].values[chosen_idx]
    cd = mc.CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx,
        group_dev=group_dev,
        n_groups=n_groups, n_predictors=X.shape[1], n_devs=len(actors),
        predictor_names=pred_names,
    )
    return cd, actors, df


def fit_pooled_with_group_weights(cd, group_weights, ridge=1e-4):
    """Pooled MLE with per-group weights."""
    res = so.minimize(
        mc.cond_logit_neg_loglik_weighted,
        np.zeros(cd.P),
        args=(cd.X, cd.offsets, cd.chosen_idx, group_weights, ridge),
        jac=mc.cond_logit_grad_weighted,
        method='L-BFGS-B',
        options=dict(maxiter=400, ftol=1e-10, gtol=1e-8),
    )
    return res.x, float(-res.fun)


def run_cancellation_diag(label, rows_df, pred_names, group_col, chosen_col,
                          contributor_col, actor_class_map, pooled_beta,
                          class_betas, pi, out_path):
    """
    Run the three cancellation diagnostics for one component (choice or init)
    of one Validation.

    Args:
      label: 'choice' or 'init', for printing.
      rows_df: long-form rows table with z_* predictors.
      pred_names: list of predictor names (without z_ prefix).
      group_col: column for choice/init group id.
      chosen_col: 0/1 column for chosen.
      contributor_col: actor identifier column.
      actor_class_map: dict actor -> class_idx (from hard MREM assignment).
      pooled_beta: array of pooled K=1 coefficients (length P).
      class_betas: array of class-conditional coefficients (P x K).
      pi: actor-class shares (length K).
      out_path: csv file to append results to.
    """
    cd, actors, df = cd_from_rows(rows_df, pred_names, group_col, chosen_col,
                                   contributor_col=contributor_col)
    K = class_betas.shape[1]
    P = cd.P

    # (a) Event share by class -------------------------------------------
    # Each event/group is assigned to the class of its chosen-side actor.
    # Hard assignment: dominant class for the actor (actor_class_map).
    group_class = np.array([actor_class_map[a] for a in
                             df[contributor_col].values[cd.chosen_idx]])
    n_events_per_class = np.array([(group_class == k).sum() for k in range(K)],
                                    dtype=float)
    event_share = n_events_per_class / n_events_per_class.sum()
    actor_class_arr = np.array([actor_class_map[a] for a in actors])
    n_actors_per_class = np.array([(actor_class_arr == k).sum() for k in range(K)],
                                     dtype=float)
    actor_share = n_actors_per_class / n_actors_per_class.sum()

    # (b) Actor-weighted vs event-weighted vs pooled --------------------
    actor_weighted_mean = (class_betas * actor_share[None, :]).sum(axis=1)
    event_weighted_mean = (class_betas * event_share[None, :]).sum(axis=1)

    # (c) Counterfactual pooled estimate at equal class proportions ------
    # Reweight each event so that each class contributes the target share
    # of total weight. Target = equal 1/K per class.
    target_share = np.ones(K) / K
    # current event share by class = event_share
    # weight per group = target_share[class] / event_share[class]
    cf_weights = np.zeros(cd.G)
    for k in range(K):
        if event_share[k] > 0:
            cf_weights[group_class == k] = target_share[k] / event_share[k]
        else:
            cf_weights[group_class == k] = 0.0
    # normalize so total weight = G (so log-lik magnitudes are comparable)
    cf_weights *= cd.G / cf_weights.sum()
    cf_pooled_beta, _ = fit_pooled_with_group_weights(cd, cf_weights)

    # Print diagnostic
    print(f"\n=== {label} cancellation diagnostic ===", flush=True)
    print(f"  K classes: {K}; n events: {cd.G:,}; n actors: {cd.D}", flush=True)
    print("  actor shares:  " + ", ".join(f"{x:.3f}" for x in actor_share), flush=True)
    print("  event shares:  " + ", ".join(f"{x:.3f}" for x in event_share), flush=True)
    print(f"  predictors: {pred_names}", flush=True)
    for j, n in enumerate(pred_names):
        cb = class_betas[j]
        print(f"  --- {n} ---", flush=True)
        print(f"    class-conditional: " + ", ".join(f"{x:+.3f}" for x in cb), flush=True)
        print(f"    actor-weighted mean: {actor_weighted_mean[j]:+.3f}", flush=True)
        print(f"    event-weighted mean: {event_weighted_mean[j]:+.3f}", flush=True)
        print(f"    pooled MLE:          {pooled_beta[j]:+.3f}", flush=True)
        print(f"    counterfactual (equal-share reweighted) pooled: {cf_pooled_beta[j]:+.3f}", flush=True)

    # Save to csv
    rows = []
    for j, n in enumerate(pred_names):
        rows.append(dict(
            component=label, predictor=n,
            **{f"class{k}_share_actor": actor_share[k] for k in range(K)},
            **{f"class{k}_share_event": event_share[k] for k in range(K)},
            **{f"class{k}_beta": class_betas[j, k] for k in range(K)},
            pooled_mle=pooled_beta[j],
            actor_weighted_mean=actor_weighted_mean[j],
            event_weighted_mean=event_weighted_mean[j],
            counterfactual_pooled_equal_share=cf_pooled_beta[j],
        ))
    out_df = pd.DataFrame(rows)
    header = not os.path.exists(out_path)
    out_df.to_csv(out_path, mode='a', header=header, index=False)
    return out_df


# =========================================================================
# §7 GitHub
# =========================================================================

def run_section7():
    OUT = "section7_outputs"
    print("\n##################################################", flush=True)
    print("# Section 7 (GitHub) cancellation diagnostics", flush=True)
    print("##################################################", flush=True)

    d = pd.read_pickle(f"{OUT}/oss_data.pkl")
    fits = pd.read_pickle(f"{OUT}/phase3_fits.pkl")
    pooled = pd.read_pickle(f"{OUT}/phase2_pooled.pkl")
    K = 4
    fit = fits[K]

    # Build actor universe and hard-class map (same construction as phase3)
    choice_rows = d["choice_rows"]
    init_rows = d["init_rows"]
    all_actors = sorted(set(choice_rows.contributor.unique())
                        | set(init_rows.contributor.unique()))
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}
    resp = fit.responsibilities
    hard = resp.argmax(axis=1)
    actor_class_map = {a: int(hard[actor_to_idx[a]]) for a in all_actors}

    out_path = f"{OUT}/cancellation_diag.csv"
    if os.path.exists(out_path):
        os.remove(out_path)

    # CHOICE side
    CHOICE_PREDS = ["actor_prior_on_target", "others_recent_on_target", "target_age_days"]
    run_cancellation_diag(
        label="choice", rows_df=choice_rows, pred_names=CHOICE_PREDS,
        group_col="event_id", chosen_col="chosen",
        contributor_col="contributor",
        actor_class_map=actor_class_map,
        pooled_beta=pooled["pooled_beta_choice"],
        class_betas=fit.betas, pi=fit.pi, out_path=out_path,
    )

    # INIT side (no tenure, per §5.7 respecification)
    INIT_PREDS = ["actor_log_total", "actor_log_recent"]
    run_cancellation_diag(
        label="init", rows_df=init_rows, pred_names=INIT_PREDS,
        group_col="event_id", chosen_col="is_initiator",
        contributor_col="contributor",
        actor_class_map=actor_class_map,
        pooled_beta=pooled["pooled_beta_init"],
        class_betas=fit.alphas, pi=fit.pi, out_path=out_path,
    )
    print(f"\nSaved {out_path}", flush=True)


# =========================================================================
# §8 Wikipedia
# =========================================================================

def run_section8():
    OUT = "section8_outputs"
    print("\n##################################################", flush=True)
    print("# Section 8 (Wikipedia) cancellation diagnostics", flush=True)
    print("##################################################", flush=True)

    fits = pd.read_pickle(f"{OUT}/phase3_fits.pkl")
    pooled = pd.read_pickle(f"{OUT}/phase3_pooled.pkl")
    choice_rows = pd.read_parquet(f"{OUT}/choice_rows.parquet")
    init_rows = pd.read_parquet(f"{OUT}/init_rows.parquet")
    K = 4
    fit = fits[K]

    # Editor universe
    all_editors = sorted(set(choice_rows.contributor.unique())
                          | set(init_rows.contributor.unique()))
    editor_to_idx = {a: i for i, a in enumerate(all_editors)}
    resp = fit.responsibilities
    hard = resp.argmax(axis=1)
    actor_class_map = {a: int(hard[editor_to_idx[a]]) for a in all_editors}

    out_path = f"{OUT}/cancellation_diag.csv"
    if os.path.exists(out_path):
        os.remove(out_path)

    # Need to know the predictor names used in §8 -- check phase2 setup
    # In §8 the columns are z_actor_prior_on_article, etc.
    CHOICE_PREDS = ["actor_prior_on_article", "others_recent_on_article", "article_age_days"]
    run_cancellation_diag(
        label="choice", rows_df=choice_rows, pred_names=CHOICE_PREDS,
        group_col="event_id", chosen_col="chosen",
        contributor_col="contributor",
        actor_class_map=actor_class_map,
        pooled_beta=pooled["pooled_beta_choice"],
        class_betas=fit.betas, pi=fit.pi, out_path=out_path,
    )

    INIT_PREDS = ["actor_log_total", "actor_log_recent"]
    run_cancellation_diag(
        label="init", rows_df=init_rows, pred_names=INIT_PREDS,
        group_col="event_id", chosen_col="is_initiator",
        contributor_col="contributor",
        actor_class_map=actor_class_map,
        pooled_beta=pooled["pooled_beta_init"],
        class_betas=fit.alphas, pi=fit.pi, out_path=out_path,
    )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "section8":
        run_section8()
    elif len(sys.argv) > 1 and sys.argv[1] == "section7":
        run_section7()
    else:
        run_section7()
        run_section8()
