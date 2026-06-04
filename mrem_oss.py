"""
mrem_oss.py

OSS data prep, post-hoc diagnostics, and main runner for the
Python MREM port. Implements the same respec (1B + 2C + 3B) as
the R script and the same diagnostic set:
  - K=1 sanity check
  - Regime conflation (K=1 vs K*)
  - Counterfactual prediction divergence (Claim 1)
  - Cross-repo class share stability
  - Within-actor split-half consistency
"""

from __future__ import annotations
import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mrem_core import (
    CondLogitData, group_offsets, fit_pooled_init,
    run_em_multistart, fit_summary, count_params_two_part,
    cond_logit_loglik_per_group, MREMFit,
)

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

CHOICE_PATH = "oss_dev_pr_choice_dataset_burnin.parquet"
EVENTS_PATH = "oss_dev_pr_events_with_histories_burnin.parquet"
OUT_DIR = "py_outputs_mrem"

# After respec
CHOICE_PREDICTORS_BASE = [
    "s03_dev_focus_halflife7d",
    "s06_pr_popularity_halflife7d",
    "s07_has_history",
    "s07_recency_active",
    "social_novelty",
    "s11_two_path_halflife7d",
    "log1p_pr_age_burnin_sec",
    # v4: sign-flip-capable pattern-shift features for dispositional detection
    "is_late_thread_phase",      # thread_events_before > 4
    "is_familiar_repo_to_dev",   # dev_repo_events_before > 4
]
INIT_PREDICTORS_BASE = [
    "s02_dev_degree_halflife7d",
    "s16_inter_event_time_sec",
    "s19_repo_familiarity_halflife7d",
    "s21_cross_project_events_halflife7d",
    "dev_global_events_before",
    "is_off_hours",
    # v4: replaced same_day_return (24h window) with is_burst_event (6h window)
    # for sharper bursty-vs-steady contrast
    "is_burst_event",
    # v4: cross-repo activity binary, sign-flip potential between specialists vs cross-pollinators
    "cross_repo_active_recent",
    "s17_dow_sin", "s17_dow_cos",
]
# log1p applied to these BEFORE standardization (matches R)
CHOICE_LOG1P = ["s06_pr_popularity_halflife7d", "s11_two_path_halflife7d"]
INIT_LOG1P = [
    "s02_dev_degree_halflife7d",
    "s16_inter_event_time_sec",
    "s19_repo_familiarity_halflife7d",
    "s21_cross_project_events_halflife7d",
    "dev_global_events_before",
]

K_VALUES = [1, 2, 3, 4, 5]
N_STARTS = 4
RIDGE = 1e-4
INIT_NOISE_SD = 0.20
MAX_ITER = 150
TOL = 1e-6
SEED = 123


# ---------------------------------------------------------------------
# Standardization helpers
# ---------------------------------------------------------------------

def safe_scale(x: np.ndarray) -> np.ndarray:
    s = np.std(x)
    if s == 0 or np.isnan(s):
        return np.zeros_like(x, dtype=float)
    return (x - np.mean(x)) / s


def safe_scale_subset(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Standardize using mean/sd computed only on rows where mask is True;
    rows where mask is False are set to 0."""
    out = np.zeros_like(x, dtype=float)
    if mask.sum() == 0:
        return out
    sub = x[mask].astype(float)
    s = np.std(sub)
    m = np.mean(sub)
    if s == 0 or np.isnan(s):
        return out
    out[mask] = (sub - m) / s
    return out


# ---------------------------------------------------------------------
# Respec (1B, 2C, 3B)
# ---------------------------------------------------------------------

def respec_choice(choice_df: pd.DataFrame) -> pd.DataFrame:
    """Apply 1B (active-centered recency interaction) + 2C (social_novelty)
    plus v4 sign-flip-capable pattern features."""
    df = choice_df.copy()
    has_hist = (df["dt_since_thread_last_sec"] > 0).astype(int)
    df["s07_has_history"] = has_hist
    log_dt = np.where(
        has_hist == 1,
        np.log(df["dt_since_thread_last_sec"].clip(lower=1e-9)),
        np.nan
    )
    mean_active = np.nanmean(log_dt)
    sd_active = np.nanstd(log_dt)
    df["s07_recency_active"] = np.where(
        has_hist == 1,
        (log_dt - mean_active) / sd_active,
        0.0
    )
    df["social_novelty"] = np.where(
        (has_hist == 1) & (df["prior_collaborators_in_thread"] == 0),
        1, 0
    ).astype(int)
    # v4: pattern-shift binaries with sign-flip potential
    # is_late_thread_phase: alternative thread is past upper-quartile age (4 prior events)
    # Maintainers may prefer late-phase (closing/merging); newcomers may prefer early.
    df["is_late_thread_phase"] = (df["thread_events_before"] > 4).astype(int)
    # is_familiar_repo_to_dev: alternative is in a repo where dev has substantial prior history
    # Specialists prefer familiar; cross-pollinators prefer unfamiliar.
    df["is_familiar_repo_to_dev"] = (df["dev_repo_events_before"] > 4).astype(int)
    return df


def respec_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """v4 init-side features:
       - is_off_hours: 1 if event hour is outside 8-18 (UTC); replaces hour_sin/cos.
       - is_burst_event: 1 if dev's previous global event was within the last 6h
                         (sharper bursty signal than 24h same_day_return).
       - cross_repo_active_recent: 1 if dev has been active in another repo
                                   recently (s21_cross_project_repos_raw > 0).
       Also retains tenure_nonentrant and same_day_return as columns (not in
       predictor base) for archive comparison.
    """
    df = events_df.copy()
    # legacy: tenure_nonentrant (kept for archive scripts; not in INIT_PREDICTORS_BASE)
    log_tenure = np.log1p(df["dev_tenure_burnin_sec"].clip(lower=0))
    mask_nonentrant = (df["new_entrant"] == 0).values
    df["tenure_nonentrant"] = safe_scale_subset(log_tenure.values, mask_nonentrant)
    # is_off_hours
    hours = pd.to_datetime(df["event_datetime"], utc=True).dt.hour
    df["is_off_hours"] = ((hours < 8) | (hours >= 18)).astype(int)
    # legacy: same_day_return (kept for archive scripts)
    dt = df["dev_dt_since_last_sec"].fillna(np.inf)
    df["same_day_return"] = (dt < 86400).astype(int)
    # v4: is_burst_event = previous event within 6h (sharper bursty signature)
    df["is_burst_event"] = (dt < 21600).astype(int)
    # v4: cross_repo_active_recent
    df["cross_repo_active_recent"] = (df["s21_cross_project_repos_raw"] > 0).astype(int)
    return df


def add_log1p_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df["log1p_" + c] = np.log1p(df[c].clip(lower=0))
    return df


def expand_predictor_names(base: list[str], log1p_vars: list[str]) -> list[str]:
    out = []
    for v in base:
        if v in log1p_vars:
            out.append("log1p_" + v)
        else:
            out.append(v)
    return out


# ---------------------------------------------------------------------
# Building CondLogitData
# ---------------------------------------------------------------------

def build_choice_data(choice_df: pd.DataFrame,
                      common_devs: list[str],
                      dev_levels: list[str]) -> tuple[CondLogitData, pd.DataFrame]:
    df = add_log1p_cols(choice_df, CHOICE_LOG1P + ["pr_age_burnin_sec"])
    pred_names = expand_predictor_names(CHOICE_PREDICTORS_BASE, CHOICE_LOG1P)
    needed = ["choice_id", "developer", "y"] + pred_names
    df = df[needed].dropna()
    df = df[df["developer"].isin(common_devs)]
    # require choice sets with exactly one chosen alt
    g = df.groupby("choice_id")["y"].sum()
    keep_choice = g.index[g == 1]
    df = df[df["choice_id"].isin(keep_choice)]
    df = df.sort_values(["choice_id"]).reset_index(drop=True)
    # standardize per column (over all rows after filtering)
    X = df[pred_names].values.astype(float)
    for j in range(X.shape[1]):
        X[:, j] = safe_scale(X[:, j])
    # compact integer ids
    cid = pd.Categorical(df["choice_id"], categories=df["choice_id"].unique(), ordered=True).codes
    dev2idx = {d: i for i, d in enumerate(dev_levels)}
    dev_per_row = df["developer"].map(dev2idx).values
    df["choice_index"] = cid
    df["dev_index"] = dev_per_row

    offsets = group_offsets(cid)
    chosen_idx_per_group = np.zeros(len(offsets) - 1, dtype=int)
    y_arr = df["y"].values
    for g_i in range(len(offsets) - 1):
        s, e = offsets[g_i], offsets[g_i + 1]
        local = np.where(y_arr[s:e] == 1)[0]
        chosen_idx_per_group[g_i] = s + local[0]
    group_dev = np.zeros(len(offsets) - 1, dtype=int)
    for g_i in range(len(offsets) - 1):
        group_dev[g_i] = dev_per_row[offsets[g_i]]

    cdata = CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx_per_group,
        group_dev=group_dev,
        n_groups=len(offsets) - 1, n_predictors=X.shape[1],
        n_devs=len(dev_levels),
        predictor_names=pred_names,
    )
    return cdata, df


def build_init_data(events_df: pd.DataFrame,
                    common_devs: list[str],
                    dev_levels: list[str]) -> tuple[CondLogitData, pd.DataFrame]:
    """Initiation data: matches R logic.

    For each event m sorted by (repo, time), the risk set is the set of devs
    previously active in repo_m, plus the current actor if not yet seen.
    Each candidate's predictor vector is their LAST observed event-level
    standardized predictor vector in repo_m up through event m. The current
    actor's predictor is event m's row (since they're "current" at m).

    Standardization is done event-level FIRST (across all events), then
    risk-set rows pull from the standardized event-level matrix.
    """
    df = add_log1p_cols(events_df, INIT_LOG1P)
    pred_names = expand_predictor_names(INIT_PREDICTORS_BASE, INIT_LOG1P)
    needed = ["repo", "developer", "event_datetime"] + pred_names
    df = df[needed].dropna()
    df = df[df["developer"].isin(common_devs)]
    df = df.sort_values(["repo", "event_datetime"]).reset_index(drop=True)
    # standardize event-level (one row per event)
    X_evt = df[pred_names].values.astype(float)
    for j in range(X_evt.shape[1]):
        X_evt[:, j] = safe_scale(X_evt[:, j])

    repos = df["repo"].values
    devs = df["developer"].values
    n_evt = len(df)

    # For each (repo, dev), track the row index of their last event in that repo.
    # last_row[(repo, dev)] = m  (the most recent event m of dev in repo as of now)
    # We process events in order; at event m, BEFORE adding m, the prior risk set
    # uses last_row entries for this repo from devs other than the current actor.
    # Then we add m to last_row[(repo, current dev)].
    last_row_in_repo: dict[str, dict[str, int]] = {}

    rows_event_idx = []
    rows_dev_idx = []
    rows_predrow = []  # which event-level row to use for this candidate
    rows_chosen = []

    dev2idx = {d: i for i, d in enumerate(dev_levels)}

    for m in range(n_evt):
        repo = repos[m]
        cur = devs[m]
        prior = last_row_in_repo.get(repo, {})
        # build risk set: prior devs + current (if not yet present)
        risk = list(prior.keys())
        if cur not in prior:
            risk.append(cur)
        for d in risk:
            rows_event_idx.append(m)
            rows_dev_idx.append(dev2idx[d])
            if d == cur:
                rows_predrow.append(m)
                rows_chosen.append(1)
            else:
                rows_predrow.append(prior[d])
                rows_chosen.append(0)
        # update prior to include this event's row for current actor
        if repo not in last_row_in_repo:
            last_row_in_repo[repo] = {}
        last_row_in_repo[repo][cur] = m

    rows_event_idx = np.array(rows_event_idx, dtype=int)
    rows_dev_idx = np.array(rows_dev_idx, dtype=int)
    rows_predrow = np.array(rows_predrow, dtype=int)
    rows_chosen = np.array(rows_chosen, dtype=int)

    # Sanity: each event must have exactly one chosen row
    grp_chosen = np.bincount(rows_event_idx, weights=rows_chosen, minlength=n_evt)
    valid_evts = np.where(grp_chosen == 1)[0]
    keep = np.isin(rows_event_idx, valid_evts)
    rows_event_idx = rows_event_idx[keep]
    rows_dev_idx = rows_dev_idx[keep]
    rows_predrow = rows_predrow[keep]
    rows_chosen = rows_chosen[keep]

    # Compact event indices
    new_codes = pd.Categorical(rows_event_idx, ordered=True).codes.astype(int)
    # Pull predictor rows from standardized event-level matrix
    X = X_evt[rows_predrow, :]

    offsets = group_offsets(new_codes)
    chosen_idx_per_group = np.zeros(len(offsets) - 1, dtype=int)
    for g_i in range(len(offsets) - 1):
        s, e = offsets[g_i], offsets[g_i + 1]
        local = np.where(rows_chosen[s:e] == 1)[0]
        chosen_idx_per_group[g_i] = s + local[0]
    group_dev = rows_dev_idx[chosen_idx_per_group]

    idata = CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx_per_group,
        group_dev=group_dev,
        n_groups=len(offsets) - 1, n_predictors=X.shape[1],
        n_devs=len(dev_levels),
        predictor_names=pred_names,
    )
    return idata, df


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def print_k1_sanity(fit1: MREMFit) -> None:
    print("\n--- K=1 SANITY CHECK ---")
    print("If any standardized coefficient has |coef| > 5, the issue is")
    print("specification, not mixture degeneracy.\n")
    print("Initiation coefficients:")
    for name, val in zip(fit1.init_predictors, fit1.alphas[:, 0]):
        print(f"  {name:40s} {val:+.3f}")
    print("\nChoice coefficients:")
    for name, val in zip(fit1.choice_predictors, fit1.betas[:, 0]):
        print(f"  {name:40s} {val:+.3f}")
    max_a = float(np.max(np.abs(fit1.alphas)))
    max_b = float(np.max(np.abs(fit1.betas)))
    print(f"\nMax |init coef|   = {max_a:.3f}")
    print(f"Max |choice coef| = {max_b:.3f}")
    if max(max_a, max_b) > 5:
        print("WARNING: large coefficient at K=1.")
    else:
        print("OK: K=1 coefficients in plausible range.")


def regime_conflation(fit1: MREMFit, fitK: MREMFit, side: str,
                      betas1: np.ndarray, betasK: np.ndarray,
                      pi_K: np.ndarray, names: list[str]) -> pd.DataFrame:
    pooled = betas1[:, 0]
    weighted_avg = betasK @ pi_K
    regime_min = betasK.min(axis=1)
    regime_max = betasK.max(axis=1)
    regime_spread = regime_max - regime_min
    abs_min_regime = np.min(np.abs(betasK), axis=1)
    abs_max_regime = np.max(np.abs(betasK), axis=1)
    sign_disagree = []
    for i, p in enumerate(pooled):
        if abs(p) < 1e-6:
            sign_disagree.append(False); continue
        flips = ((np.sign(betasK[i, :]) != np.sign(p)) &
                 (np.abs(betasK[i, :]) > 0.05))
        sign_disagree.append(bool(flips.any()))
    attenuated = np.abs(pooled) < (abs_min_regime - 0.05)
    amplified = np.abs(pooled) > (abs_max_regime + 0.05)
    df = pd.DataFrame(dict(
        side=side, term=names,
        pooled_K1=np.round(pooled, 3),
        weighted_avg_KK=np.round(weighted_avg, 3),
        diff_pooled_vs_avg=np.round(pooled - weighted_avg, 3),
        regime_min=np.round(regime_min, 3),
        regime_max=np.round(regime_max, 3),
        regime_spread=np.round(regime_spread, 3),
        sign_disagree=sign_disagree,
        attenuated=attenuated,
        amplified=amplified,
    ))
    return df


def counterfactual_divergence(choice: CondLogitData, fitK: MREMFit,
                              n_sample: int = 2000, seed: int = 42) -> dict:
    """Sample choice sets; under each archetype, compute argmax + softmax
    over the same alternatives. Report % disagreement and JS divergence."""
    K = fitK.K
    if K < 2:
        return {}
    rng = np.random.default_rng(seed)
    G = choice.G
    n = min(n_sample, G)
    idx = rng.choice(G, size=n, replace=False)
    argmax_by_class = np.full((n, K), -1, dtype=int)
    js = np.full(n, np.nan)
    valid_count = 0
    for i_local, g in enumerate(idx):
        s, e = choice.offsets[g], choice.offsets[g + 1]
        Xc = choice.X[s:e, :]
        n_alt = e - s
        if n_alt < 2: continue
        probs = np.zeros((n_alt, K))
        for k in range(K):
            eta = Xc @ fitK.betas[:, k]
            eta -= eta.max()
            p = np.exp(eta); p /= p.sum()
            probs[:, k] = p
            argmax_by_class[i_local, k] = int(p.argmax())
        m = probs.mean(axis=1, keepdims=True)
        kl_terms = np.zeros(K)
        for k in range(K):
            pk = np.clip(probs[:, k:k+1], 1e-12, 1.0)
            mm = np.clip(m, 1e-12, 1.0)
            kl_terms[k] = float(np.sum(probs[:, k] * (np.log(pk[:, 0]) - np.log(mm[:, 0]))))
        js[i_local] = kl_terms.mean()
        valid_count += 1
    valid_mask = argmax_by_class[:, 0] >= 0
    if not valid_mask.any(): return {"pct_disagree": np.nan, "mean_js": np.nan}
    distinct_per_set = np.array([
        len(set(row)) for row in argmax_by_class[valid_mask]
    ])
    pct_disagree = 100.0 * (distinct_per_set > 1).mean()
    return dict(
        pct_disagree=pct_disagree,
        mean_js=float(np.nanmean(js)),
        log_K=float(np.log(K)),
        n_valid=int(valid_mask.sum()),
    )


def cross_repo_shares(fitK: MREMFit, init_df: pd.DataFrame,
                      dev_levels: list[str]) -> pd.DataFrame:
    """For repos with >= 50 events, compute share of events from each class."""
    K = fitK.K
    if K < 2: return pd.DataFrame()
    class_assign = fitK.responsibilities.argmax(axis=1) + 1  # 1..K
    dev2class = dict(zip(dev_levels, class_assign))
    df = init_df.copy()
    df["assigned_class"] = df["developer"].map(dev2class)
    df = df[df["assigned_class"].notna()]
    repo_counts = df.groupby("repo").size()
    big_repos = repo_counts.index[repo_counts >= 50]
    df = df[df["repo"].isin(big_repos)]
    if df.empty: return pd.DataFrame()
    shares = (df.groupby(["repo", "assigned_class"]).size()
                .unstack(fill_value=0))
    shares = shares.div(shares.sum(axis=1), axis=0)
    shares.columns = [f"share_class_{int(c)}" for c in shares.columns]
    return shares.reset_index()


def split_half_consistency(fit_k: MREMFit,
                           choice: CondLogitData, init: CondLogitData,
                           min_events: int = 6) -> dict:
    """For each developer with >= min_events total, split events by index
    into early/late halves; argmax-classify each half."""
    K = fit_k.K
    if K < 2: return {}
    D = choice.D
    # per-group per-class log-lik (precomputed once)
    ll_choice = np.zeros((choice.G, K))
    ll_init = np.zeros((init.G, K))
    for k in range(K):
        ll_choice[:, k] = cond_logit_loglik_per_group(
            fit_k.betas[:, k], choice.X, choice.offsets, choice.chosen_idx)
        ll_init[:, k] = cond_logit_loglik_per_group(
            fit_k.alphas[:, k], init.X, init.offsets, init.chosen_idx)
    # group dev assignments
    dev_choices = [np.where(choice.group_dev == d)[0] for d in range(D)]
    dev_inits = [np.where(init.group_dev == d)[0] for d in range(D)]
    early_class = np.full(D, -1)
    late_class = np.full(D, -1)
    for d in range(D):
        cids = dev_choices[d]
        eids = dev_inits[d]
        total = len(cids) + len(eids)
        if total < min_events: continue
        nc = len(cids); ne = len(eids)
        cids_e = cids[:nc//2]; cids_l = cids[nc//2:]
        eids_e = eids[:ne//2]; eids_l = eids[ne//2:]
        ll_e = np.zeros(K); ll_l = np.zeros(K)
        for k in range(K):
            ll_e[k] = (ll_choice[cids_e, k].sum() if len(cids_e) else 0) + \
                      (ll_init[eids_e, k].sum() if len(eids_e) else 0)
            ll_l[k] = (ll_choice[cids_l, k].sum() if len(cids_l) else 0) + \
                      (ll_init[eids_l, k].sum() if len(eids_l) else 0)
        early_class[d] = int(ll_e.argmax())
        late_class[d] = int(ll_l.argmax())
    valid = (early_class >= 0) & (late_class >= 0)
    if not valid.any(): return {}
    agreement = float((early_class[valid] == late_class[valid]).mean())
    cross = pd.crosstab(early_class[valid], late_class[valid],
                        rownames=["early"], colnames=["late"])
    return dict(agreement=agreement, n_valid=int(valid.sum()),
                crosstab=cross)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading parquet ...")
    choice_df = pq.read_table(CHOICE_PATH).to_pandas()
    events_df = pq.read_table(EVENTS_PATH).to_pandas()

    print("Applying respec (1B + 2C + 3B) ...")
    choice_df = respec_choice(choice_df)
    events_df = respec_events(events_df)

    # Pre-fit collinearity diagnostics
    print("\n--- pre-fit collinearity diagnostics ---")
    pred_names_c = expand_predictor_names(CHOICE_PREDICTORS_BASE, CHOICE_LOG1P)
    tmp = add_log1p_cols(choice_df, CHOICE_LOG1P + ["pr_age_burnin_sec"])
    cm = tmp[pred_names_c].dropna().corr().round(3)
    print("Choice predictor correlations:\n", cm)
    pred_names_i = expand_predictor_names(INIT_PREDICTORS_BASE, INIT_LOG1P)
    tmp_e = add_log1p_cols(events_df, INIT_LOG1P)
    im = tmp_e[pred_names_i].dropna().corr().round(3)
    print("\nInit predictor correlations:\n", im)

    # Align developers
    common_devs = sorted(set(choice_df["developer"]) & set(events_df["developer"]))
    print(f"\nCommon developers in both datasets: {len(common_devs)}")

    dev_levels = common_devs  # canonical ordering for both sides

    print("\nBuilding choice CondLogitData ...")
    choice_data, choice_dat = build_choice_data(choice_df, common_devs, dev_levels)
    print(f"  choice: {choice_data.G} sets, {choice_data.D} devs, "
          f"{choice_data.X.shape[0]} alt-rows, {choice_data.P} predictors")

    print("\nBuilding init CondLogitData ...")
    init_data, init_dat = build_init_data(events_df, common_devs, dev_levels)
    print(f"  init:   {init_data.G} events, {init_data.D} devs, "
          f"{init_data.X.shape[0]} cand-rows, {init_data.P} predictors")

    D_common = len(dev_levels)
    assert choice_data.D == D_common, f"choice.D={choice_data.D} vs common={D_common}"
    assert init_data.D == D_common, f"init.D={init_data.D} vs common={D_common}"

    print("\nFitting pooled (K=1) for warm-starts ...")
    pooled_beta, pooled_alpha = fit_pooled_init(choice_data, init_data, ridge=RIDGE)

    summaries = []
    fits: dict[int, MREMFit] = {}
    for K in K_VALUES:
        print(f"\n##############################################")
        print(f"FITTING K = {K}")
        print(f"##############################################")
        if K == 1:
            fit = run_em_multistart(choice_data, init_data, K=1,
                                    pooled_beta=pooled_beta,
                                    pooled_alpha=pooled_alpha,
                                    n_starts=1, ridge=RIDGE,
                                    max_iter=MAX_ITER, tol=TOL,
                                    init_noise_sd=0.0, seed=SEED, verbose=False)
        else:
            fit = run_em_multistart(choice_data, init_data, K=K,
                                    pooled_beta=pooled_beta,
                                    pooled_alpha=pooled_alpha,
                                    n_starts=N_STARTS, ridge=RIDGE,
                                    max_iter=MAX_ITER, tol=TOL,
                                    init_noise_sd=INIT_NOISE_SD, seed=SEED + K,
                                    verbose=False)
        fits[K] = fit
        s = fit_summary(fit, P_c=choice_data.P, P_i=init_data.P, D=choice_data.D)
        summaries.append(s)
        if K == 1:
            print_k1_sanity(fit)
        print(f"  K={K}: logLik={fit.obs_loglik:.2f}, BIC={s['BIC']:.2f}, "
              f"ICL={s['ICL']:.2f}, conv={fit.converged} "
              f"in {fit.n_iter} iter")
        # save coefs
        bdf = pd.DataFrame(fit.betas, index=choice_data.predictor_names,
                           columns=[f"class_{i+1}" for i in range(K)])
        bdf.to_csv(f"{OUT_DIR}/K{K}_choice_coefficients.csv")
        adf = pd.DataFrame(fit.alphas, index=init_data.predictor_names,
                           columns=[f"class_{i+1}" for i in range(K)])
        adf.to_csv(f"{OUT_DIR}/K{K}_init_coefficients.csv")
        pd.DataFrame({"class": [f"class_{i+1}" for i in range(K)],
                      "share": fit.pi}).to_csv(
            f"{OUT_DIR}/K{K}_class_shares.csv", index=False)

    summ_df = pd.DataFrame(summaries)
    summ_df.to_csv(f"{OUT_DIR}/fit_summary.csv", index=False)
    print("\n--- Fit summary across K ---")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(summ_df.to_string(index=False))

    # K* by ICL
    cand = summ_df[summ_df.K >= 2]
    if len(cand):
        k_star_icl = int(cand.loc[cand.ICL.idxmin(), "K"])
        k_star_bic = int(cand.loc[cand.BIC.idxmin(), "K"])
    else:
        k_star_icl = k_star_bic = 3
    print(f"\nK* by ICL = {k_star_icl}")
    print(f"K* by BIC = {k_star_bic}")

    # Regime conflation: K=1 vs K*
    if 1 in fits and k_star_icl in fits:
        f1, fK = fits[1], fits[k_star_icl]
        df_c = regime_conflation(f1, fK, "choice",
                                 f1.betas, fK.betas, fK.pi,
                                 choice_data.predictor_names)
        df_i = regime_conflation(f1, fK, "init",
                                 f1.alphas, fK.alphas, fK.pi,
                                 init_data.predictor_names)
        df_both = pd.concat([df_i, df_c], ignore_index=True)
        df_both.to_csv(f"{OUT_DIR}/regime_conflation_K1_vs_K{k_star_icl}.csv", index=False)
        print(f"\n--- Regime conflation: K=1 vs K={k_star_icl} ---")
        with pd.option_context("display.max_rows", None,
                               "display.width", 200):
            print(df_both.to_string(index=False))
        flagged = df_both[df_both.sign_disagree | df_both.attenuated | df_both.amplified]
        print(f"\nFLAGGED: {len(flagged)} / {len(df_both)} predictors show conflation evidence.")
        if len(flagged) == 0:
            print("WARNING: no conflation evidence; reframe is hollow.")
        elif len(flagged) < 3:
            print("CAUTION: thin demonstration.")
        else:
            print("OK: conflation framing has empirical traction.")

    # Run post-hoc for K* and K=3
    Ks_to_diagnose = []
    if k_star_icl in fits:
        Ks_to_diagnose.append(k_star_icl)
    if 3 in fits and 3 not in Ks_to_diagnose:
        Ks_to_diagnose.append(3)

    for K in Ks_to_diagnose:
        fit = fits[K]
        print(f"\n##############################################")
        print(f"POST-HOC DIAGNOSTICS for K = {K}")
        print(f"##############################################")
        ca = fit.responsibilities.argmax(axis=1)
        max_post = fit.responsibilities.max(axis=1)
        print(f"Class assignment counts: {np.bincount(ca, minlength=K).tolist()}")
        print(f"Class shares (pi): {np.round(fit.pi, 3).tolist()}")
        print(f"Avg max-posterior: {max_post.mean():.3f} (median {np.median(max_post):.3f})")

        # Claim 1: counterfactual divergence
        cf = counterfactual_divergence(choice_data, fit)
        if cf:
            print(f"\nClaim 1 (counterfactual divergence):")
            print(f"  argmax-disagree: {cf['pct_disagree']:.1f}%  "
                  f"(over {cf['n_valid']} sampled choice sets)")
            print(f"  mean JS divergence: {cf['mean_js']:.3f}  "
                  f"(upper bound = log(K) = {cf['log_K']:.2f})")
            if cf['pct_disagree'] < 10:
                print("  WARNING: Claim 1 is empirically thin.")
            elif cf['pct_disagree'] < 30:
                print("  CAUTION: Claim 1 defensible but not strong.")
            else:
                print("  OK: Claim 1 has empirical traction.")

        # Cross-repo class shares
        rs = cross_repo_shares(fit, init_dat, dev_levels)
        if not rs.empty:
            share_cols = [c for c in rs.columns if c.startswith("share_class_")]
            print(f"\nCross-repo class shares ({len(rs)} repos with >=50 events):")
            for c in share_cols:
                vals = rs[c]
                print(f"  {c}: mean={vals.mean():.3f}, sd={vals.std():.3f}, "
                      f"min={vals.min():.3f}, max={vals.max():.3f}")
            max_sd = max(rs[c].std() for c in share_cols)
            print(f"Max across-repo SD: {max_sd:.3f}")
            if max_sd > 0.20:
                print("  CAUTION: shares vary substantially across repos.")
            else:
                print("  OK: shares relatively stable across repos.")
            rs.to_csv(f"{OUT_DIR}/K{K}_repo_class_shares.csv", index=False)

        # Within-actor split-half
        sh = split_half_consistency(fit, choice_data, init_data)
        if sh:
            print(f"\nWithin-actor split-half:")
            print(f"  agreement = {sh['agreement']:.3f} over {sh['n_valid']} devs")
            print(f"  crosstab:\n{sh['crosstab']}")
            if sh['agreement'] < 0.55:
                print("  CAUTION: low within-actor stability.")
            elif sh['agreement'] < 0.75:
                print("  MIXED: moderate stability.")
            else:
                print("  OK: high within-actor stability.")

    print(f"\n\nTotal time: {time.time() - t0:.1f}s")
    print(f"Outputs in: {OUT_DIR}/")


if __name__ == "__main__":
    main()
