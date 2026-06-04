"""
Section 4 illustration: bot-vs-human mechanism divergence in GitHub event data.

Builds a choice-side conditional logit on the Chidambaram MSR 2023 dataset.
For each event in which an actor (bot or human) engages with an existing
issue or pull request, we construct a choice set comprising the chosen
target plus N sampled alternatives drawn from the same repository within
a recent window. We then fit:

  1. Pooled REM (no labels): the analyst's default specification.
  2. Pooled REM with Bot x X interactions: same sample, observed-label
     diagnostic for mechanism heterogeneity.
  3. Separate human-only and bot-only REMs: interpretability table.
  4. Event-balanced robustness: pooled REM with bot events down-sampled
     to match the human-event count.

Predictors (chosen to be theoretically distinct, not mechanically related):
  - actor_prior_on_target:           log1p of count of prior target-bearing
                                     events by THIS actor on THIS target before t.
  - others_recent_on_target:         log1p of count of target-bearing events on
                                     this target by anyone EXCEPT this actor in
                                     [t - 7d, t).
  - target_age_days:                 log1p of days since the target was first
                                     observed in the dataset (preferring
                                     "Opening issue" / "Opening pull request"
                                     where present).
  - target_opener_is_bot:            1 if target's earliest observed actor is
                                     a labeled bot, else 0.
  - actor_prior_same_repo_other:     log1p of count of prior target-bearing
                                     events by THIS actor in THIS repo on
                                     OTHER targets before t.

Standardization: predictors are standardized once on the full pooled choice-set
sample and the same means/SDs are applied to every fit. SEs are cluster-robust
at the actor level.
"""
from __future__ import annotations
import json, os, time, sys
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd

import mrem_core as mc
import scipy.optimize as so
def to_unix_seconds(date_col):
    """Robust int64 Unix seconds-since-epoch from a pandas datetime Series.
    Avoids the trap that astype(int64) // 10**9 only yields seconds for ns dtype;
    for us-precision dtypes the same expression silently gives kiloseconds."""
    import pandas as pd
    s = date_col
    if s.dt.tz is None:
        s = s.dt.tz_localize('UTC')
    epoch = pd.Timestamp('1970-01-01', tz='UTC')
    return (s - epoch).dt.total_seconds().astype('int64').values



# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
DATA_DIR = "chidambaram"
OUT_DIR = "section4_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Activities that imply an existing target (issue or PR).
# We filter to these for the choice-set construction.
TARGET_BEARING_ACTIVITIES = {
    "Commenting issue",
    "Commenting pull request",
    "Commenting pull request changes",
    "Closing issue",
    "Closing pull request",
    "Reviewing code",
}

# Activities that mark target creation. Used to compute target_age and
# target_opener with a true open date when present.
OPENING_ACTIVITIES = {
    "Opening issue",
    "Opening pull request",
}

# Risk-set construction
N_ALT_SAMPLE = 8           # alternatives per choice set (incl. chosen)
WINDOW_DAYS = 30           # alternatives drawn from this window in same repo
RECENT_WINDOW_DAYS = 7     # for others_recent_on_target predictor
MIN_ACTOR_EVENTS = 30      # only include actors with at least this many events
TOP_N_PER_GROUP = 50       # top-N humans and bots by event count after filter

RIDGE = 1e-4
SEED = 42

PREDICTOR_NAMES = [
    "actor_prior_on_target",
    "others_recent_on_target",
    "target_age_days",
    "target_opener_is_bot",
    "actor_prior_same_repo_other",
]

# ---------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------
def load_events():
    print("Loading human and bot activity files ...", flush=True)
    t0 = time.time()
    with open(f"{DATA_DIR}/human_activities.json") as f:
        human = json.load(f)
    with open(f"{DATA_DIR}/bot_activities.json") as f:
        bot = json.load(f)
    print(f"  human: {len(human):,} rows, bot: {len(bot):,} rows in {time.time()-t0:.1f}s", flush=True)
    return human, bot


def extract_target_record(rec, label):
    """Extract a normalized event record for any activity that touches a target.
    Returns dict with date, contributor, repo, target, activity, label, or None.
    target = (repo, kind, id) where kind in {issue, pr}.
    """
    target = None
    if "issue" in rec and rec["issue"]:
        tid = rec["issue"].get("id")
        if tid is not None:
            target = (rec["repository"], "issue", tid)
    if target is None and "pull_request" in rec and rec["pull_request"]:
        tid = rec["pull_request"].get("id")
        if tid is not None:
            target = (rec["repository"], "pr", tid)
    if target is None:
        return None
    try:
        d = datetime.fromisoformat(rec["date"].replace("Z", "+00:00"))
    except Exception:
        return None
    return dict(
        date=d, contributor=rec["contributor"], repo=rec["repository"],
        target=target, activity=rec.get("activity"), label=label,
    )


def build_full_target_events(human_raw, bot_raw):
    """All events that mention a target (any activity). Used to compute
    target opener, target age, and others_recent_on_target."""
    print("Normalizing ALL target-touching events (any activity) ...", flush=True)
    t0 = time.time()
    rows = []
    for r in human_raw:
        n = extract_target_record(r, "human")
        if n is not None:
            rows.append(n)
    for r in bot_raw:
        n = extract_target_record(r, "bot")
        if n is not None:
            rows.append(n)
    df = pd.DataFrame(rows)
    print(f"  target-touching events (any activity): {len(df):,} ({time.time()-t0:.1f}s)", flush=True)
    return df


def filter_target_bearing_top_actors(full_df):
    """Restrict to TARGET_BEARING_ACTIVITIES and keep top-N humans + top-N bots."""
    print("Restricting to target-bearing activities ...", flush=True)
    df = full_df[full_df.activity.isin(TARGET_BEARING_ACTIVITIES)].copy()
    print(f"  target-bearing events: {len(df):,}", flush=True)
    print(f"    human: {(df.label == 'human').sum():,}", flush=True)
    print(f"    bot:   {(df.label == 'bot').sum():,}", flush=True)

    counts = df.groupby(["contributor", "label"]).size().reset_index(name="n_events")
    counts = counts[counts.n_events >= MIN_ACTOR_EVENTS]
    print(f"  actors with >= {MIN_ACTOR_EVENTS} target-bearing events:", flush=True)
    print(f"    human: {(counts.label == 'human').sum()}", flush=True)
    print(f"    bot:   {(counts.label == 'bot').sum()}", flush=True)
    keep = []
    for label in ("human", "bot"):
        sub = counts[counts.label == label].sort_values("n_events", ascending=False)
        keep.append(sub.head(TOP_N_PER_GROUP)["contributor"].tolist())
    keep_set = set(keep[0]) | set(keep[1])
    df_filt = df[df.contributor.isin(keep_set)].copy().reset_index(drop=True)
    print(f"  after top-{TOP_N_PER_GROUP} per group: {len(df_filt):,} events", flush=True)
    print(f"    human events: {(df_filt.label == 'human').sum():,}", flush=True)
    print(f"    bot events:   {(df_filt.label == 'bot').sum():,}", flush=True)
    return df_filt


# ---------------------------------------------------------------------
# Risk-set construction (unchanged from prior version)
# ---------------------------------------------------------------------

def build_choice_sets(df, rng):
    """For each event, sample N_ALT_SAMPLE-1 alternative targets from the same
    repo within +/- WINDOW_DAYS, plus the chosen target."""
    print("Building choice sets ...", flush=True)
    t0 = time.time()
    df = df.sort_values("date").reset_index(drop=True)
    date_secs = to_unix_seconds(df["date"])

    print("  indexing by repo ...", flush=True)
    repo_indices = defaultdict(list)
    for i, repo in enumerate(df["repo"].values):
        repo_indices[repo].append(i)
    repo_sorted = {}
    for repo, idxs in repo_indices.items():
        idxs_arr = np.asarray(idxs)
        secs_arr = date_secs[idxs_arr]
        order = np.argsort(secs_arr)
        repo_sorted[repo] = (secs_arr[order], idxs_arr[order])
    print(f"  indexed {len(repo_sorted):,} repos in {time.time()-t0:.1f}s", flush=True)

    targets_arr = df["target"].values
    contribs = df["contributor"].values
    labels = df["label"].values
    repos = df["repo"].values

    rows = []
    skipped = 0
    n_total = len(df)
    win_secs = WINDOW_DAYS * 86400
    n_neg_target = N_ALT_SAMPLE - 1

    for idx in range(n_total):
        repo = repos[idx]
        t = int(date_secs[idx])
        chosen = targets_arr[idx]
        sorted_secs, sorted_idxs = repo_sorted[repo]
        lo = np.searchsorted(sorted_secs, t - win_secs, side="left")
        hi = np.searchsorted(sorted_secs, t + win_secs, side="right")
        cand_idxs = sorted_idxs[lo:hi]
        if len(cand_idxs) <= 1:
            skipped += 1
            continue
        cand_targets = targets_arr[cand_idxs]
        cand_unique = list({tt for tt in cand_targets if tt != chosen})
        if len(cand_unique) < 2:
            skipped += 1
            continue
        n_neg = min(n_neg_target, len(cand_unique))
        sel = rng.choice(len(cand_unique), size=n_neg, replace=False)
        alts = [cand_unique[i] for i in sel] + [chosen]
        rng.shuffle(alts)
        actor = contribs[idx]
        lbl = labels[idx]
        for a in alts:
            rows.append((idx, t, actor, lbl, repo, a, int(a == chosen)))
        if idx and idx % 25000 == 0:
            print(f"  built choice sets for {idx:,} / {n_total:,} events ({time.time()-t0:.1f}s)", flush=True)

    print(f"  skipped events without enough alternatives: {skipped:,}", flush=True)
    print(f"  total alt-rows after sampling: {len(rows):,}", flush=True)
    out = pd.DataFrame(rows, columns=[
        "event_id", "date_secs", "contributor", "label", "repo", "target", "chosen"
    ])
    return out


# ---------------------------------------------------------------------
# Target metadata: opener + first observed date
# ---------------------------------------------------------------------

def build_target_meta(full_df):
    """Compute, for each target, (first_date_secs, first_label).
    Prefer 'Opening issue' / 'Opening pull request' if present; otherwise the
    earliest observed event of any activity type for that target.
    """
    print("Computing target opener / age metadata ...", flush=True)
    t0 = time.time()
    secs = to_unix_seconds(full_df["date"])
    targets = full_df["target"].values
    labels = full_df["label"].values
    activities = full_df["activity"].values

    # First, find any explicit Opening * event per target (earliest if multiple)
    open_first = {}  # target -> (secs, label)
    for i in range(len(full_df)):
        if activities[i] in OPENING_ACTIVITIES:
            t = targets[i]
            s = int(secs[i]); l = labels[i]
            cur = open_first.get(t)
            if cur is None or s < cur[0]:
                open_first[t] = (s, l)

    # Earliest observed event per target across ALL activities
    any_first = {}
    for i in range(len(full_df)):
        t = targets[i]
        s = int(secs[i]); l = labels[i]
        cur = any_first.get(t)
        if cur is None or s < cur[0]:
            any_first[t] = (s, l)

    target_first_secs = {}
    target_first_label = {}
    n_with_open = 0
    for t in any_first.keys():
        if t in open_first:
            s, l = open_first[t]; n_with_open += 1
        else:
            s, l = any_first[t]
        target_first_secs[t] = s
        target_first_label[t] = l
    print(f"  unique targets: {len(target_first_secs):,}", flush=True)
    print(f"  targets with explicit Opening event: {n_with_open:,} "
          f"({n_with_open/max(1,len(target_first_secs)):.1%})", flush=True)
    print(f"  done ({time.time()-t0:.1f}s)", flush=True)
    return target_first_secs, target_first_label


# ---------------------------------------------------------------------
# Predictor computation (five orthogonal-by-construction predictors)
# ---------------------------------------------------------------------

def compute_predictors(events_df, choice_df, target_first_secs, target_first_label):
    """Compute the five predictors per alt-row.

    Inputs
    ------
    events_df : the filtered top-actor target-bearing event table (used for
                actor history and others_recent counts).
    choice_df : long-form choice rows (event_id, target, ...).
    target_first_secs / target_first_label : per-target metadata for opener
                and age (built from FULL event stream, any activity).
    """
    print("Computing five-predictor feature set ...", flush=True)
    t0 = time.time()
    rec_window = RECENT_WINDOW_DAYS * 86400

    # -----------------------------------------------------------------
    # Indexes from events_df (target-bearing only; top-actor filtered)
    # -----------------------------------------------------------------
    ev_secs = to_unix_seconds(events_df["date"])
    ev_targets = events_df["target"].values
    ev_actors = events_df["contributor"].values
    ev_repos = events_df["repo"].values

    # (target) -> sorted secs and matching actor list (for "others_recent" we
    # need to exclude focal actor)
    by_target = defaultdict(lambda: ([], []))  # target -> (secs_list, actors_list)
    for i in range(len(events_df)):
        secs_list, actors_list = by_target[ev_targets[i]]
        secs_list.append(ev_secs[i])
        actors_list.append(ev_actors[i])
    target_to_arrs = {}
    for tgt, (sl, al) in by_target.items():
        sa = np.asarray(sl, dtype=np.int64)
        order = np.argsort(sa)
        target_to_arrs[tgt] = (sa[order], np.asarray(al, dtype=object)[order])

    # (actor, target) -> sorted secs (for actor_prior_on_target)
    by_actor_target = defaultdict(list)
    for i in range(len(events_df)):
        by_actor_target[(ev_actors[i], ev_targets[i])].append(ev_secs[i])
    actor_target_to_secs = {}
    for k, lst in by_actor_target.items():
        a = np.asarray(lst, dtype=np.int64); a.sort()
        actor_target_to_secs[k] = a

    # (actor, repo) -> sorted secs (for actor_prior_same_repo_*)
    by_actor_repo = defaultdict(list)
    for i in range(len(events_df)):
        by_actor_repo[(ev_actors[i], ev_repos[i])].append(ev_secs[i])
    actor_repo_to_secs = {}
    for k, lst in by_actor_repo.items():
        a = np.asarray(lst, dtype=np.int64); a.sort()
        actor_repo_to_secs[k] = a

    print(f"  indexed events ({time.time()-t0:.1f}s)", flush=True)

    # -----------------------------------------------------------------
    # Per-row computation
    # -----------------------------------------------------------------
    n = len(choice_df)
    actor_prior_on_target = np.zeros(n, dtype=np.float64)
    others_recent_on_target = np.zeros(n, dtype=np.float64)
    target_age_days = np.zeros(n, dtype=np.float64)
    target_opener_is_bot = np.zeros(n, dtype=np.float64)
    actor_prior_same_repo_other = np.zeros(n, dtype=np.float64)

    cd_secs = choice_df["date_secs"].values.astype(np.int64)
    cd_targets = choice_df["target"].values
    cd_actors = choice_df["contributor"].values
    cd_repos = choice_df["repo"].values

    n_age_missing = 0
    for i in range(n):
        t = int(cd_secs[i])
        tgt = cd_targets[i]
        actor = cd_actors[i]
        repo = cd_repos[i]

        # actor_prior_on_target
        ds = actor_target_to_secs.get((actor, tgt))
        a_prior = int(np.searchsorted(ds, t, side="left")) if ds is not None else 0
        actor_prior_on_target[i] = a_prior

        # others_recent_on_target = events on this target in [t-7d, t) by anyone except focal actor
        arrs = target_to_arrs.get(tgt)
        if arrs is not None:
            secs_arr, actors_arr = arrs
            lo = int(np.searchsorted(secs_arr, t - rec_window, side="left"))
            hi = int(np.searchsorted(secs_arr, t, side="left"))
            if hi > lo:
                window_actors = actors_arr[lo:hi]
                others_recent_on_target[i] = int((window_actors != actor).sum())

        # target_age_days, target_opener_is_bot
        first_s = target_first_secs.get(tgt)
        if first_s is not None:
            age_days = max(0.0, (t - first_s) / 86400.0)
            target_age_days[i] = age_days
            target_opener_is_bot[i] = 1.0 if target_first_label.get(tgt) == "bot" else 0.0
        else:
            n_age_missing += 1

        # actor_prior_same_repo_other_targets
        ds_ar = actor_repo_to_secs.get((actor, repo))
        if ds_ar is not None:
            a_repo_prior = int(np.searchsorted(ds_ar, t, side="left"))
        else:
            a_repo_prior = 0
        actor_prior_same_repo_other[i] = max(0, a_repo_prior - a_prior)

        if i and i % 200000 == 0:
            print(f"  predictors {i:,} / {n:,} ({time.time()-t0:.1f}s)", flush=True)

    if n_age_missing:
        print(f"  WARNING: {n_age_missing:,} rows had no target metadata "
              f"(target absent from full event stream)", flush=True)

    # log1p for count predictors and target_age (keep target_opener_is_bot raw 0/1)
    choice_df = choice_df.copy()
    choice_df["actor_prior_on_target"] = np.log1p(actor_prior_on_target)
    choice_df["others_recent_on_target"] = np.log1p(others_recent_on_target)
    choice_df["target_age_days"] = np.log1p(target_age_days)
    choice_df["target_opener_is_bot"] = target_opener_is_bot
    choice_df["actor_prior_same_repo_other"] = np.log1p(actor_prior_same_repo_other)

    # also store the raw counts for diagnostics
    choice_df["_raw_actor_prior_on_target"] = actor_prior_on_target
    choice_df["_raw_others_recent_on_target"] = others_recent_on_target
    choice_df["_raw_target_age_days"] = target_age_days
    choice_df["_raw_actor_prior_same_repo_other"] = actor_prior_same_repo_other

    print(f"  done in {time.time()-t0:.1f}s", flush=True)
    return choice_df


# ---------------------------------------------------------------------
# Standardize predictors against the POOLED choice_df
# ---------------------------------------------------------------------

def fit_pooled_standardizer(choice_df, names):
    """Compute mean and SD per predictor on the pooled choice_df."""
    means = {}
    sds = {}
    for n in names:
        x = choice_df[n].values.astype(float)
        m = float(x.mean())
        s = float(x.std())
        if s == 0:
            s = 1.0
        means[n] = m
        sds[n] = s
    return means, sds


def standardize(choice_df, names, means, sds):
    """Return X (n_rows x n_preds) standardized using shared means/SDs."""
    X = np.zeros((len(choice_df), len(names)), dtype=float)
    for j, n in enumerate(names):
        X[:, j] = (choice_df[n].values - means[n]) / sds[n]
    return X


# ---------------------------------------------------------------------
# Build CondLogitData (no internal standardization; X passed in directly)
# ---------------------------------------------------------------------

def build_clogit_with_X(choice_df, X, predictor_names):
    """Build mrem_core.CondLogitData using a pre-standardized X aligned to
    choice_df's row ordering. Re-orders by event_id contiguously inside.
    """
    df = choice_df.copy().reset_index(drop=True)
    df["g"] = pd.Categorical(df["event_id"], ordered=True).codes
    sort_idx = np.argsort(df["g"].values, kind="mergesort")
    df = df.iloc[sort_idx].reset_index(drop=True)
    X = X[sort_idx]

    g = df["g"].values
    chosen = df["chosen"].values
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
    chosen_actors = df["dev_idx"].values
    group_dev = chosen_actors[chosen_idx]
    cd = mc.CondLogitData(
        X=X, offsets=offsets, chosen_idx=chosen_idx,
        group_dev=group_dev,
        n_groups=n_groups, n_predictors=X.shape[1], n_devs=len(actors),
        predictor_names=predictor_names,
    )
    return cd, df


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
    """Cluster-robust sandwich SEs at the actor level."""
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


# ---------------------------------------------------------------------
# Helper: print and collect a fit's coefficients
# ---------------------------------------------------------------------

def print_fit(name, cd, beta, se, ll):
    print(f"\n--- {name} ---", flush=True)
    print(f"  n_events={cd.G}, n_actors={cd.D}, logLik={ll:.2f}", flush=True)
    for n, b, s in zip(cd.predictor_names, beta, se):
        z = b / s if s > 0 else 0.0
        print(f"  {n:32s} {b:+.4f}  (SE {s:.4f}, z={z:+.2f})", flush=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    rng = np.random.default_rng(SEED)
    cache_path = f"{OUT_DIR}/choice_df.pkl"
    meta_cache_path = f"{OUT_DIR}/target_meta.pkl"
    full_cache_path = f"{OUT_DIR}/events_filtered.pkl"

    use_cache = (
        os.path.exists(cache_path)
        and os.path.exists(meta_cache_path)
        and os.path.exists(full_cache_path)
    )

    if use_cache:
        print(f"Loading cached choice_df from {cache_path}", flush=True)
        choice_df = pd.read_pickle(cache_path)
        target_meta = pd.read_pickle(meta_cache_path)
        target_first_secs = target_meta["first_secs"]
        target_first_label = target_meta["first_label"]
        events_filt = pd.read_pickle(full_cache_path)
    else:
        human_raw, bot_raw = load_events()
        full_df = build_full_target_events(human_raw, bot_raw)
        target_first_secs, target_first_label = build_target_meta(full_df)
        events_filt = filter_target_bearing_top_actors(full_df)
        del full_df, human_raw, bot_raw
        choice_df = build_choice_sets(events_filt, rng)
        events_filt.to_pickle(full_cache_path)
        choice_df.to_pickle(cache_path)
        pd.to_pickle({"first_secs": target_first_secs,
                       "first_label": target_first_label}, meta_cache_path)
        print(f"Cached choice_df, events_filt, target_meta", flush=True)

    # Compute or refresh predictors. We always recompute since this version
    # may have a different predictor set than what is in the cache.
    if not all(p in choice_df.columns for p in PREDICTOR_NAMES):
        choice_df = compute_predictors(events_filt, choice_df,
                                       target_first_secs, target_first_label)
        choice_df.to_pickle(cache_path)
        print(f"  predictors saved into {cache_path}", flush=True)
    else:
        print("Predictors already present in cached choice_df.", flush=True)

    # Diagnostics
    print(f"\nChoice-set summary:", flush=True)
    print(f"  events: {choice_df.event_id.nunique():,}", flush=True)
    print(f"  alt-rows: {len(choice_df):,}", flush=True)
    print(f"  human events: {choice_df.loc[choice_df.label=='human','event_id'].nunique():,}", flush=True)
    print(f"  bot events:   {choice_df.loc[choice_df.label=='bot','event_id'].nunique():,}", flush=True)

    # Predictor correlation
    print("\nPredictor correlations (all alt-rows):", flush=True)
    P_arr = choice_df[PREDICTOR_NAMES].values
    R = np.corrcoef(P_arr, rowvar=False)
    print("    " + "  ".join(f"{n[:14]:>14s}" for n in PREDICTOR_NAMES), flush=True)
    for i, n in enumerate(PREDICTOR_NAMES):
        print(f"  {n[:14]:>14s}  " + "  ".join(f"{R[i,j]:+14.3f}" for j in range(len(PREDICTOR_NAMES))), flush=True)

    # Standardize against pooled sample
    print("\nStandardizing predictors against pooled sample ...", flush=True)
    means, sds = fit_pooled_standardizer(choice_df, PREDICTOR_NAMES)
    for n in PREDICTOR_NAMES:
        print(f"  {n:32s} mean={means[n]:.4f}  sd={sds[n]:.4f}", flush=True)

    # ---- Pooled REM (no labels) ----
    X_pool = standardize(choice_df, PREDICTOR_NAMES, means, sds)
    cd_pool, _ = build_clogit_with_X(choice_df, X_pool, PREDICTOR_NAMES)
    beta_pool, ll_pool = fit_clogit(cd_pool)
    se_pool, _ = cluster_robust_se(cd_pool, beta_pool)
    print_fit("Pooled REM (no labels)", cd_pool, beta_pool, se_pool, ll_pool)

    # ---- Pooled REM with Bot x X interactions ----
    is_bot_alt = (choice_df["label"].values == "bot").astype(float)
    X_main = X_pool
    X_bot = X_pool * is_bot_alt[:, None]
    X_inter = np.hstack([X_main, X_bot])
    inter_names = list(PREDICTOR_NAMES) + [f"BotX_{n}" for n in PREDICTOR_NAMES]
    cd_inter, _ = build_clogit_with_X(choice_df, X_inter, inter_names)
    beta_inter, ll_inter = fit_clogit(cd_inter)
    se_inter, _ = cluster_robust_se(cd_inter, beta_inter)
    print_fit("Pooled REM with Bot x X interactions", cd_inter, beta_inter, se_inter, ll_inter)

    # ---- Human-only REM ----
    sub_h = choice_df[choice_df.label == "human"].copy()
    X_h = standardize(sub_h, PREDICTOR_NAMES, means, sds)
    cd_h, _ = build_clogit_with_X(sub_h, X_h, PREDICTOR_NAMES)
    beta_h, ll_h = fit_clogit(cd_h)
    se_h, _ = cluster_robust_se(cd_h, beta_h)
    print_fit("Human-only REM", cd_h, beta_h, se_h, ll_h)

    # ---- Bot-only REM ----
    sub_b = choice_df[choice_df.label == "bot"].copy()
    X_b = standardize(sub_b, PREDICTOR_NAMES, means, sds)
    cd_b, _ = build_clogit_with_X(sub_b, X_b, PREDICTOR_NAMES)
    beta_b, ll_b = fit_clogit(cd_b)
    se_b, _ = cluster_robust_se(cd_b, beta_b)
    print_fit("Bot-only REM", cd_b, beta_b, se_b, ll_b)

    # ---- Event-balanced robustness (down-sample bot events to human count) ----
    n_h_events = choice_df.loc[choice_df.label=='human','event_id'].nunique()
    bot_events = choice_df.loc[choice_df.label=='bot','event_id'].unique()
    rng_bal = np.random.default_rng(SEED + 1)
    bot_keep = rng_bal.choice(bot_events, size=n_h_events, replace=False)
    keep_events = set(choice_df.loc[choice_df.label=='human','event_id'].unique()) | set(bot_keep)
    bal = choice_df[choice_df.event_id.isin(keep_events)].copy()
    X_bal = standardize(bal, PREDICTOR_NAMES, means, sds)
    cd_bal, _ = build_clogit_with_X(bal, X_bal, PREDICTOR_NAMES)
    beta_bal, ll_bal = fit_clogit(cd_bal)
    se_bal, _ = cluster_robust_se(cd_bal, beta_bal)
    print_fit("Pooled REM (event-balanced 50/50; robustness)", cd_bal, beta_bal, se_bal, ll_bal)

    # -----------------------------------------------------------------
    # Build comparison tables
    # -----------------------------------------------------------------
    print("\n=================================================================", flush=True)
    print("MAIN: pooled vs class-conditional vs event-balanced REM (5 predictors)", flush=True)
    print("=================================================================", flush=True)
    rows = []
    for j, n in enumerate(PREDICTOR_NAMES):
        rows.append(dict(
            predictor=n,
            pooled_beta=beta_pool[j], pooled_se=se_pool[j],
            human_beta=beta_h[j], human_se=se_h[j],
            bot_beta=beta_b[j], bot_se=se_b[j],
            balanced_beta=beta_bal[j], balanced_se=se_bal[j],
            pooled_minus_human=beta_pool[j] - beta_h[j],
            pooled_minus_bot=beta_pool[j] - beta_b[j],
            human_minus_bot=beta_h[j] - beta_b[j],
        ))
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(f"{OUT_DIR}/coefficient_comparison.csv", index=False)

    # Interaction-model summary
    print("\n=================================================================", flush=True)
    print("INTERACTION MODEL: human main effects + (bot - human) interactions", flush=True)
    print("=================================================================", flush=True)
    P = len(PREDICTOR_NAMES)
    irows = []
    for j, n in enumerate(PREDICTOR_NAMES):
        irows.append(dict(
            predictor=n,
            human_main=beta_inter[j], human_main_se=se_inter[j],
            bot_minus_human=beta_inter[P+j], bot_minus_human_se=se_inter[P+j],
            implied_bot=beta_inter[j] + beta_inter[P+j],
        ))
    inter_df = pd.DataFrame(irows)
    print(inter_df.to_string(index=False), flush=True)
    inter_df.to_csv(f"{OUT_DIR}/interaction_summary.csv", index=False)

    print(f"\nSample composition:", flush=True)
    print(f"  pooled: {cd_pool.G} events ({cd_h.G} human + {cd_b.G} bot, "
          f"share bot = {cd_b.G/cd_pool.G:.3f})", flush=True)
    print(f"  event-balanced: {cd_bal.G} events", flush=True)

    # -----------------------------------------------------------------
    # Coefficient plot (matplotlib)
    # -----------------------------------------------------------------
    print("\nGenerating coefficient plot ...", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels_pretty = {
            "actor_prior_on_target": "Actor's prior engagement on target",
            "others_recent_on_target": "Others' recent activity on target (7d)",
            "target_age_days": "Target age (log days since opening)",
            "target_opener_is_bot": "Target opener is bot (0/1)",
            "actor_prior_same_repo_other": "Actor's prior in same repo, other targets",
        }
        y_offsets = {"Bot-only": 0.30, "Human-only": 0.00, "Pooled": -0.30}
        colors = {"Bot-only": "#d95f02", "Human-only": "#1b9e77", "Pooled": "#444444"}

        fig, ax = plt.subplots(figsize=(8, 4.0))
        y_base = 0
        for j, p in enumerate(PREDICTOR_NAMES):
            for which, b, s in [
                ("Bot-only", beta_b[j], se_b[j]),
                ("Human-only", beta_h[j], se_h[j]),
                ("Pooled", beta_pool[j], se_pool[j]),
            ]:
                y = y_base + y_offsets[which]
                ax.errorbar(b, y, xerr=1.96 * s, fmt='o', color=colors[which],
                            markersize=7, capsize=4, label=which if j == 0 else None)
            ax.text(-0.02, y_base, labels_pretty[p], ha='right', va='center',
                    fontsize=10, transform=ax.get_yaxis_transform())
            y_base += 1
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.7)
        ax.set_xlabel("Standardized coefficient on choice-side conditional logit (95% CI)")
        ax.set_yticks([])
        ax.set_ylim(-0.6, y_base - 0.4)
        handles, labels_l = ax.get_legend_handles_labels()
        ax.legend(handles, labels_l, loc='upper right', fontsize=9, frameon=True)
        plt.tight_layout()
        fig.savefig(f"{OUT_DIR}/coefficient_plot.pdf", bbox_inches="tight")
        fig.savefig(f"{OUT_DIR}/coefficient_plot.png", bbox_inches="tight", dpi=160)
        print(f"  saved {OUT_DIR}/coefficient_plot.pdf and .png", flush=True)
    except ImportError:
        print("  matplotlib not available; skipping plot", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
