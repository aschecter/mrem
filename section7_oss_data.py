"""
Section 7 (Study 2): full MREM validation on OSS GitHub trace data.

Phase 1: build the expanded sample and the dual-component dataset.

Inclusion criteria
------------------
All actors in the Chidambaram et al. (2023) dataset with at least 30
target-bearing events (i.e., comments, reviews, or closures of existing
issues / pull requests). No top-N restriction; the full 478 actors are
retained (277 humans + 201 bots based on the actor counts reported in
Section 4 sample diagnostics).

Outputs
-------
section7_outputs/oss_data.pkl, a single dict with:

  - events:        DataFrame of normalized target-bearing events (one row
                   per actual event), with date, contributor, label, repo,
                   target_id, activity
  - target_meta:   dict of (first_secs, first_label) per target, computed
                   over the FULL event stream (any activity) so that
                   target_age and target_opener can be defined when the
                   actual opening event exists in the dataset

  - choice_rows:   DataFrame of per-event choice rows (one event x up to
                   N_ALT_CHOICE alternatives, including the chosen target).
                   Columns: event_id, date_secs, contributor, label, repo,
                   target, chosen, actor_prior_on_target,
                   others_recent_on_target, target_age_days.

  - init_rows:     DataFrame of per-event initiation rows (one event x
                   actors at risk, including the observed initiator).
                   Columns: event_id, date_secs, contributor, label,
                   repo, is_initiator, actor_log_total, actor_log_recent,
                   actor_log_tenure.

Predictors (final, standardized columns prefixed `z_*`):
  Choice side
    z_actor_prior_on_target
    z_others_recent_on_target
    z_target_age_days
  Initiation side
    z_actor_log_total
    z_actor_log_recent
    z_actor_log_tenure

Standardization is computed on the pooled sample (means and SDs on the
full choice_rows / init_rows tables) and saved alongside the data so the
same constants can be applied to any subsample.
"""
from __future__ import annotations
import json, os, time
from collections import defaultdict
from datetime import datetime
import numpy as np
import pandas as pd


def to_unix_seconds(date_col):
    """Robust int64 Unix seconds-since-epoch from a pandas datetime Series.

    Works for any pandas precision (us, ns, ms) and tz-aware/naive columns.
    Avoids the trap that `.astype('int64') // 10**9` only yields seconds when
    the underlying dtype is ns; for us-precision dtypes the same expression
    silently gives kiloseconds.
    """
    s = date_col
    # Force tz-aware UTC so the subtraction is well-defined.
    if s.dt.tz is None:
        s = s.dt.tz_localize("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (s - epoch).dt.total_seconds().astype("int64").values

DATA_DIR = "chidambaram"
OUT_DIR = "section7_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# --- sample / construction config -------------------------------------
MIN_ACTOR_EVENTS = 30          # actor inclusion threshold
N_ALT_CHOICE = 8               # choice alternatives per event (incl. chosen)
WINDOW_CHOICE_DAYS = 30        # candidate window for choice alternatives
WINDOW_RECENT_DAYS = 7         # window for others_recent_on_target
N_ALT_INIT = 8                 # initiation actors per event (incl. observed)
WINDOW_INIT_ACTIVE_DAYS = 30   # actor must have an event in this window
WINDOW_ACTOR_RECENT_DAYS = 7   # window for actor recency predictor
SEED = 42

TARGET_BEARING_ACTIVITIES = {
    "Commenting issue",
    "Commenting pull request",
    "Commenting pull request changes",
    "Closing issue",
    "Closing pull request",
    "Reviewing code",
}
OPENING_ACTIVITIES = {"Opening issue", "Opening pull request"}


# ---------------------------------------------------------------------
# Load + normalize
# ---------------------------------------------------------------------
def load_raw():
    print("Loading human and bot activity files ...", flush=True)
    t0 = time.time()
    with open(f"{DATA_DIR}/human_activities.json") as f:
        human = json.load(f)
    with open(f"{DATA_DIR}/bot_activities.json") as f:
        bot = json.load(f)
    print(f"  human: {len(human):,} rows, bot: {len(bot):,} rows in {time.time()-t0:.1f}s",
          flush=True)
    return human, bot


def extract_target_record(rec, label):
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
    print(f"  target-touching events: {len(df):,} ({time.time()-t0:.1f}s)", flush=True)
    return df


def filter_target_bearing_all_actors(full_df):
    """Restrict to TARGET_BEARING_ACTIVITIES and keep actors with
    at least MIN_ACTOR_EVENTS such events."""
    print("Restricting to target-bearing activities ...", flush=True)
    df = full_df[full_df.activity.isin(TARGET_BEARING_ACTIVITIES)].copy()
    print(f"  target-bearing events: {len(df):,}", flush=True)
    print(f"    human: {(df.label == 'human').sum():,}", flush=True)
    print(f"    bot:   {(df.label == 'bot').sum():,}", flush=True)

    counts = df.groupby(["contributor", "label"]).size().reset_index(name="n_events")
    keep_actors = counts[counts.n_events >= MIN_ACTOR_EVENTS]
    print(f"  actors with >= {MIN_ACTOR_EVENTS} target-bearing events:", flush=True)
    print(f"    human: {(keep_actors.label == 'human').sum()}", flush=True)
    print(f"    bot:   {(keep_actors.label == 'bot').sum()}", flush=True)
    keep_set = set(keep_actors.contributor)
    df_filt = df[df.contributor.isin(keep_set)].copy().reset_index(drop=True)
    print(f"  events after actor filter: {len(df_filt):,}", flush=True)
    print(f"    human events: {(df_filt.label == 'human').sum():,}", flush=True)
    print(f"    bot events:   {(df_filt.label == 'bot').sum():,}", flush=True)
    return df_filt


def build_target_meta(full_df):
    """target -> (first_date_secs, first_label, has_explicit_opening).
    Prefer explicit 'Opening *' events when available."""
    print("Computing target opener / age metadata ...", flush=True)
    t0 = time.time()
    secs = to_unix_seconds(full_df["date"])
    targets = full_df["target"].values
    labels = full_df["label"].values
    activities = full_df["activity"].values

    open_first = {}
    for i in range(len(full_df)):
        if activities[i] in OPENING_ACTIVITIES:
            t = targets[i]; s = int(secs[i]); l = labels[i]
            cur = open_first.get(t)
            if cur is None or s < cur[0]:
                open_first[t] = (s, l)

    any_first = {}
    for i in range(len(full_df)):
        t = targets[i]; s = int(secs[i]); l = labels[i]
        cur = any_first.get(t)
        if cur is None or s < cur[0]:
            any_first[t] = (s, l)

    target_first_secs = {}; target_first_label = {}; n_with_open = 0
    for t in any_first.keys():
        if t in open_first:
            s, l = open_first[t]; n_with_open += 1
        else:
            s, l = any_first[t]
        target_first_secs[t] = s
        target_first_label[t] = l
    print(f"  unique targets: {len(target_first_secs):,}", flush=True)
    print(f"  with explicit opening: {n_with_open:,} "
          f"({n_with_open/max(1,len(target_first_secs)):.1%})", flush=True)
    print(f"  done in {time.time()-t0:.1f}s", flush=True)
    return target_first_secs, target_first_label


# ---------------------------------------------------------------------
# Choice-side data (same construction as Section 4)
# ---------------------------------------------------------------------
def build_choice_sets(events_df, rng):
    print("Building choice sets ...", flush=True)
    t0 = time.time()
    df = events_df.sort_values("date").reset_index(drop=True)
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
    win_secs = WINDOW_CHOICE_DAYS * 86400
    n_neg_target = N_ALT_CHOICE - 1

    for idx in range(n_total):
        repo = repos[idx]
        t = int(date_secs[idx])
        chosen = targets_arr[idx]
        sorted_secs, sorted_idxs = repo_sorted[repo]
        lo = np.searchsorted(sorted_secs, t - win_secs, side="left")
        hi = np.searchsorted(sorted_secs, t + win_secs, side="right")
        cand_idxs = sorted_idxs[lo:hi]
        if len(cand_idxs) <= 1:
            skipped += 1; continue
        cand_targets = targets_arr[cand_idxs]
        cand_unique = list({tt for tt in cand_targets if tt != chosen})
        if len(cand_unique) < 2:
            skipped += 1; continue
        n_neg = min(n_neg_target, len(cand_unique))
        sel = rng.choice(len(cand_unique), size=n_neg, replace=False)
        alts = [cand_unique[i] for i in sel] + [chosen]
        rng.shuffle(alts)
        for a in alts:
            rows.append((idx, t, contribs[idx], labels[idx], repo, a, int(a == chosen)))
        if idx and idx % 50000 == 0:
            print(f"  built choice sets for {idx:,} / {n_total:,} ({time.time()-t0:.1f}s)",
                  flush=True)

    print(f"  skipped: {skipped:,}   alt-rows: {len(rows):,} ({time.time()-t0:.1f}s)",
          flush=True)
    return pd.DataFrame(rows, columns=[
        "event_id", "date_secs", "contributor", "label", "repo", "target", "chosen"
    ])


def compute_choice_predictors(events_df, choice_df, target_first_secs):
    print("Computing choice-side predictors ...", flush=True)
    t0 = time.time()
    rec_window = WINDOW_RECENT_DAYS * 86400
    ev_secs = to_unix_seconds(events_df["date"])
    ev_targets = events_df["target"].values
    ev_actors = events_df["contributor"].values

    # target -> sorted (secs, actor)
    by_target = defaultdict(lambda: ([], []))
    for i in range(len(events_df)):
        secs_list, actors_list = by_target[ev_targets[i]]
        secs_list.append(ev_secs[i]); actors_list.append(ev_actors[i])
    target_arrs = {}
    for tgt, (sl, al) in by_target.items():
        sa = np.asarray(sl, dtype=np.int64)
        order = np.argsort(sa)
        target_arrs[tgt] = (sa[order], np.asarray(al, dtype=object)[order])

    # (actor, target) -> sorted secs
    by_actor_target = defaultdict(list)
    for i in range(len(events_df)):
        by_actor_target[(ev_actors[i], ev_targets[i])].append(ev_secs[i])
    actor_target_to_secs = {}
    for k, lst in by_actor_target.items():
        a = np.asarray(lst, dtype=np.int64); a.sort()
        actor_target_to_secs[k] = a
    print(f"  indexed ({time.time()-t0:.1f}s)", flush=True)

    n = len(choice_df)
    actor_prior = np.zeros(n)
    others_recent = np.zeros(n)
    target_age = np.zeros(n)

    cd_secs = choice_df["date_secs"].values.astype(np.int64)
    cd_targets = choice_df["target"].values
    cd_actors = choice_df["contributor"].values

    for i in range(n):
        t = int(cd_secs[i]); tgt = cd_targets[i]; actor = cd_actors[i]
        ds = actor_target_to_secs.get((actor, tgt))
        if ds is not None:
            actor_prior[i] = int(np.searchsorted(ds, t, side="left"))
        arrs = target_arrs.get(tgt)
        if arrs is not None:
            secs_arr, actors_arr = arrs
            lo = int(np.searchsorted(secs_arr, t - rec_window, side="left"))
            hi = int(np.searchsorted(secs_arr, t, side="left"))
            if hi > lo:
                others_recent[i] = int((actors_arr[lo:hi] != actor).sum())
        first_s = target_first_secs.get(tgt)
        if first_s is not None:
            target_age[i] = max(0.0, (t - first_s) / 86400.0)
        if i and i % 500000 == 0:
            print(f"  choice predictors {i:,} / {n:,} ({time.time()-t0:.1f}s)", flush=True)

    choice_df = choice_df.copy()
    choice_df["actor_prior_on_target"] = np.log1p(actor_prior)
    choice_df["others_recent_on_target"] = np.log1p(others_recent)
    choice_df["target_age_days"] = np.log1p(target_age)
    print(f"  done ({time.time()-t0:.1f}s)", flush=True)
    return choice_df


# ---------------------------------------------------------------------
# Initiation-side data
# ---------------------------------------------------------------------
def build_init_rows(events_df, rng):
    """For each event m at time t_m:
       - observed initiator: contributor of event m
       - alternative actors: sample N_ALT_INIT - 1 from the active pool, i.e.,
         actors with at least one target-bearing event in (t_m - 30d, t_m].

    Vectorized: per-actor sorted timestamps + np.searchsorted across all
    event times for that actor; then per-event sampling from the resulting
    active mask.
    """
    print("Building initiation rows ...", flush=True)
    t0 = time.time()
    df = events_df.sort_values("date").reset_index(drop=True)
    date_secs = to_unix_seconds(df["date"])
    actors_arr = df["contributor"].values
    labels_arr = df["label"].values
    repos_arr = df["repo"].values
    n_events = len(df)

    # Per-actor sorted event seconds
    by_actor = defaultdict(list)
    for i in range(n_events):
        by_actor[actors_arr[i]].append(date_secs[i])
    actor_secs = {}
    for a, lst in by_actor.items():
        v = np.asarray(lst, dtype=np.int64); v.sort()
        actor_secs[a] = v
    all_actors = np.asarray(sorted(actor_secs.keys()), dtype=object)
    n_actors = len(all_actors)
    actor_to_idx = {a: i for i, a in enumerate(all_actors)}

    # Per-actor label (consistent within actor)
    actor_label_map = {}
    for i in range(n_events):
        actor_label_map[actors_arr[i]] = labels_arr[i]
    actor_label = np.array([actor_label_map[a] for a in all_actors], dtype=object)
    print(f"  {n_actors} actors indexed ({time.time()-t0:.1f}s)", flush=True)

    # Vectorized active-mask construction.
    # is_active[i, a] = True if actor a has any event in (t_i - win, t_i].
    # Memory: n_events x n_actors bools (~ 390k x 480 = 187 MB) -- OK.
    win_secs = WINDOW_INIT_ACTIVE_DAYS * 86400
    print(f"  building active mask of shape ({n_events:,}, {n_actors}) ...", flush=True)
    is_active = np.zeros((n_events, n_actors), dtype=bool)
    for a_idx, a in enumerate(all_actors):
        v = actor_secs[a]
        # vectorized bisect across all event times
        los = np.searchsorted(v, date_secs - win_secs, side="right")
        his = np.searchsorted(v, date_secs,            side="right")
        is_active[:, a_idx] = his > los
        if a_idx and a_idx % 100 == 0:
            print(f"    active mask for {a_idx} / {n_actors} actors "
                  f"({time.time()-t0:.1f}s)", flush=True)

    # Exclude the observed initiator from the active candidate set
    observed_idx = np.fromiter(
        (actor_to_idx[a] for a in actors_arr), dtype=np.int64, count=n_events
    )
    is_active[np.arange(n_events), observed_idx] = False
    n_active = is_active.sum(axis=1)
    print(f"  active mask done ({time.time()-t0:.1f}s); median active actors / event: "
          f"{int(np.median(n_active))}", flush=True)

    # Sample n_neg active alternatives per event
    rows = []
    n_neg = N_ALT_INIT - 1
    n_truncated = 0
    for i in range(n_events):
        cands = np.flatnonzero(is_active[i])
        if len(cands) >= n_neg:
            sel = rng.choice(cands, size=n_neg, replace=False).tolist()
        else:
            sel = cands.tolist()
            n_truncated += 1
        idxs = sel + [int(observed_idx[i])]
        rng.shuffle(idxs)
        t = int(date_secs[i]); repo = repos_arr[i]
        for a_idx in idxs:
            rows.append((
                i, t, all_actors[a_idx], actor_label[a_idx], repo,
                int(a_idx == observed_idx[i])
            ))
        if i and i % 50000 == 0:
            print(f"  sampled init rows for {i:,} / {n_events:,} "
                  f"({time.time()-t0:.1f}s)", flush=True)

    print(f"  events with fewer than {n_neg} active alternatives: {n_truncated:,}",
          flush=True)
    print(f"  total init rows: {len(rows):,} ({time.time()-t0:.1f}s)", flush=True)
    return pd.DataFrame(rows, columns=[
        "event_id", "date_secs", "contributor", "label", "repo", "is_initiator"
    ])


def compute_init_predictors(events_df, init_df):
    """For each (event, actor) row:
       - actor_log_total: log1p of actor's count of target-bearing events
                          before t
       - actor_log_recent: log1p of count in past WINDOW_ACTOR_RECENT_DAYS
       - actor_log_tenure: log1p of days since actor's first observed event
    """
    print("Computing initiation predictors ...", flush=True)
    t0 = time.time()
    rec_window = WINDOW_ACTOR_RECENT_DAYS * 86400

    ev_secs = to_unix_seconds(events_df["date"])
    ev_actors = events_df["contributor"].values

    by_actor = defaultdict(list)
    for i in range(len(events_df)):
        by_actor[ev_actors[i]].append(ev_secs[i])
    actor_secs = {}
    actor_first = {}
    for a, lst in by_actor.items():
        v = np.asarray(lst, dtype=np.int64); v.sort()
        actor_secs[a] = v
        actor_first[a] = int(v[0])

    n = len(init_df)
    a_total = np.zeros(n)
    a_recent = np.zeros(n)
    a_tenure = np.zeros(n)
    cd_secs = init_df["date_secs"].values.astype(np.int64)
    cd_actors = init_df["contributor"].values

    for i in range(n):
        t = int(cd_secs[i]); a = cd_actors[i]
        v = actor_secs.get(a)
        if v is not None:
            a_total[i] = int(np.searchsorted(v, t, side="left"))
            a_recent[i] = int(np.searchsorted(v, t, side="left")
                              - np.searchsorted(v, t - rec_window, side="left"))
            first = actor_first[a]
            a_tenure[i] = max(0.0, (t - first) / 86400.0)
        if i and i % 500000 == 0:
            print(f"  init predictors {i:,} / {n:,} ({time.time()-t0:.1f}s)", flush=True)

    init_df = init_df.copy()
    init_df["actor_log_total"] = np.log1p(a_total)
    init_df["actor_log_recent"] = np.log1p(a_recent)
    init_df["actor_log_tenure"] = np.log1p(a_tenure)
    print(f"  done ({time.time()-t0:.1f}s)", flush=True)
    return init_df


# ---------------------------------------------------------------------
# Standardize (one pass for choice, one for init), save constants
# ---------------------------------------------------------------------
CHOICE_PREDS = ["actor_prior_on_target", "others_recent_on_target", "target_age_days"]
INIT_PREDS   = ["actor_log_total", "actor_log_recent", "actor_log_tenure"]


def standardize_inplace(df, names):
    stats = {}
    for n in names:
        m = float(df[n].mean()); s = float(df[n].std())
        if s < 1e-12: s = 1.0
        stats[n] = (m, s)
        df[f"z_{n}"] = (df[n] - m) / s
    return stats


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    human_raw, bot_raw = load_raw()
    full_df = build_full_target_events(human_raw, bot_raw)
    target_first_secs, target_first_label = build_target_meta(full_df)
    events = filter_target_bearing_all_actors(full_df)
    del full_df, human_raw, bot_raw

    # --- Choice side ---
    choice_rows = build_choice_sets(events, rng)
    choice_rows = compute_choice_predictors(events, choice_rows, target_first_secs)
    choice_stats = standardize_inplace(choice_rows, CHOICE_PREDS)

    # --- Initiation side ---
    init_rows = build_init_rows(events, rng)
    init_rows = compute_init_predictors(events, init_rows)
    init_stats = standardize_inplace(init_rows, INIT_PREDS)

    # --- Save ---
    out = dict(
        events=events,
        choice_rows=choice_rows,
        init_rows=init_rows,
        target_first_secs=target_first_secs,
        target_first_label=target_first_label,
        choice_stats=choice_stats,
        init_stats=init_stats,
        config=dict(
            MIN_ACTOR_EVENTS=MIN_ACTOR_EVENTS,
            N_ALT_CHOICE=N_ALT_CHOICE,
            WINDOW_CHOICE_DAYS=WINDOW_CHOICE_DAYS,
            WINDOW_RECENT_DAYS=WINDOW_RECENT_DAYS,
            N_ALT_INIT=N_ALT_INIT,
            WINDOW_INIT_ACTIVE_DAYS=WINDOW_INIT_ACTIVE_DAYS,
            WINDOW_ACTOR_RECENT_DAYS=WINDOW_ACTOR_RECENT_DAYS,
            SEED=SEED,
        ),
    )
    out_path = f"{OUT_DIR}/oss_data.pkl"
    pd.to_pickle(out, out_path)
    print(f"\nSaved {out_path}", flush=True)

    # --- Summary ---
    print("\n=== Phase 1 sample composition ===", flush=True)
    print(f"  events:                  {len(events):,}", flush=True)
    print(f"    human events:          {(events.label=='human').sum():,}", flush=True)
    print(f"    bot   events:          {(events.label=='bot').sum():,}", flush=True)
    n_actors = events.contributor.nunique()
    print(f"  unique actors:           {n_actors:,}", flush=True)
    actor_labels = events.groupby('contributor')['label'].first()
    print(f"    human actors:          {(actor_labels=='human').sum()}", flush=True)
    print(f"    bot   actors:          {(actor_labels=='bot').sum()}", flush=True)
    print(f"  unique repos:            {events.repo.nunique():,}", flush=True)
    print(f"  date span:               {events.date.min()} to {events.date.max()}",
          flush=True)
    print(f"\n  choice rows (all alts):   {len(choice_rows):,}", flush=True)
    print(f"    unique choice events:   {choice_rows.event_id.nunique():,}", flush=True)
    print(f"  init rows:                {len(init_rows):,}", flush=True)
    print(f"    unique init events:     {init_rows.event_id.nunique():,}", flush=True)
    print(f"\n  Choice stats (mean, sd):")
    for n in CHOICE_PREDS:
        m, s = choice_stats[n]
        print(f"    {n:30s} mean={m:.4f}  sd={s:.4f}", flush=True)
    print(f"  Init stats (mean, sd):")
    for n in INIT_PREDS:
        m, s = init_stats[n]
        print(f"    {n:30s} mean={m:.4f}  sd={s:.4f}", flush=True)


if __name__ == "__main__":
    main()
