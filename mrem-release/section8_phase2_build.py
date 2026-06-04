"""Section 8 (Study 3) Phase 2: build choice-set and init-risk-set data
structures from the Phase 1 Wikipedia revision corpus.

Pipeline (direct analog of Section 7 phase 1+2):
  1. Load phase1 revisions, restrict to registered editors with >=
     MIN_EDITS_PER_EDITOR events in the corpus (default 30, matches
     Section 7).
  2. For each event, build a choice set: chosen article + (N_ALT_CHOICE-1)
     alternatives sampled from articles edited within +/- WINDOW_DAYS of
     the focal event time.
  3. For each event, build an init risk set: chosen editor +
     (N_ALT_INIT-1) alternatives sampled from editors active in
     [t - WINDOW_DAYS, t].
  4. Compute the choice-side predictors (actor prior on article,
     others' recent activity on article, article age) and init-side
     predictors (actor log prior total, actor log recent) per alt-row.
  5. Standardize all predictors on the pooled sample.
  6. Save choice_rows.parquet, init_rows.parquet,
     editor_label.parquet (for class-discovery benchmarks).

This script does not touch the API; it runs against the parquet outputs
of phase 1 (which is still running in the background). It can be launched
the moment phase 1 finishes.
"""
from __future__ import annotations
import os, time
from collections import defaultdict
import numpy as np
import pandas as pd

OUT_DIR = "section8_outputs"

# Config (analogs of Section 7 / Section 4 values)
MIN_EDITS_PER_EDITOR = 30
N_ALT_CHOICE = 8        # chosen + 7 alternatives
N_ALT_INIT = 8          # chosen + 7 alternatives
WINDOW_DAYS = 30        # alternative-article and alternative-editor pool window
RECENT_WINDOW_DAYS = 7  # for the recency predictors
SEED = 42

CHOICE_PREDS = [
    "actor_prior_on_article",
    "others_recent_on_article",
    "article_age_days",
]
INIT_PREDS = [
    "actor_log_total",
    "actor_log_recent",
]


def to_unix_seconds(ts_series: pd.Series) -> np.ndarray:
    """Robust int64 Unix seconds from a pandas datetime64[*, UTC] series."""
    s = ts_series
    if s.dt.tz is None:
        s = s.dt.tz_localize("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (s - epoch).dt.total_seconds().astype("int64").values


# ---------------------------------------------------------------------
# Load and filter
# ---------------------------------------------------------------------

def load_events() -> pd.DataFrame:
    print("Loading phase1 revisions ...", flush=True)
    revs = pd.read_parquet(f"{OUT_DIR}/phase1_revisions_2023.parquet")
    print(f"  {len(revs):,} raw revisions, "
          f"{revs.title.nunique():,} articles", flush=True)
    revs["timestamp"] = pd.to_datetime(revs["timestamp"], utc=True)
    revs = revs[revs.timestamp.notna()]
    # Drop anonymous edits for the actor-level mixture
    revs = revs[revs.userid.notna() & (revs.userid != 0)].copy()
    print(f"  registered-editor revisions: {len(revs):,}", flush=True)

    # Apply activity threshold (parallels Section 7's >=30)
    counts = revs.groupby("user").size()
    active = counts[counts >= MIN_EDITS_PER_EDITOR].index
    revs = revs[revs.user.isin(active)].reset_index(drop=True)
    print(f"  editors >= {MIN_EDITS_PER_EDITOR} edits: {len(active):,}",
          flush=True)
    print(f"  events after threshold: {len(revs):,}", flush=True)

    revs = revs.sort_values(["timestamp", "title"]).reset_index(drop=True)
    revs["event_id"] = np.arange(len(revs))
    return revs


# ---------------------------------------------------------------------
# Editor / article metadata
# ---------------------------------------------------------------------

def load_editor_metadata(events: pd.DataFrame) -> pd.DataFrame:
    """Editor-level metadata for class-discovery benchmarks (admin, bot,
    autoconfirmed, registration tenure, total edit count)."""
    try:
        ed = pd.read_parquet(f"{OUT_DIR}/phase1_editor_metadata.parquet")
    except FileNotFoundError:
        print("  WARN: phase1_editor_metadata.parquet not found; benchmarks "
              "will be limited to bot-name heuristics", flush=True)
        ed = pd.DataFrame(columns=["user", "userid", "registration",
                                   "editcount", "groups"])
    ed_users = set(ed.user.dropna().unique())
    active_users = set(events.user.unique())
    missing = active_users - ed_users
    if missing:
        print(f"  WARN: {len(missing):,} active editors missing metadata",
              flush=True)

    # Derive benchmark labels per editor
    rows = []
    ed_lookup = ed.set_index("user").to_dict("index") if len(ed) else {}
    for u in sorted(active_users):
        m = ed_lookup.get(u, {})
        groups = str(m.get("groups", ""))
        is_sysop = "sysop" in groups
        is_bot_flag = "bot" in groups.split("|")
        is_bot_name = (u.lower().endswith("bot")
                       or u.lower().endswith("bot ii")
                       or u.lower().endswith("bot iii")
                       or "anomiebot" in u.lower())
        is_autoconf = "autoconfirmed" in groups or "extendedconfirmed" in groups
        ec = m.get("editcount", np.nan)
        try:
            ec_int = int(ec) if pd.notna(ec) else 0
        except Exception:
            ec_int = 0
        reg = m.get("registration") or ""
        rows.append(dict(
            user=u,
            is_sysop=is_sysop,
            is_bot_flag=is_bot_flag,
            is_bot_name=is_bot_name,
            is_bot_any=is_bot_flag or is_bot_name,
            is_autoconfirmed=is_autoconf,
            editcount=ec_int,
            registration=reg,
        ))
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUT_DIR}/editor_label.parquet", index=False)
    print(f"  editor labels: {len(df):,} rows, "
          f"bots: {df.is_bot_any.sum()}, sysops: {df.is_sysop.sum()}",
          flush=True)
    return df


# ---------------------------------------------------------------------
# Choice-set construction
# ---------------------------------------------------------------------

def build_choice_sets(events: pd.DataFrame, rng: np.random.Generator
                      ) -> pd.DataFrame:
    """For each event, sample N_ALT_CHOICE-1 alternative articles from those
    edited within +/- WINDOW_DAYS, then return long-form alt-rows."""
    print("Building choice sets ...", flush=True)
    t0 = time.time()
    secs = to_unix_seconds(events["timestamp"])
    titles = events["title"].values
    users = events["user"].values
    win = WINDOW_DAYS * 86400

    # Index per article: (sorted_secs, sorted_event_ids)
    # We use it to find articles with activity in the time window.
    article_event_secs = defaultdict(list)
    for i, art in enumerate(titles):
        article_event_secs[art].append(secs[i])
    article_meta = {}
    for art, lst in article_event_secs.items():
        article_meta[art] = np.sort(np.array(lst, dtype=np.int64))

    # Build an event-time-sorted index across all events for fast lookup
    # of "articles edited around time t".
    order = np.argsort(secs)
    sorted_secs = secs[order]
    sorted_titles = titles[order]

    rows = []
    n_skipped = 0
    for ev_idx in range(len(events)):
        t = int(secs[ev_idx])
        chosen = titles[ev_idx]
        actor = users[ev_idx]
        # Window of events around t
        lo = int(np.searchsorted(sorted_secs, t - win, side="left"))
        hi = int(np.searchsorted(sorted_secs, t + win, side="right"))
        candidate_titles = sorted_titles[lo:hi]
        # Unique alternative pool, excluding the chosen
        cand_unique = list({a for a in candidate_titles if a != chosen})
        if len(cand_unique) < 2:
            n_skipped += 1
            continue
        n_neg = min(N_ALT_CHOICE - 1, len(cand_unique))
        sel = rng.choice(len(cand_unique), size=n_neg, replace=False)
        alts = [cand_unique[i] for i in sel] + [chosen]
        rng.shuffle(alts)
        for a in alts:
            rows.append(dict(
                event_id=int(events.event_id.iloc[ev_idx]),
                date_secs=t,
                user=actor,
                title=a,
                chosen=int(a == chosen),
            ))
        if (ev_idx + 1) % 5000 == 0:
            print(f"  built choice sets for {ev_idx+1:,} / {len(events):,} "
                  f"events  ({time.time()-t0:.0f}s)", flush=True)
    print(f"  skipped {n_skipped:,} events without enough alternatives",
          flush=True)
    df = pd.DataFrame(rows)
    print(f"  choice alt-rows: {len(df):,}", flush=True)
    return df


# ---------------------------------------------------------------------
# Init risk-set construction
# ---------------------------------------------------------------------

def build_init_sets(events: pd.DataFrame, rng: np.random.Generator
                    ) -> pd.DataFrame:
    """For each event, sample N_ALT_INIT-1 alternative editors from those
    active in [t-WINDOW_DAYS, t]."""
    print("Building init risk sets ...", flush=True)
    t0 = time.time()
    secs = to_unix_seconds(events["timestamp"])
    users = events["user"].values
    win = WINDOW_DAYS * 86400

    # For each editor, the sorted timestamps of their events. Used to determine
    # whether an editor is "active" at time t.
    editor_secs = defaultdict(list)
    for i, u in enumerate(users):
        editor_secs[u].append(secs[i])
    editor_first_last = {}
    for u, lst in editor_secs.items():
        a = np.sort(np.array(lst, dtype=np.int64))
        editor_first_last[u] = (a[0], a[-1])  # first and last event for quick prune
        editor_secs[u] = a

    all_users = list(editor_secs.keys())
    user_arr = np.array(all_users, dtype=object)

    rows = []
    n_skipped = 0
    for ev_idx in range(len(events)):
        t = int(secs[ev_idx])
        focal = users[ev_idx]
        # Identify active editors in [t-win, t]
        active = []
        for u in all_users:
            if u == focal:
                continue
            first, last = editor_first_last[u]
            if last < t - win or first > t:
                continue
            # Binary search: any event in [t-win, t]?
            arr = editor_secs[u]
            lo_i = np.searchsorted(arr, t - win, side="left")
            hi_i = np.searchsorted(arr, t, side="right")
            if hi_i > lo_i:
                active.append(u)
        if len(active) < 2:
            n_skipped += 1
            continue
        n_neg = min(N_ALT_INIT - 1, len(active))
        sel = rng.choice(len(active), size=n_neg, replace=False)
        alts = [active[i] for i in sel] + [focal]
        rng.shuffle(alts)
        for u in alts:
            rows.append(dict(
                event_id=int(events.event_id.iloc[ev_idx]),
                date_secs=t,
                user=u,
                is_initiator=int(u == focal),
            ))
        if (ev_idx + 1) % 2000 == 0:
            print(f"  built init sets for {ev_idx+1:,} / {len(events):,} "
                  f"events  ({time.time()-t0:.0f}s)", flush=True)
    print(f"  skipped {n_skipped:,} events without enough active editors",
          flush=True)
    df = pd.DataFrame(rows)
    print(f"  init alt-rows: {len(df):,}", flush=True)
    return df


# ---------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------

def compute_choice_predictors(events: pd.DataFrame,
                              choice_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the three choice-side predictors per alt-row."""
    print("Computing choice predictors ...", flush=True)
    t0 = time.time()
    ev_secs = to_unix_seconds(events["timestamp"])
    ev_titles = events["title"].values
    ev_users = events["user"].values

    # (article) -> sorted secs of edits + parallel user list (for
    # others-recent which needs to exclude focal user)
    by_article = defaultdict(lambda: ([], []))
    for i in range(len(events)):
        s, u = by_article[ev_titles[i]]
        s.append(ev_secs[i]); u.append(ev_users[i])
    article_to_arrs = {}
    article_first_secs = {}
    for art, (sl, ul) in by_article.items():
        sa = np.asarray(sl, dtype=np.int64)
        order = np.argsort(sa)
        article_to_arrs[art] = (sa[order],
                                np.asarray(ul, dtype=object)[order])
        article_first_secs[art] = int(sa.min())

    # (user, article) -> sorted secs (for actor_prior_on_article)
    by_user_article = defaultdict(list)
    for i in range(len(events)):
        by_user_article[(ev_users[i], ev_titles[i])].append(ev_secs[i])
    user_article_secs = {k: np.sort(np.array(v, dtype=np.int64))
                         for k, v in by_user_article.items()}

    cd = choice_df.copy().reset_index(drop=True)
    cd_secs = cd["date_secs"].values.astype(np.int64)
    cd_titles = cd["title"].values
    cd_users = cd["user"].values

    n = len(cd)
    actor_prior = np.zeros(n)
    others_recent = np.zeros(n)
    article_age = np.zeros(n)
    rec_win = RECENT_WINDOW_DAYS * 86400

    for i in range(n):
        t = int(cd_secs[i])
        art = cd_titles[i]
        actor = cd_users[i]

        ds = user_article_secs.get((actor, art))
        actor_prior[i] = int(np.searchsorted(ds, t, side="left")) if ds is not None else 0

        arrs = article_to_arrs.get(art)
        if arrs is not None:
            secs_arr, users_arr = arrs
            lo = int(np.searchsorted(secs_arr, t - rec_win, side="left"))
            hi = int(np.searchsorted(secs_arr, t, side="left"))
            if hi > lo:
                others_recent[i] = int((users_arr[lo:hi] != actor).sum())

        first = article_first_secs.get(art)
        if first is not None:
            article_age[i] = max(0.0, (t - first) / 86400.0)
        if i and i % 100000 == 0:
            print(f"  predictors {i:,} / {n:,}  ({time.time()-t0:.0f}s)",
                  flush=True)

    cd["actor_prior_on_article"] = np.log1p(actor_prior)
    cd["others_recent_on_article"] = np.log1p(others_recent)
    cd["article_age_days"] = np.log1p(article_age)
    print(f"  done in {time.time()-t0:.0f}s", flush=True)
    return cd


def compute_init_predictors(events: pd.DataFrame,
                            init_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the two init-side predictors per alt-row."""
    print("Computing init predictors ...", flush=True)
    t0 = time.time()
    ev_secs = to_unix_seconds(events["timestamp"])
    ev_users = events["user"].values

    user_secs = defaultdict(list)
    for i in range(len(events)):
        user_secs[ev_users[i]].append(ev_secs[i])
    user_to_arr = {u: np.sort(np.array(v, dtype=np.int64))
                   for u, v in user_secs.items()}

    rec_win = RECENT_WINDOW_DAYS * 86400
    n = len(init_df)
    log_total = np.zeros(n)
    log_recent = np.zeros(n)
    secs = init_df["date_secs"].values.astype(np.int64)
    users = init_df["user"].values

    for i in range(n):
        t = int(secs[i])
        u = users[i]
        arr = user_to_arr.get(u)
        if arr is None:
            continue
        n_total = int(np.searchsorted(arr, t, side="left"))
        n_recent = int(np.searchsorted(arr, t, side="left")
                       - np.searchsorted(arr, t - rec_win, side="left"))
        log_total[i] = n_total
        log_recent[i] = n_recent
        if i and i % 200000 == 0:
            print(f"  init predictors {i:,} / {n:,}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    df = init_df.copy()
    df["actor_log_total"] = np.log1p(log_total)
    df["actor_log_recent"] = np.log1p(log_recent)
    print(f"  done in {time.time()-t0:.0f}s", flush=True)
    return df


# ---------------------------------------------------------------------
# Standardization
# ---------------------------------------------------------------------

def standardize_and_save(choice_df: pd.DataFrame, init_df: pd.DataFrame):
    """Add z_<predictor> columns standardized on the pooled sample."""
    print("Standardizing predictors ...", flush=True)
    for col in CHOICE_PREDS:
        mu = float(choice_df[col].mean())
        sd = float(choice_df[col].std() or 1.0)
        choice_df[f"z_{col}"] = (choice_df[col] - mu) / sd
        print(f"  choice {col:30s} mean={mu:.4f}  sd={sd:.4f}", flush=True)
    for col in INIT_PREDS:
        mu = float(init_df[col].mean())
        sd = float(init_df[col].std() or 1.0)
        init_df[f"z_{col}"] = (init_df[col] - mu) / sd
        print(f"  init   {col:30s} mean={mu:.4f}  sd={sd:.4f}", flush=True)

    choice_df["contributor"] = choice_df["user"]
    init_df["contributor"] = init_df["user"]
    choice_df.to_parquet(f"{OUT_DIR}/choice_rows.parquet", index=False)
    init_df.to_parquet(f"{OUT_DIR}/init_rows.parquet", index=False)
    print(f"  saved choice_rows.parquet ({len(choice_df):,} rows) and "
          f"init_rows.parquet ({len(init_df):,} rows)", flush=True)


def main():
    t_total = time.time()
    rng = np.random.default_rng(SEED)
    events = load_events()
    events.to_parquet(f"{OUT_DIR}/active_events.parquet", index=False)

    editor_labels = load_editor_metadata(events)

    # Choice side
    choice_raw = build_choice_sets(events, rng)
    choice_with_preds = compute_choice_predictors(events, choice_raw)

    # Init side
    init_raw = build_init_sets(events, rng)
    init_with_preds = compute_init_predictors(events, init_raw)

    standardize_and_save(choice_with_preds, init_with_preds)
    print(f"\nPhase 2 wall time: {time.time()-t_total:.0f}s", flush=True)


if __name__ == "__main__":
    main()
