"""Section 8 (Study 3) Phase 1: acquire WikiProject Medicine edit history for
calendar 2023 via the MediaWiki API.

Pipeline:
  1. List articles tagged with the WikiProject Medicine banner via category
     membership (Category:All WikiProject Medicine pages -> talk pages ->
     mainspace article titles).
  2. Random-sample SAMPLE_N_ARTICLES from the WP:MED corpus using a fixed
     seed (deterministic). Random sampling avoids the bias toward heavy
     editors that top-by-edit-count selection would introduce.
  3. Pull the full 2023 revision history (timestamp, user, userid) for the
     sampled articles via batched API calls.
  4. Pull metadata for each editor who appears in the corpus: registration
     date, group membership (sysop, bot, autoconfirmed, ...), edit count.
  5. Save the long-form edit log and editor-metadata table as parquet files
     under section8_outputs/.

Run notes:
  - We respect the MediaWiki API's recommended sleep (~0.4s between requests).
  - All requests use a descriptive User-Agent per Wikimedia policy.
  - Total wall time: ~30 minutes for 1500 articles.
"""
from __future__ import annotations
import os, time, json
from typing import Iterable
import requests
import pandas as pd

OUT_DIR = "section8_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    # Wikimedia UA policy: identify the project and provide a way for them
    # to contact the operator. Replace the contact placeholder with a real
    # email if you plan to scale this up.
    "User-Agent": ("MREM-WikiResearch/0.1 "
                   "(academic use, contact via project author)"),
    "Accept-Encoding": "gzip",
}
SLEEP = 1.0  # seconds between API calls (polite steady state)
MAXLAG = 5   # MW maxlag parameter: server refuses requests if its lag exceeds this
RETRY_429_WAITS = [30, 60, 120, 240]  # seconds; long backoff on rate-limit
SAVE_CHECKPOINTS = True
CHECKPOINT_EVERY = 250  # articles between checkpoints in fetch_revisions

# WikiProject Medicine banner is on talk pages categorized as
# "WikiProject Medicine articles".
PROJECT_CATEGORY = "Category:All WikiProject Medicine pages"
YEAR_START = "2023-01-01T00:00:00Z"
YEAR_END   = "2023-12-31T23:59:59Z"
SAMPLE_N_ARTICLES = 1500
SAMPLE_SEED = 42


def api_get(params: dict, retries: int = 5) -> dict:
    """GET to the MediaWiki API with retry on transient failures and long
    backoff on 429 (rate limit) responses. We always send maxlag so the
    server can tell us to back off when the cluster is busy."""
    full = dict(format="json", formatversion="2", maxlag=MAXLAG)
    full.update(params)
    last_exc = None
    n_429 = 0
    for attempt in range(retries):
        try:
            r = requests.get(API_URL, params=full, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                wait = RETRY_429_WAITS[min(n_429, len(RETRY_429_WAITS) - 1)]
                print(f"  [rate-limited; sleeping {wait}s]", flush=True)
                time.sleep(wait)
                n_429 += 1
                continue
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                err = data["error"]
                if err.get("code") == "maxlag":
                    wait = max(int(err.get("lag", 5)) + 1, 5)
                    print(f"  [maxlag; sleeping {wait}s]", flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"MW error: {err}")
            time.sleep(SLEEP)
            return data
        except requests.exceptions.RequestException as e:
            last_exc = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"API failed after {retries} retries: {last_exc}")


# ---------------------------------------------------------------------
# Step 1: enumerate WikiProject Medicine articles
# ---------------------------------------------------------------------

def fetch_project_articles() -> list[str]:
    """Return the list of mainspace article titles tagged with WP:MED banner.

    The WP:MED banner is applied to talk pages; we enumerate the talk-page
    category and map each Talk:Foo back to Foo.

    Writes an incremental checkpoint every 10 batches so we can resume on
    rate-limit failures.
    """
    checkpoint_path = f"{OUT_DIR}/phase1_all_articles.csv"
    state_path = f"{OUT_DIR}/phase1_articles_state.json"

    # Resume from checkpoint if available
    titles: list[str] = []
    cmcontinue = None
    if SAVE_CHECKPOINTS and os.path.exists(checkpoint_path) and os.path.exists(state_path):
        try:
            with open(state_path) as f:
                state = json.load(f)
            if state.get("complete"):
                print(f"  enumeration already complete; loading from cache",
                      flush=True)
                df = pd.read_csv(checkpoint_path)
                return df.title.tolist()
            titles = pd.read_csv(checkpoint_path).title.tolist()
            cmcontinue = state.get("cmcontinue")
            print(f"  resuming enumeration from cmcontinue={cmcontinue} with "
                  f"{len(titles):,} titles so far", flush=True)
        except Exception as e:
            print(f"  WARN could not resume ({e}); starting fresh", flush=True)
            titles = []
            cmcontinue = None

    print(f"Enumerating {PROJECT_CATEGORY} ...", flush=True)
    page = 0
    while True:
        params = dict(
            action="query", list="categorymembers",
            cmtitle=PROJECT_CATEGORY, cmlimit=500, cmnamespace=1,
        )
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = api_get(params)
        members = data["query"]["categorymembers"]
        for m in members:
            title = m["title"]
            if title.startswith("Talk:"):
                titles.append(title[len("Talk:"):])
        page += 1
        cont = data.get("continue", {})
        cmcontinue = cont.get("cmcontinue")
        if page % 10 == 0:
            print(f"  fetched {len(titles):,} talk pages so far ({page} batches)",
                  flush=True)
            if SAVE_CHECKPOINTS:
                pd.DataFrame({"title": titles}).to_csv(checkpoint_path, index=False)
                with open(state_path, "w") as f:
                    json.dump({"cmcontinue": cmcontinue, "complete": False}, f)
        if not cmcontinue:
            break
    print(f"  total mainspace articles tagged with WP:MED: {len(titles):,}",
          flush=True)
    if SAVE_CHECKPOINTS:
        pd.DataFrame({"title": titles}).to_csv(checkpoint_path, index=False)
        with open(state_path, "w") as f:
            json.dump({"cmcontinue": None, "complete": True}, f)
    return titles


# ---------------------------------------------------------------------
# Step 2: focused article pool from WP:MED importance subcategories
# ---------------------------------------------------------------------
# We use the WP:MED quality/importance subcategories to concentrate the
# corpus on articles likely to have substantive 2023 edit activity. The
# original random-sample approach yielded too sparse a corpus (mean ~10
# edits/article/year, ~12 editors at threshold ≥30 across 358 articles)
# because most WP:MED articles are low-traffic stubs. The focused pool
# uses Top-importance, High-importance, and quality-rated articles, which
# are curated proxies for editorial attention.

IMPORTANCE_CATEGORIES = [
    "Category:Top-importance medicine articles",
    "Category:High-importance medicine articles",
    "Category:FA-Class medicine articles",
    "Category:GA-Class medicine articles",
    "Category:A-Class medicine articles",
]


def fetch_category_articles(cat: str) -> list[str]:
    """Generic helper to enumerate mainspace articles from a talk-page
    category (returns the mainspace title for each Talk:Foo)."""
    print(f"  enumerating {cat}", flush=True)
    titles: list[str] = []
    cmcontinue = None
    while True:
        params = dict(
            action="query", list="categorymembers",
            cmtitle=cat, cmlimit=500, cmnamespace=1,
        )
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = api_get(params)
        for m in data["query"]["categorymembers"]:
            t = m["title"]
            if t.startswith("Talk:"):
                titles.append(t[len("Talk:"):])
        cont = data.get("continue", {})
        cmcontinue = cont.get("cmcontinue")
        if not cmcontinue:
            break
    print(f"    {len(titles):,} articles", flush=True)
    return titles


def build_focused_pool() -> list[str]:
    """Union of articles across the importance/quality subcategories."""
    pool: list[str] = []
    seen: set[str] = set()
    for cat in IMPORTANCE_CATEGORIES:
        for t in fetch_category_articles(cat):
            if t not in seen:
                seen.add(t)
                pool.append(t)
    print(f"Focused article pool: {len(pool):,} unique articles", flush=True)
    return pool


def sample_articles(all_titles: list[str], n: int, seed: int) -> list[str]:
    """Deterministic random sample of n titles from the population. We sample
    without replacement; if n > len(all_titles), we return everything.
    Retained for reference; main() now uses build_focused_pool()."""
    import random as _r
    if n >= len(all_titles):
        return list(all_titles)
    rng = _r.Random(seed)
    return rng.sample(all_titles, n)


# ---------------------------------------------------------------------
# Step 3: fetch full 2023 revision history for the sampled articles
# ---------------------------------------------------------------------

def fetch_revisions(top_titles: Iterable[str]) -> pd.DataFrame:
    """Pull full 2023 revision metadata (timestamp, user, userid) for each
    title. Returns a long-form DataFrame: (title, timestamp, user, userid).

    Writes a checkpoint parquet every CHECKPOINT_EVERY articles so we don't
    lose progress if the run is interrupted. On resume, articles that
    already appear in the checkpoint are skipped.
    """
    top_titles = list(top_titles)
    checkpoint_path = f"{OUT_DIR}/phase1_revisions_2023.parquet"

    # Resume from checkpoint if present
    done_titles: set[str] = set()
    rows: list[dict] = []
    if SAVE_CHECKPOINTS and os.path.exists(checkpoint_path):
        try:
            prev = pd.read_parquet(checkpoint_path)
            rows = prev.to_dict("records")
            done_titles = set(prev.title.unique())
            print(f"  resuming from checkpoint: {len(done_titles):,} articles "
                  f"already fetched ({len(rows):,} events)", flush=True)
        except Exception as e:
            print(f"  WARN could not load checkpoint ({e}); starting fresh",
                  flush=True)

    print(f"Fetching full 2023 revisions for {len(top_titles)} articles ...",
          flush=True)
    t0 = time.time()
    n_processed = 0
    for i, title in enumerate(top_titles):
        if title in done_titles:
            continue
        rvcontinue = None
        while True:
            params = dict(
                action="query", prop="revisions", titles=title,
                rvprop="timestamp|user|userid|ids", rvlimit=500,
                rvstart=YEAR_END, rvend=YEAR_START, rvdir="older",
            )
            if rvcontinue:
                params["rvcontinue"] = rvcontinue
            try:
                data = api_get(params)
            except RuntimeError as e:
                print(f"  WARN skipping {title}: {e}", flush=True)
                break
            pages = data["query"].get("pages", [])
            if not pages or "revisions" not in pages[0]:
                break
            for rv in pages[0]["revisions"]:
                rows.append(dict(
                    title=title,
                    timestamp=rv.get("timestamp"),
                    user=rv.get("user"),
                    userid=rv.get("userid"),
                    revid=rv.get("revid"),
                ))
            cont = data.get("continue", {})
            rvcontinue = cont.get("rvcontinue")
            if not rvcontinue:
                break
        n_processed += 1
        if n_processed % 25 == 0 or i + 1 == len(top_titles):
            print(f"  fetched {n_processed} new (i={i+1}/{len(top_titles)}), "
                  f"events so far {len(rows):,} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if SAVE_CHECKPOINTS and n_processed % CHECKPOINT_EVERY == 0:
            pd.DataFrame(rows).to_parquet(checkpoint_path, index=False)
            print(f"  [checkpoint saved at {len(rows):,} events]", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(checkpoint_path, index=False)
    print(f"  saved {checkpoint_path}  ({len(df):,} rows)", flush=True)
    return df


# ---------------------------------------------------------------------
# Step 4: fetch editor metadata
# ---------------------------------------------------------------------

def fetch_editor_metadata(usernames: Iterable[str]) -> pd.DataFrame:
    """Pull registration date, group membership, and edit count for each
    registered editor in the corpus. Anonymous (IP) edits are skipped here;
    they remain in the revision log with userid=0.
    """
    usernames = [u for u in usernames if u and not u.startswith("0")]
    print(f"Fetching editor metadata for {len(usernames):,} unique users ...",
          flush=True)
    rows = []
    t0 = time.time()
    batch = 50  # API allows up to 50 user lookups per call
    for i in range(0, len(usernames), batch):
        chunk = usernames[i:i + batch]
        params = dict(
            action="query", list="users",
            ususers="|".join(chunk),
            usprop="groups|registration|editcount|gender",
        )
        try:
            data = api_get(params)
        except RuntimeError as e:
            print(f"  WARN editor batch failed: {e}", flush=True)
            continue
        for u in data["query"]["users"]:
            if "missing" in u or "invalid" in u:
                continue
            rows.append(dict(
                user=u.get("name"),
                userid=u.get("userid"),
                registration=u.get("registration"),
                editcount=u.get("editcount"),
                groups="|".join(u.get("groups", [])),
            ))
        if (i + batch) % 500 == 0 or i + batch >= len(usernames):
            print(f"  fetched metadata for {min(i+batch, len(usernames)):,} "
                  f"users ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUT_DIR}/phase1_editor_metadata.parquet", index=False)
    print(f"  saved {OUT_DIR}/phase1_editor_metadata.parquet  "
          f"({len(df):,} editors)", flush=True)
    return df


def main():
    t_total = time.time()

    # Step 1: focused article pool from WP:MED importance subcategories
    print("Building focused article pool from WP:MED importance "
          "subcategories ...", flush=True)
    pool = build_focused_pool()
    pd.DataFrame({"title": pool}).to_csv(
        f"{OUT_DIR}/phase1_focused_articles.csv", index=False)

    # Step 2: full 2023 revisions for the focused pool. The fetch_revisions
    # function resumes from the existing checkpoint, so any articles already
    # fetched in the prior random-sample run are skipped.
    revs = fetch_revisions(pool)

    # Step 3: editor metadata for registered users in the corpus
    usernames = revs[revs.userid.notna() & (revs.userid != 0)].user.unique()
    fetch_editor_metadata(usernames)

    print(f"\nPhase 1 total wall time: {time.time()-t_total:.0f}s", flush=True)


if __name__ == "__main__":
    main()
