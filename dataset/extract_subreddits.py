"""Extract all posts of a few text-only subreddits from every Arctic Shift submission shard.

Each shard is downloaded, filtered, and deleted, so disk use stays small. Output is one Parquet file
per subreddit per month: OUT_DIR/data/<subreddit>/<YYYY>/<MM>.parquet. NSFW and deleted/removed posts are
dropped with the rules in reddit_data.py. All columns are kept.

Usage:
    python -m dataset.extract_subreddits --months 2025-12          # one month, for a test
    python -m dataset.extract_subreddits --push                    # all months, push to HF after each year
    python -m dataset.extract_subreddits --push-only               # upload what is already extracted
    python -m dataset.extract_subreddits --subreddits wallstreetbets LocalLLaMA --push   # add subreddits to the dataset
"""

import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from dataset.reddit_data import DELETED_SQL, NSFW_SQL

SOURCE_REPO = "open-index/arctic"
TARGET_REPO = "jbduran/textonly-subreddit-predictors"
SUBREDDITS = [
    "AskReddit", "Showerthoughts", "unpopularopinion", "dadjokes",
    "hypotheticalsituation", "sysadmin", "TwoSentenceHorror",
    # Added 2026-10-24. Mostly link and image posts; add_labels(self_only=True) keeps their text posts.
    "wallstreetbets", "singularity", "artificial", "LocalLLaMA",
]
OUT_DIR = Path("data/textonly")
TMP_DIR = Path("data/_tmp_shards")
# Set by main(): the subreddits of this run, and the file of months finished for them
CANONICAL = {s.lower(): s for s in SUBREDDITS}
DONE_FILE = OUT_DIR / ".done_months"


def done_file(subreddits):
    """Months are tracked per set of subreddits, so a run for new subreddits does not skip their months."""
    # .done_months predates the added subreddits and covers the first seven
    if set(subreddits) == set(SUBREDDITS[:7]):
        return OUT_DIR / ".done_months"
    return OUT_DIR / f".done_months_{'_'.join(sorted(subreddits))}"


def list_shards():
    """Return {"YYYY-MM": [shard paths]} for all submission shards."""
    files = HfApi().list_repo_tree(SOURCE_REPO, path_in_repo="data/submissions", repo_type="dataset", recursive=True)
    months = defaultdict(list)
    for f in files:
        if f.path.endswith(".parquet"):
            _, _, year, month, _ = f.path.split("/")
            months[f"{year}-{month}"].append(f.path)
    return {m: sorted(p) for m, p in sorted(months.items())}


def filter_shard(shard):
    """Download one shard, keep SFW, non-deleted rows of the chosen subreddits, delete the shard."""
    for attempt in range(5):
        try:
            local = hf_hub_download(SOURCE_REPO, shard, repo_type="dataset", local_dir=TMP_DIR)
            break
        except Exception as e:
            if attempt == 4:
                raise
            print(f"  retry {shard}: {e}")
            time.sleep(10 * (attempt + 1))
    try:
        con = duckdb.connect()
        sub_list = ", ".join(f"'{s}'" for s in CANONICAL)
        return con.execute(
            f"SELECT * FROM read_parquet('{local}') WHERE lower(subreddit) IN ({sub_list})"
            f" AND NOT {NSFW_SQL} AND NOT {DELETED_SQL}"
        ).to_arrow_table()
    finally:
        os.remove(local)


def extract_month(month, shards, workers):
    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        tables = list(pool.map(filter_shard, shards))
    table = pa.concat_tables(tables)
    con = duckdb.connect()
    con.register("t", table)
    year, mm = month.split("-")
    counts = {}
    for key, name in CANONICAL.items():
        part = con.execute(
            f"SELECT * FROM t WHERE lower(subreddit) = '{key}' ORDER BY created_utc, id"
        ).to_arrow_table()
        if part.num_rows:
            path = OUT_DIR / "data" / name / year / f"{mm}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(part, path, compression="zstd")
            counts[name] = part.num_rows
    with DONE_FILE.open("a") as f:
        f.write(month + "\n")
    print(f"{month}: {len(shards)} shards, {time.time() - start:.0f}s, {counts}", flush=True)


def write_readme():
    configs = "\n".join(
        f"- config_name: {s}\n  data_files: data/{s}/*/*.parquet" for s in CANONICAL.values()
    )
    (OUT_DIR / "README.md").write_text(f"""---
configs:
- config_name: all
  default: true
  data_files: data/*/*/*.parquet
{configs}
---

# Text-only subreddit submissions

All submissions from {len(CANONICAL)} subreddits, extracted from the Arctic Shift Reddit dumps
in [`{SOURCE_REPO}`](https://huggingface.co/datasets/{SOURCE_REPO}). Used for the CSC422 project
"Predicting Social Media Post Success".

Subreddits: {", ".join(CANONICAL.values())}.

Layout: `data/<subreddit>/<YYYY>/<MM>.parquet`, rows sorted by `created_utc`. Columns are unchanged from the
source. NSFW posts (`over_18`) and deleted/removed posts are excluded: author `[deleted]`, selftext `[deleted]` or
`[removed]`, title `[deleted by user]` or `[ Removed by moderator ]`, or a moderator flair that marks the post
removed ("Removed", "Rule 2 – Removed", "User Deleted", "Spam"). `score` and `num_comments` are the
values at archival time.

The source has no submissions for 2022-09 through 2023-11, so this dataset has the same gap.
""")


def push(year=None, repo=TARGET_REPO):
    """Upload the README and the extracted files of one year (or all years) in one commit.

    Only the subreddits of this run are uploaded, and only their remote files can be deleted, so a run for new
    subreddits leaves the others on HF alone.
    """
    write_readme()
    files = [f"data/{s}/{year or '*'}/*.parquet" for s in CANONICAL.values()]
    HfApi().upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=OUT_DIR,
        allow_patterns=["README.md", *files], delete_patterns=files,
        commit_message=f"Add {year or 'all years'}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", nargs="*", help="YYYY-MM months to extract (default: all)")
    parser.add_argument("--workers", type=int, default=8, help="parallel shard downloads")
    parser.add_argument("--push", action="store_true", help="upload to HF after each finished year")
    parser.add_argument("--push-only", action="store_true", help="only upload what is already extracted")
    parser.add_argument("--repo", default=TARGET_REPO, help="HF dataset to push to")
    parser.add_argument("--subreddits", nargs="*", choices=SUBREDDITS, help="subreddits to extract (default: all)")
    args = parser.parse_args()

    global CANONICAL, DONE_FILE
    CANONICAL = {s.lower(): s for s in args.subreddits or SUBREDDITS}
    DONE_FILE = done_file(CANONICAL.values())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.push_only:
        push(repo=args.repo)
        return

    all_months = list_shards()
    months = args.months or list(all_months)
    done = set(DONE_FILE.read_text().split()) if DONE_FILE.exists() else set()
    todo = [m for m in months if m not in done]
    print(f"{len(todo)} months to extract ({len(months) - len(todo)} already done)", flush=True)

    for i, month in enumerate(todo):
        extract_month(month, all_months[month], args.workers)
        year_finished = i + 1 == len(todo) or todo[i + 1][:4] != month[:4]
        if args.push and year_finished:
            push(month[:4], args.repo)


if __name__ == "__main__":
    main()
