"""Download StatsBomb Open Data at one fixed version. Run: uv run python -m shotlab.data.download

Event files are stored exactly as received (gzip-compressed JSON), so later steps can read new
fields without downloading again. Final-test matches are listed but their events are not fetched.
Match scores are dropped on arrival: they would reveal final-test results.
"""

import gzip
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import polars as pl

from shotlab.data.splits import ROOT, assign_split, require_unlocked

# The repository moved from statsbomb/open-data to hudl/open-data.
DATA_VERSION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
BASE_URL = f"https://raw.githubusercontent.com/hudl/open-data/{DATA_VERSION}/data"

DATA_DIR = ROOT / "data"
EVENTS_DIR = DATA_DIR / "raw" / "events"
MATCHES_PATH = DATA_DIR / "matches.parquet"


def fetch(path: str, attempts: int = 4) -> bytes:
    """Return the gzip-compressed body of one file, retrying when the network hiccups."""
    request = urllib.request.Request(f"{BASE_URL}/{path}", headers={"Accept-Encoding": "gzip"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
                is_gzip = response.headers.get("Content-Encoding") == "gzip"
                return body if is_gzip else gzip.compress(body)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_json(path: str):
    return json.loads(gzip.decompress(fetch(path)))


def match_row(match: dict, competition: dict) -> dict:
    """Keep what identifies a match. Scores are left out on purpose."""
    played = date.fromisoformat(match["match_date"])
    ids = (competition["competition_id"], competition["season_id"])
    return {
        "match_id": match["match_id"],
        "match_date": played,
        "competition_id": ids[0],
        "season_id": ids[1],
        "competition": competition["competition_name"],
        "season": competition["season_name"],
        "gender": competition["competition_gender"],
        "youth": competition["competition_youth"],
        "home_team": match["home_team"]["home_team_name"],
        "away_team": match["away_team"]["away_team_name"],
        "split": assign_split(*ids, played, competition["competition_gender"]),
    }


def download_matches() -> pl.DataFrame:
    competitions = fetch_json("competitions.json")

    def one(competition: dict) -> list[dict]:
        path = f"matches/{competition['competition_id']}/{competition['season_id']}.json"
        return [match_row(match, competition) for match in fetch_json(path)]

    with ThreadPoolExecutor(8) as pool:
        rows = [row for group in pool.map(one, competitions) for row in group]
    matches = pl.DataFrame(rows, infer_schema_length=None).sort("match_date", "match_id")
    if matches["match_id"].n_unique() != len(matches):
        raise ValueError("A match appears twice in the match lists.")
    MATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.write_parquet(MATCHES_PATH)
    return matches


def download_events(match_ids: list[int], split: str, directory: Path = EVENTS_DIR) -> None:
    """Fetch the event files that are missing. Safe to stop and run again."""
    require_unlocked(split)
    directory.mkdir(parents=True, exist_ok=True)

    def one(match_id: int) -> None:
        target = directory / f"{match_id}.json.gz"
        if target.exists():
            return
        body = fetch(f"events/{match_id}.json")
        json.loads(gzip.decompress(body))  # never store a truncated file
        partial = target.with_suffix(".part")
        partial.write_bytes(body)
        partial.replace(target)

    with ThreadPoolExecutor(12) as pool:
        for done, _ in enumerate(pool.map(one, match_ids), start=1):
            if done % 200 == 0 or done == len(match_ids):
                print(f"{split}: {done}/{len(match_ids)} matches", flush=True)


def main() -> None:
    matches = download_matches()
    print(matches.group_by("gender", "split").len().sort("gender", "split"))
    for split in ("train", "validation"):
        download_events(matches.filter(pl.col("split") == split)["match_id"].to_list(), split)


if __name__ == "__main__":
    main()
