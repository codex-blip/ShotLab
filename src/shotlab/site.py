"""Put the app and the scoreboard data together in _site/. Run: uv run python -m shotlab.site"""

import shutil
from pathlib import Path

from shotlab.data.splits import ROOT

SITE = ROOT / "_site"


def build(target: Path = SITE) -> None:
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(ROOT / "app", target)
    shutil.copy(ROOT / "scoreboard" / "versions.json", target / "data" / "versions.json")


if __name__ == "__main__":
    build()
    print(f"Built {SITE}. View it with: uv run python -m http.server --directory _site")
