"""Put the app and the scoreboard data together in _site/. Run: uv run python -m shotlab.site

The Scoreboard chart is drawn here from scoreboard/versions.json, so CI makes it from saved results
and nobody edits it by hand.
"""

import json
import re
import shutil
from html import escape
from pathlib import Path

from shotlab.data.splits import ROOT

SITE = ROOT / "_site"
STATUS = {"reference": "Starting point", "promoted": "Passed", "rejected": "Rejected"}
COLOURS = {"reference": "#8a8a8a", "promoted": "#1757ac", "rejected": "#c2c2c2"}

WIDTH, LEFT, RIGHT, ROW, TOP = 760, 170, 40, 44, 40


def _x(share: float) -> float:
    """0% to 100% of the gap, with room for versions that are worse than the 0% mark."""
    low, high = -0.2, 1.05
    return LEFT + (share - low) / (high - low) * (WIDTH - LEFT - RIGHT)


def chart(board: dict) -> str:
    """One row per version: gap closed, with its 95% interval. StatsBomb is the line at 100%."""
    versions = board["versions"]
    height = TOP + ROW * len(versions) + 36
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'role="img" aria-labelledby="t d" font-family="system-ui, sans-serif" font-size="13">',
        "<title id='t'>Gap closed by each version</title>",
        "<desc id='d'>"
        + escape(
            "; ".join(
                f"{v['id']}: {v['gap_closed']:.0%} of the way from distance-only to StatsBomb"
                for v in versions
            )
        )
        + "</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
    ]
    bottom = TOP + ROW * len(versions)
    for share in (0, 0.25, 0.5, 0.75, 1):
        x = _x(share)
        colour = "#191919" if share in (0, 1) else "#e7e7e7"
        parts.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{TOP - 14}" y2="{bottom}" stroke="{colour}"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" fill="#666666">'
            f"{share:.0%}</text>"
        )
    parts.append(
        f'<text x="{_x(1):.1f}" y="{TOP - 20}" text-anchor="middle" fill="#191919">StatsBomb</text>'
    )
    parts.append(
        f'<text x="{_x(0):.1f}" y="{TOP - 20}" text-anchor="middle" fill="#191919">'
        "Distance only</text>"
    )
    live = [v["id"] for v in versions if v["status"] == "promoted"][-1:]
    for i, v in enumerate(versions):
        y = TOP + ROW * i + ROW / 2
        colour = COLOURS.get(v["status"], "#8a8a8a")
        shown = "Live" if v["id"] in live else STATUS.get(v["status"], v["status"])
        label = f"{v['id']} · {shown}"
        parts.append(f'<text x="12" y="{y + 4:.1f}" fill="#191919">{escape(label)}</text>')
        if v.get("gap_interval"):
            low, high = (_x(s) for s in v["gap_interval"])
            parts.append(
                f'<line x1="{low:.1f}" x2="{high:.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                f'stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
            )
        x = _x(v["gap_closed"])
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{colour}" stroke="#ffffff" '
            'stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle" fill="#191919">'
            f"{v['gap_closed']:.0%}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build(target: Path = SITE) -> None:
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(ROOT / "app", target)
    board_path = ROOT / "scoreboard" / "versions.json"
    shutil.copy(board_path, target / "data" / "versions.json")
    board = json.loads(board_path.read_text(encoding="utf-8"))
    svg = chart(board)
    (target / "img" / "progress.svg").write_text(svg, encoding="utf-8", newline="\n")
    # The page reserves the chart's space before it loads, so give it the chart's real height.
    height = svg.split('viewBox="0 0 ')[1].split('"')[0].split()[1]
    page = target / "scoreboard.html"
    html = re.sub(
        r'(src="img/progress.svg"[^>]*height=")\d+(")', rf"\g<1>{height}\2", page.read_text("utf-8")
    )
    page.write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
    print(f"Built {SITE}. View it with: uv run python -m http.server --directory _site")
