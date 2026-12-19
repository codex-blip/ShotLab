import json

from shotlab import site
from shotlab.data.splits import ROOT

DATA_FILES = [
    "data/v0.json",
    "data/v1.json",
    "data/v2.json",
    "data/v3.json",
    "data/explore.json",
    "data/teams.json",
    "data/versions.json",
    "data/maps.json",
]
RAW_FIELDS = ["statsbomb_xg", "freeze_frame", "end_location", "player", "match_id", "shot_id"]


def test_the_site_has_every_file_it_needs(tmp_path):
    site.build(tmp_path / "site")
    built = tmp_path / "site"
    for name in [
        "index.html",
        "explore.html",
        "teams.html",
        "scoreboard.html",
        "draw.js",
        "maps.js",
    ] + DATA_FILES:
        assert (built / name).exists()


def test_every_page_credits_statsbomb_with_name_and_logo():
    for page in (ROOT / "app").glob("*.html"):
        text = page.read_text(encoding="utf-8")
        assert "Data: StatsBomb" in text
        assert "img/statsbomb.png" in text


def test_published_files_hold_no_raw_records():
    published = [*(ROOT / "app" / "data").glob("*"), ROOT / "scoreboard" / "versions.json"]
    for path in published:
        text = path.read_text(encoding="utf-8")
        assert not [name for name in RAW_FIELDS if name in text]


def test_the_exported_rates_are_probabilities():
    model = json.loads((ROOT / "app" / "data" / "v0.json").read_text(encoding="utf-8"))
    assert all(0 <= rate <= 1 for row in model["rates"] for rate in row)
    assert len(model["rates"]) * model["square"] == 120
    assert len(model["rates"][0]) * model["square"] == 40


def test_the_explore_page_shows_consistent_counts():
    content = json.loads((ROOT / "app" / "data" / "explore.json").read_text(encoding="utf-8"))
    for kind in ["all", "foot", "head"]:
        assert sum(z[kind]["shots"] for z in content["zones"]) == content["total"][kind]["shots"]
        for zone in content["zones"]:
            if zone[kind]["shots"]:
                rate = zone[kind]["goals"] / zone[kind]["shots"]
                assert abs(rate - zone[kind]["value"]) < 0.0001
                assert zone[kind]["low"] <= zone[kind]["value"] <= zone[kind]["high"]


def test_the_scoreboard_lists_every_version_the_app_offers():
    board = json.loads((ROOT / "scoreboard" / "versions.json").read_text(encoding="utf-8"))
    versions = {v["id"]: v for v in board["versions"]}
    offered = [v for v in versions if versions[v]["status"] != "rejected"]
    assert offered == ["v0", "v1", "v2", "v3"]
    assert versions["v1"]["gap_closed"] == 0
    for version in versions.values():
        low, high = version["interval"]
        assert low < version["log_loss"] < high
        lead = versions["v1"]["log_loss"] - version["log_loss"]
        whole = versions["v1"]["log_loss"] - board["statsbomb"]["log_loss"]
        assert abs(lead / whole - version["gap_closed"]) < 0.001


def test_the_chart_is_drawn_from_the_saved_results(tmp_path):
    site.build(tmp_path / "site")
    svg = (tmp_path / "site" / "img" / "progress.svg").read_text(encoding="utf-8")
    board = json.loads((ROOT / "scoreboard" / "versions.json").read_text(encoding="utf-8"))
    assert svg.count("<circle") == len(board["versions"])
    for version in board["versions"]:
        assert f"{version['gap_closed']:.0%}" in svg


def test_a_version_is_live_only_if_it_passed_the_gate():
    board = json.loads((ROOT / "scoreboard" / "versions.json").read_text(encoding="utf-8"))
    for version in board["versions"]:
        if version["status"] == "promoted":
            gate = version["gate"]
            assert gate["passed"] and gate["difference"]["high"] < 0


def test_the_pitch_maps_cover_the_attacking_half_with_probabilities():
    content = json.loads((ROOT / "app" / "data" / "maps.json").read_text(encoding="utf-8"))
    assert list(content["maps"]) == ["v2", "tree", "forest"]
    for grid in content["maps"].values():
        assert len(grid) * content["unit"] == 40
        assert len(grid[0]) * content["unit"] == 80
        assert all(0 <= p <= 1 for row in grid for p in row)
    tree = content["maps"]["tree"]
    assert len({p for row in tree for p in row}) < 100  # a tree paints a few blocks


def test_the_chart_keeps_its_shape_on_the_page(tmp_path):
    site.build(tmp_path / "site")
    svg = (tmp_path / "site" / "img" / "progress.svg").read_text(encoding="utf-8")
    width, height = svg.split('viewBox="0 0 ')[1].split('"')[0].split()
    page = (tmp_path / "site" / "scoreboard.html").read_text(encoding="utf-8")
    assert 'src="img/progress.svg"' in page
    assert f'width="{width}" height="{height}"' in page


def test_the_scoreboard_names_every_kind_of_shot_where_v3_is_clearly_worse():
    board = json.loads((ROOT / "scoreboard" / "versions.json").read_text(encoding="utf-8"))
    v3 = next(v for v in board["versions"] if v["id"] == "v3")
    run = json.loads((ROOT / "reports" / "runs" / "E038.json").read_text(encoding="utf-8"))
    worse = {n for n, g in run["details"].items() if g["v3_minus_v2"]["low"] > 0}
    assert {w["group"] for w in v3["worse_than_v2"]} == worse


def test_only_the_newest_promoted_version_is_called_live(tmp_path):
    site.build(tmp_path / "site")
    svg = (tmp_path / "site" / "img" / "progress.svg").read_text(encoding="utf-8")
    assert svg.count("· Live") == 1 and "v3 · Live" in svg
