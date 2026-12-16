import json

from shotlab import site
from shotlab.data.splits import ROOT

RAW_FIELDS = ["statsbomb_xg", "freeze_frame", "end_location", "player", "match_id", "shot_id"]


def test_the_site_has_every_file_it_needs(tmp_path):
    site.build(tmp_path / "site")
    built = tmp_path / "site"
    for name in ["index.html", "scoreboard.html", "data/v0.json", "data/versions.json"]:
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
