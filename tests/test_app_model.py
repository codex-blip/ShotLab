"""The browser must give the same chances as Python. Runs app/model.js with Node."""

import json
import os
import shutil
import subprocess

import numpy as np
import polars as pl
import pytest

from shotlab.data.splits import ROOT
from shotlab.features.shot import feature_matrix
from shotlab.models.v3 import forest_chances
from shotlab.models.zones import square_index
from shotlab.scratch.logistic import sigmoid

NODE = shutil.which("node")
SCRIPT = """
import { readFileSync } from "node:fs";
import { chance } from "./model.mjs";
const { models, shots } = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(models.map((model) => shots.map((shot) => chance(model, shot)))));
"""


def published(version):
    return json.loads((ROOT / "app" / "data" / f"{version}.json").read_text(encoding="utf-8"))


def invented_shots():
    """Spots over the whole half, including the exact middle, the goal line and the posts."""
    rng = np.random.default_rng(0)
    x = np.r_[rng.uniform(60, 120, 500), 120, 120, 120, 119.5, 108]
    y = np.r_[rng.uniform(0, 80, 500), 40, 36, 80, 40, 40]
    flags = rng.random((5, len(x))) < 0.5
    names = ["header", "free_kick", "first_time", "counter", "aerial_won"]
    return pl.DataFrame({"x": x, "y": y, **dict(zip(names, flags, strict=True))})


def test_the_browser_and_python_agree(tmp_path):
    if NODE is None:
        assert "CI" not in os.environ, "CI must run this check."
        pytest.skip("Node is not installed.")
    shutil.copy(ROOT / "app" / "model.js", tmp_path / "model.mjs")
    (tmp_path / "run.mjs").write_text(SCRIPT, encoding="utf-8")
    models, shots = [published(v) for v in ("v0", "v1", "v2", "v3")], invented_shots()
    done = subprocess.run(
        [NODE, "run.mjs"],
        cwd=tmp_path,
        input=json.dumps({"models": models, "shots": shots.to_dicts()}),
        capture_output=True,
        text=True,
        check=True,
    )
    v0, *curves = (np.array(p) for p in json.loads(done.stdout))

    rates = np.array(models[0]["rates"])
    assert v0 == pytest.approx(rates[square_index(shots["x"], shots["y"], models[0]["square"])])

    table = shots.select(
        "x",
        "y",
        "first_time",
        "aerial_won",
        body_part=pl.when("header").then(pl.lit("Head")).otherwise(pl.lit("Right Foot")),
        shot_type=pl.when("free_kick").then(pl.lit("Free Kick")).otherwise(pl.lit("Open Play")),
        play_pattern=pl.when("counter").then(pl.lit("From Counter")).otherwise(pl.lit("Other")),
    )
    *lines, forest = models[1:]
    assert curves[-1] == pytest.approx(forest_chances(forest, table), abs=1e-9)
    for model, browser in zip(lines, curves[:-1], strict=True):
        names, weights = zip(*model["weights"].items(), strict=True)
        python = sigmoid(model["start"] + feature_matrix(table, list(names)) @ np.array(weights))
        assert browser == pytest.approx(python, abs=1e-9)
