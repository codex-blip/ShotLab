import pytest

from shotlab.evaluation import tracking

COLUMNS = (
    "id,date,git_commit,data_version,features,model,parameters,seed,expected_result,metrics,"
    "conclusion\n"
)


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "experiments.csv"
    path.write_text(COLUMNS)
    monkeypatch.setattr(tracking, "EXPERIMENTS", path)
    monkeypatch.setattr(tracking, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tracking, "current_commit", lambda: "abc1234")
    return path


def run(metrics):
    names = ["features", "model", "parameters", "seed", "expected_result", "conclusion"]
    tracking.record("E001", {"full": 1}, metrics=metrics, **dict.fromkeys(names, "-"))


def test_a_run_is_saved_once(log):
    run("log loss 0.3")
    first = log.read_text()
    run("log loss 0.3")
    assert log.read_text() == first
    assert "abc1234" in first


def test_an_old_result_cannot_be_changed(log):
    run("log loss 0.3")
    with pytest.raises(ValueError, match="E001"):
        run("log loss 0.2")
