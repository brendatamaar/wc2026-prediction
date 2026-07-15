"""DOCS_C2.md section 6 test 9 (score hand-example) plus coverage of
``wc2026 score``'s parsing, grading, and n/a-for-missing-dump behavior
(section 5)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from wc2026.cli import main
from wc2026.score import (
    ModelScore,
    RealizedResult,
    build_score_report,
    parse_result,
    score_dump,
    score_fixture,
)

# --- parse_result -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "home_goals", "away_goals", "outcome"),
    [("2-1", 2, 1, "H"), ("0-0", 0, 0, "D"), ("1-3", 1, 3, "A")],
)
def test_parse_result(text: str, home_goals: int, away_goals: int, outcome: str) -> None:
    result = parse_result(text)
    assert result.home_goals == home_goals
    assert result.away_goals == away_goals
    assert result.outcome == outcome


@pytest.mark.parametrize("bad", ["2:1", "2-1-0", "a-1", "2-b", "-1-2"])
def test_parse_result_rejects_malformed_input(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_result(bad)


# --- test 9: score hand-example -----------------------------------------


def test_score_hand_example_log_loss_is_ln2() -> None:
    """DOCS_C2.md section 6 test 9: a dump with P(win)=0.5 and result
    matching => log-loss = ln 2."""
    dump = {
        "model": "c",
        "p_home_win": 0.5,
        "p_draw": 0.3,
        "p_away_win": 0.2,
        "grid": [[0.5, 0.1], [0.1, 0.3]],
    }
    result = RealizedResult(home_goals=1, away_goals=0)  # home win
    score = score_dump(dump, result)
    assert score.wdw_log_loss == pytest.approx(math.log(2))


def test_score_dump_scoreline_log_loss_reads_grid_cell() -> None:
    dump = {
        "model": "c",
        "p_home_win": 0.5,
        "p_draw": 0.3,
        "p_away_win": 0.2,
        "grid": [[0.5, 0.1], [0.1, 0.3]],
    }
    score = score_dump(dump, RealizedResult(home_goals=1, away_goals=1))
    assert score.scoreline_log_loss == pytest.approx(-math.log(0.3))


def test_score_dump_scoreline_out_of_grid_is_none() -> None:
    dump = {
        "model": "c",
        "p_home_win": 0.5,
        "p_draw": 0.3,
        "p_away_win": 0.2,
        "grid": [[0.5, 0.1], [0.1, 0.3]],  # max_goals = 1
    }
    score = score_dump(dump, RealizedResult(home_goals=5, away_goals=0))
    assert score.scoreline_log_loss is None
    assert score.wdw_log_loss is not None  # W/D/W grading is unaffected


# --- score_fixture: n/a for models never run for this fixture -----------


def test_score_fixture_missing_dump_is_all_none(tmp_path: Path) -> None:
    scores = score_fixture("FRA-ESP", RealizedResult(1, 0), tmp_path)
    assert scores == [ModelScore(m, None, None) for m in ("a", "b", "c", "b2", "c2")]


def test_score_fixture_reads_present_dump_and_skips_absent(tmp_path: Path) -> None:
    dump = {
        "model": "c",
        "p_home_win": 0.4,
        "p_draw": 0.3,
        "p_away_win": 0.3,
        "grid": [[0.4, 0.1], [0.1, 0.1]],
    }
    (tmp_path / "prediction_FRA-ESP_c.json").write_text(json.dumps(dump), encoding="utf-8")

    scores = score_fixture("FRA-ESP", RealizedResult(1, 0), tmp_path)
    by_model = {s.model: s for s in scores}
    assert by_model["a"] == ModelScore("a", None, None)
    assert by_model["c"].wdw_log_loss == pytest.approx(-math.log(0.4))
    assert by_model["c"].scoreline_log_loss == pytest.approx(-math.log(0.1))


def test_build_score_report_shape() -> None:
    scores = [ModelScore("c", 0.5, 0.7), ModelScore("a", None, None)]
    report = build_score_report("FRA-ESP", RealizedResult(2, 1), scores)
    assert report["fixture"] == "FRA-ESP"
    assert report["result"] == {"home_goals": 2, "away_goals": 1, "outcome": "H"}
    assert report["scores"] == [
        {"model": "c", "wdw_log_loss": 0.5, "scoreline_log_loss": 0.7},
        {"model": "a", "wdw_log_loss": None, "scoreline_log_loss": None},
    ]


# --- CLI integration ------------------------------------------------------


def test_cli_score_writes_report_and_prints_na_for_missing_models(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import wc2026.cli as cli_module

    monkeypatch.chdir(repo_root)
    monkeypatch.setattr(cli_module, "OUTPUTS_DIR", tmp_path)

    dump = {
        "model": "c",
        "p_home_win": 0.4,
        "p_draw": 0.3,
        "p_away_win": 0.3,
        "grid": [[0.4, 0.1], [0.1, 0.1]],
    }
    (tmp_path / "prediction_FRA-ESP_c.json").write_text(json.dumps(dump), encoding="utf-8")

    rc = main(["score", "--match", "FRA-ESP", "--result", "1-0"])
    assert rc == 0

    out = capsys.readouterr().out
    assert "France" in out and "Spain" in out
    assert "n/a" in out

    report = json.loads((tmp_path / "score_FRA-ESP.json").read_text(encoding="utf-8"))
    assert report["result"] == {"home_goals": 1, "away_goals": 0, "outcome": "H"}
    c_row = next(s for s in report["scores"] if s["model"] == "c")
    assert c_row["wdw_log_loss"] == pytest.approx(-math.log(0.4))
    assert c_row["scoreline_log_loss"] == pytest.approx(-math.log(0.1))


def test_cli_score_rejects_malformed_result(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import wc2026.cli as cli_module

    monkeypatch.chdir(repo_root)
    monkeypatch.setattr(cli_module, "OUTPUTS_DIR", tmp_path)

    rc = main(["score", "--match", "FRA-ESP", "--result", "garbage"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err
