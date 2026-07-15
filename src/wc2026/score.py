"""``wc2026 score`` (DOCS_C2.md section 5): grades the pre-registered
prediction dumps against a realized result -- not a refit. For each
``outputs/prediction_<FIXTURE>_<model>.json`` present, reports (a) the
log-loss of the realized 90-minute W/D/W outcome (-ln p of what happened)
and (b) the log-loss of the exact realized 90' scoreline (-ln p of that
scoreline in the model's own grid). Models without a dump report n/a for
both. ``--result`` is always the 90-minute score, even if the match went to
extra time (DOCS_C2.md section 5) -- the grid this grades against is a 90'
grid, ET/penalties are a separate advance-probability layer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

#: Dump lookup order for ``score_fixture`` -- also the row order of the
#: printed table and the JSON report.
MODEL_ORDER = ("a", "b", "c", "b2", "c2")

MODEL_LABEL = {
    "a": "A/layered",
    "b": "B/pure-xg",
    "c": "C/pure-goals",
    "b2": "B2/pure-xg-v2",
    "c2": "C2/pure-goals-v2",
}


@dataclass(frozen=True)
class RealizedResult:
    """The realized 90-minute scoreline for one fixture."""

    home_goals: int
    away_goals: int

    @property
    def outcome(self) -> str:
        """"H"/"D"/"A" -- the realized W/D/W outcome."""
        if self.home_goals > self.away_goals:
            return "H"
        if self.home_goals < self.away_goals:
            return "A"
        return "D"


def parse_result(result: str) -> RealizedResult:
    """Parse ``--result``, e.g. ``"2-1"`` -- the 90-minute score."""
    parts = result.split("-")
    if len(parts) != 2:
        raise ValueError(
            f"--result must be '<home_goals>-<away_goals>', e.g. '2-1', got {result!r}"
        )
    try:
        home_goals, away_goals = int(parts[0]), int(parts[1])
    except ValueError as e:
        raise ValueError(
            f"--result must be '<home_goals>-<away_goals>', e.g. '2-1', got {result!r}"
        ) from e
    if home_goals < 0 or away_goals < 0:
        raise ValueError(f"--result goals must be non-negative, got {result!r}")
    return RealizedResult(home_goals, away_goals)


@dataclass(frozen=True)
class ModelScore:
    """One model's grade against a :class:`RealizedResult`. ``None`` fields
    mean the dump is missing (model not run for this fixture) or -- for
    ``scoreline_log_loss`` only -- the realized scoreline fell outside the
    model's grid (``max_goals_grid`` truncation)."""

    model: str
    wdw_log_loss: float | None
    scoreline_log_loss: float | None


def score_dump(dump: dict, result: RealizedResult) -> ModelScore:
    """Grade one already-loaded ``prediction_<FIXTURE>_<model>.json`` payload."""
    p_by_outcome = {
        "H": dump["p_home_win"],
        "D": dump["p_draw"],
        "A": dump["p_away_win"],
    }
    wdw_log_loss = -math.log(p_by_outcome[result.outcome])

    grid = dump["grid"]
    max_goals = len(grid) - 1
    if result.home_goals > max_goals or result.away_goals > max_goals:
        scoreline_log_loss = None
    else:
        scoreline_log_loss = -math.log(grid[result.home_goals][result.away_goals])

    return ModelScore(dump["model"], wdw_log_loss, scoreline_log_loss)


def score_fixture(match_code: str, result: RealizedResult, outputs_dir: Path) -> list[ModelScore]:
    """Grade every model's dump present for ``match_code``, in
    :data:`MODEL_ORDER`. Models with no dump on disk still get a row, with
    both fields ``None`` (printed as n/a)."""
    scores = []
    for model in MODEL_ORDER:
        path = Path(outputs_dir) / f"prediction_{match_code}_{model}.json"
        if not path.exists():
            scores.append(ModelScore(model, None, None))
            continue
        dump = json.loads(path.read_text(encoding="utf-8"))
        scores.append(score_dump(dump, result))
    return scores


def build_score_report(
    match_code: str, result: RealizedResult, scores: list[ModelScore]
) -> dict:
    """``outputs/score_<FIXTURE>.json`` payload (DOCS_C2.md section 5)."""
    return {
        "fixture": match_code,
        "result": {
            "home_goals": result.home_goals,
            "away_goals": result.away_goals,
            "outcome": result.outcome,
        },
        "scores": [
            {
                "model": s.model,
                "wdw_log_loss": s.wdw_log_loss,
                "scoreline_log_loss": s.scoreline_log_loss,
            }
            for s in scores
        ],
    }
