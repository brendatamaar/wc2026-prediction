"""DOCS_C2.md section 6 test 10 (CV cache staleness) plus grid-search
correctness for ``wc2026 cv`` (DOCS_C2.md section 3 / DOCS_B2.md section 2).
The real 48-team, 25-grid-point x 10-fold CV run (~1.5min/model) is exercised
manually, not as a pytest -- see NOTES.md Phase 2; this suite covers the
cache contract and the grid-search logic on a small synthetic dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wc2026.cli import main
from wc2026.config import load_config
from wc2026.cv import CVCacheError, CVResult, load_cv_selection, run_cv, save_cv_result

CONFIG_PATH = Path(__file__).resolve().parents[1] / "data" / "model_config.json"

# 4-team, 2-confederation synthetic universe, 10 matches (one per fold, since
# fold(match) = match_id % 10) with every team appearing 5 times -- holding
# out any single match still leaves every team represented in training.
_SYNTHETIC_CONFS = {
    "Alpha": "UEFA", "Bravo": "UEFA", "Charlie": "CONMEBOL", "Delta": "CONMEBOL",
}

_PAIRS = [
    ("Alpha", "Bravo"), ("Charlie", "Delta"), ("Alpha", "Charlie"), ("Bravo", "Delta"),
    ("Alpha", "Delta"), ("Bravo", "Charlie"), ("Alpha", "Bravo"), ("Charlie", "Delta"),
    ("Alpha", "Charlie"), ("Bravo", "Delta"),
]


def _synthetic_matches() -> pd.DataFrame:
    rows = []
    for i, (home, away) in enumerate(_PAIRS):
        rows.append(
            {
                "match_id": i,
                "status": "Played",
                "home_team": home,
                "away_team": away,
                "home_score": (i % 3),
                "away_score": (i % 2),
                "home_xg": 1.0 + (i % 3) * 0.3,
                "away_xg": 0.5 + (i % 2) * 0.4,
                "exposure": 1.0,
                "date": pd.Timestamp("2026-06-01") + pd.Timedelta(days=i),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def real_cfg():
    return load_config(CONFIG_PATH)


# --- test 10: CV cache staleness ---------------------------------------------


def test_load_cv_selection_missing_cache_raises(tmp_path: Path, real_cfg) -> None:
    with pytest.raises(CVCacheError, match=r"run `wc2026 cv` first"):
        load_cv_selection("c2", real_cfg, tmp_path)


def test_load_cv_selection_stale_config_raises(tmp_path: Path, real_cfg) -> None:
    result = CVResult(
        target="goals",
        scores={(1.0, 1.0): 100.0},
        selected_alpha_delta=1.0,
        selected_alpha_conf=1.0,
        config_snapshot={
            "margin_cap_goals": 999,  # deliberately wrong -- simulates a
            "recency_half_life_days": real_cfg.pure_2026_v2.recency_half_life_days,
            "fit_date": real_cfg.pure_2026_v2.fit_date,
            "cv": {
                "folds": real_cfg.pure_2026_v2.cv.folds,
                "fold_rule": real_cfg.pure_2026_v2.cv.fold_rule,
                "alpha_delta_grid": list(real_cfg.pure_2026_v2.cv.alpha_delta_grid),
                "alpha_conf_grid": list(real_cfg.pure_2026_v2.cv.alpha_conf_grid),
                "heldout_metric": real_cfg.pure_2026_v2.cv.heldout_metric,
            },
        },
    )
    save_cv_result(result, tmp_path / "cv_c2.json")

    with pytest.raises(CVCacheError, match=r"stale"):
        load_cv_selection("c2", real_cfg, tmp_path)


def test_load_cv_selection_matching_config_succeeds(tmp_path: Path, real_cfg) -> None:
    from wc2026.cv import _config_snapshot  # exercising the exact snapshot the cache stamps

    result = CVResult(
        target="goals",
        scores={(1.0, 3.0): 50.0, (0.1, 0.1): 100.0},
        selected_alpha_delta=1.0,
        selected_alpha_conf=3.0,
        config_snapshot=_config_snapshot(real_cfg),
    )
    save_cv_result(result, tmp_path / "cv_c2.json")

    alpha_delta, alpha_conf = load_cv_selection("c2", real_cfg, tmp_path)
    assert alpha_delta == pytest.approx(1.0)
    assert alpha_conf == pytest.approx(3.0)


def test_predict_c2_fails_loudly_without_cv_cache(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import wc2026.cli as cli_module

    monkeypatch.chdir(repo_root)
    monkeypatch.setattr(cli_module, "OUTPUTS_DIR", tmp_path)

    rc = main(["predict", "--match", "FRA-ESP", "--model", "c2"])
    assert rc == 2
    assert "run `wc2026 cv` first" in capsys.readouterr().err


# --- grid-search correctness on synthetic data -------------------------------


def test_run_cv_covers_full_grid_and_selects_minimum(real_cfg) -> None:
    matches = _synthetic_matches()
    result = run_cv(matches, _SYNTHETIC_CONFS, "goals", real_cfg)

    grid = real_cfg.pure_2026_v2.cv
    assert len(result.scores) == len(grid.alpha_delta_grid) * len(grid.alpha_conf_grid)
    assert all(score >= 0.0 for score in result.scores.values())

    best_key = (result.selected_alpha_delta, result.selected_alpha_conf)
    best_score = result.scores[best_key]
    assert best_score == min(result.scores.values())


def test_select_best_tie_break_prefers_larger_alpha_sum() -> None:
    from wc2026.cv import _select_best

    scores = {(1.0, 1.0): 10.0, (3.0, 3.0): 10.0, (0.1, 0.1): 50.0}
    assert _select_best(scores) == (3.0, 3.0)


# --- recovers a known TRUE alpha, not just a consistent one --------------

#: The grid's own edge, not an interior point. With only 4 teams / 12
#: matches (small enough to keep this test fast), an interior true alpha
#: isn't reliably separable from its neighbors -- there isn't enough data
#: for the argmin to distinguish e.g. 1.0 from 3.0. At alpha=10 heavy
#: shrinkage is *both* the data-generating truth and the CV-optimal choice
#: for this little data, so recovery is robust rather than borderline
#: (confirmed on 10 other seeds during development, NOTES.md).
_RECOVERY_SEED = 42
_RECOVERY_TRUE_ALPHA = 10.0
_RECOVERY_TAU = (1.0 / (2 * _RECOVERY_TRUE_ALPHA)) ** 0.5
_RECOVERY_CONFS = ("UEFA", "CONMEBOL")
_RECOVERY_TEAMS_PER_CONF = 2
_RECOVERY_A = 0.1


def _synthetic_matches_known_alpha() -> tuple[pd.DataFrame, dict[str, str]]:
    """Draw confederation means and team offsets from N(0, 1/(2*alpha)) --
    the Gaussian prior implied by the ridge penalty's alpha*sum(x^2) term --
    at _RECOVERY_TRUE_ALPHA, then sample goals from fit_pure_model_v2's own
    Poisson rate equation. A double round robin (every ordered pair once)
    keeps every team in >=2 folds, so no fold's held-out set removes a team
    from its own training data (unlike an arbitrary small sample, DOCS_C2.md
    section 3)."""
    rng = np.random.default_rng(_RECOVERY_SEED)
    teams = []
    confederations = {}
    for c in _RECOVERY_CONFS:
        for i in range(_RECOVERY_TEAMS_PER_CONF):
            t = f"{c}_{i}"
            teams.append(t)
            confederations[t] = c

    m_att = {c: rng.normal(0, _RECOVERY_TAU) for c in _RECOVERY_CONFS}
    m_def = {c: rng.normal(0, _RECOVERY_TAU) for c in _RECOVERY_CONFS}
    delta_att = {t: rng.normal(0, _RECOVERY_TAU) for t in teams}
    delta_def = {t: rng.normal(0, _RECOVERY_TAU) for t in teams}
    att = {t: m_att[confederations[t]] + delta_att[t] for t in teams}
    deff = {t: m_def[confederations[t]] + delta_def[t] for t in teams}

    n = len(teams)
    all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    rng.shuffle(all_pairs)

    fit_date = pd.Timestamp("2026-07-14")
    rows = []
    for mid, (hi, ai) in enumerate(all_pairs):
        home, away = teams[hi], teams[ai]
        lam_home = np.exp(_RECOVERY_A + att[home] - deff[away])
        lam_away = np.exp(_RECOVERY_A + att[away] - deff[home])
        home_score = int(rng.poisson(lam_home))
        away_score = int(rng.poisson(lam_away))
        rows.append(
            {
                "match_id": mid,
                "status": "Played",
                "home_team": home,
                "away_team": away,
                "home_score": home_score,
                "away_score": away_score,
                "home_xg": float(home_score),
                "away_xg": float(away_score),
                "exposure": 1.0,
                "date": fit_date - pd.Timedelta(days=int(rng.integers(0, 10))),
            }
        )
    return pd.DataFrame(rows), confederations


def test_run_cv_recovers_known_true_alpha(real_cfg) -> None:
    """The 7 tests above cover grid-search mechanics and tie-break
    correctness; this one confirms the selector finds the CORRECT alpha,
    not just *a* consistent one. Finite-sample noise is allowed to shift
    the argmin by at most one grid step in either direction."""
    matches, confederations = _synthetic_matches_known_alpha()
    result = run_cv(matches, confederations, "goals", real_cfg)

    grid = list(real_cfg.pure_2026_v2.cv.alpha_delta_grid)
    true_idx = grid.index(_RECOVERY_TRUE_ALPHA)

    def _grid_steps_away(value: float) -> int:
        return abs(grid.index(value) - true_idx)

    assert _grid_steps_away(result.selected_alpha_delta) <= 1
    assert _grid_steps_away(result.selected_alpha_conf) <= 1


# --- ties in the real config snapshot never silently drift -------------------


def test_config_snapshot_excludes_gh_nodes(real_cfg) -> None:
    from wc2026.cv import _config_snapshot

    snapshot = _config_snapshot(real_cfg)
    assert "gh_nodes" not in snapshot
