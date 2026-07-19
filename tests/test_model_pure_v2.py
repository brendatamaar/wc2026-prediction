"""DOCS_C2.md section 6 / DOCS_B2.md section 5 tests for the Phase-1 scope of
the shared C2/B2 v2 routine: sections 1-2 (confederations, the hierarchical
objective) and the Phase-1 test list (1-4, 7, 8) plus B2's parameterization
and xG-cap-inertness additions (11, 15). GH averaging (5, 6, 12, 13) and the
``cv``/``score`` commands (9, 10) are later phases -- not covered here.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wc2026.data import load_confederations, load_wc2026_matches
from wc2026.model_pure_v2 import (
    cv_fold,
    fit_plain_ridge_reference,
    fit_pure_model_v2,
    recency_weight,
)
from wc2026.outcomes import score_grid

FIT_DATE = pd.Timestamp("2026-07-14")

# A tiny 4-team, 2-confederation synthetic universe for tests that don't need
# the real 48-team dataset.
_SYNTHETIC_CONFS = {
    "Alpha": "UEFA", "Bravo": "UEFA", "Charlie": "CONMEBOL", "Delta": "CONMEBOL",
}


def _synthetic_matches(third_match_home_score: int) -> pd.DataFrame:
    rows = [
        {
            "status": "Played", "home_team": "Alpha", "away_team": "Bravo",
            "home_score": 2, "away_score": 1, "home_xg": 1.8, "away_xg": 0.9,
            "exposure": 1.0, "date": pd.Timestamp("2026-07-01"),
        },
        {
            "status": "Played", "home_team": "Charlie", "away_team": "Delta",
            "home_score": 1, "away_score": 1, "home_xg": 1.1, "away_xg": 1.0,
            "exposure": 1.0, "date": pd.Timestamp("2026-07-02"),
        },
        {
            "status": "Played", "home_team": "Alpha", "away_team": "Charlie",
            "home_score": third_match_home_score, "away_score": 0,
            "home_xg": 2.5, "away_xg": 0.4,
            "exposure": 1.0, "date": pd.Timestamp("2026-07-03"),
        },
    ]
    return pd.DataFrame(rows)


# --- test 3: fold determinism and completeness ------------------------------


def test_cv_fold_partitions_played_rows(data_dir: Path) -> None:
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    played = matches[matches["status"] == "Played"]

    folds = [cv_fold(mid, 10) for mid in played["match_id"]]
    assert len(folds) == 102
    assert all(0 <= f < 10 for f in folds)
    assert set(folds) == set(range(10))  # every fold populated

    folds_again = [cv_fold(mid, 10) for mid in played["match_id"]]
    assert folds == folds_again  # deterministic, no RNG


# --- test 8: recency weights -------------------------------------------------


def test_recency_weight_half_life() -> None:
    assert recency_weight(FIT_DATE, FIT_DATE, 21) == pytest.approx(1.0)
    assert recency_weight(FIT_DATE - pd.Timedelta(days=21), FIT_DATE, 21) == pytest.approx(0.5)


# --- test 7: margin cap applied in fit only ----------------------------------


def test_margin_cap_applied_in_fit_only() -> None:
    at_cap = _synthetic_matches(third_match_home_score=5)
    over_cap = _synthetic_matches(third_match_home_score=7)

    # Heavier ridge than production (alpha=1) so this 3-match toy universe
    # doesn't produce an extreme lambda that trips outcomes.py's own
    # pre-normalization-mass guard below -- unrelated to what this test
    # checks (cap invariance), so it's tuned away rather than worked around.
    fit_at_cap = fit_pure_model_v2(
        at_cap, _SYNTHETIC_CONFS, "goals",
        alpha_delta=10.0, alpha_conf=10.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )
    fit_over_cap = fit_pure_model_v2(
        over_cap, _SYNTHETIC_CONFS, "goals",
        alpha_delta=10.0, alpha_conf=10.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )

    for t in fit_at_cap.teams:
        assert fit_at_cap.att[t] == pytest.approx(fit_over_cap.att[t], abs=1e-9)
        assert fit_at_cap.deff[t] == pytest.approx(fit_over_cap.deff[t], abs=1e-9)
    assert fit_at_cap.cap_bound_count == 0
    assert fit_over_cap.cap_bound_count == 1

    # The predicted grid still spans the full 0..max_goals range regardless
    # of what capped the fit -- the cap never touches prediction.
    lam_home, lam_away = fit_over_cap.lambdas("Alpha", "Charlie")
    grid, _pre_mass = score_grid(lam_home, lam_away, rho=0.0, max_goals=10)
    assert grid.shape == (11, 11)


# --- test 4: hierarchy reduction ---------------------------------------------


def test_hierarchy_reduction_large_alpha_conf_matches_flat_ridge(data_dir: Path) -> None:
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")

    hier = fit_pure_model_v2(
        matches, confederations, "goals",
        alpha_delta=1.0, alpha_conf=1e6, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )
    flat = fit_plain_ridge_reference(
        matches, confederations, "goals",
        alpha_delta=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )

    for t in hier.teams:
        assert hier.att[t] == pytest.approx(flat["att"][t], abs=1e-3)
        assert hier.deff[t] == pytest.approx(flat["def"][t], abs=1e-3)


# --- DOCS_B2.md test 11: shared routine parameterization ---------------------


def test_shared_routine_identical_behavior_when_xg_equals_goals() -> None:
    matches = _synthetic_matches(third_match_home_score=3)
    matches = matches.copy()
    matches["home_xg"] = matches["home_score"].astype(float)
    matches["away_xg"] = matches["away_score"].astype(float)

    fit_goals = fit_pure_model_v2(
        matches, _SYNTHETIC_CONFS, "goals",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )
    fit_xg = fit_pure_model_v2(
        matches, _SYNTHETIC_CONFS, "xg",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )

    assert fit_goals.a == pytest.approx(fit_xg.a, abs=1e-9)
    for t in fit_goals.teams:
        assert fit_goals.att[t] == pytest.approx(fit_xg.att[t], abs=1e-9)
        assert fit_goals.deff[t] == pytest.approx(fit_xg.deff[t], abs=1e-9)


# --- DOCS_B2.md test 15: xG cap inertness on real data -----------------------


def test_xg_margin_cap_never_binds_on_real_data(data_dir: Path) -> None:
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")

    fit = fit_pure_model_v2(
        matches, confederations, "xg",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )
    assert fit.cap_bound_count == 0


# --- smoke test: lambdas() on the real 48-team fit ---------------------------


def test_fit_pure_model_v2_lambdas_are_positive_on_real_data(data_dir: Path) -> None:
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")

    fit = fit_pure_model_v2(
        matches, confederations, "goals",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=FIT_DATE,
    )
    assert fit.converged
    lam_home, lam_away = fit.lambdas("France", "Spain")
    assert lam_home > 0.0
    assert lam_away > 0.0


# --- DOCS_B2.md test 12: dispersion recovery ---------------------------------

_DISPERSION_SEED = 123
_DISPERSION_CONFS = ("UEFA", "CONMEBOL")
_DISPERSION_TEAMS_PER_CONF = 6


def _synthetic_dispersion_matches() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """A 12-team, double-round-robin (132 matches / 264 observations) synthetic
    universe generated from the model's own Poisson rate equation at known
    att/def -- big enough that N - p_eff leaves a stable dispersion estimate.
    Alongside the raw Poisson draw, deterministically construct a
    variance-halved companion dataset (``y' = round(rate + (y - rate)/2)``,
    DOCS_B2.md section 5 test 12) for the "dispersion drops" half of the test.
    """
    rng = np.random.default_rng(_DISPERSION_SEED)
    teams = []
    confederations = {}
    for c in _DISPERSION_CONFS:
        for i in range(_DISPERSION_TEAMS_PER_CONF):
            t = f"{c}_{i}"
            teams.append(t)
            confederations[t] = c

    a = 0.1
    att = {t: rng.normal(0, 0.3) for t in teams}
    deff = {t: rng.normal(0, 0.3) for t in teams}

    n = len(teams)
    all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    rng.shuffle(all_pairs)

    fit_date = pd.Timestamp("2026-07-14")
    rows_full, rows_half = [], []
    for mid, (hi, ai) in enumerate(all_pairs):
        home, away = teams[hi], teams[ai]
        lam_home = math.exp(a + att[home] - deff[away])
        lam_away = math.exp(a + att[away] - deff[home])
        home_score = int(rng.poisson(lam_home))
        away_score = int(rng.poisson(lam_away))
        common = {
            "match_id": mid, "status": "Played", "home_team": home, "away_team": away,
            "exposure": 1.0, "date": fit_date - pd.Timedelta(days=int(rng.integers(0, 10))),
        }
        rows_full.append(
            {**common, "home_score": home_score, "away_score": away_score,
             "home_xg": float(home_score), "away_xg": float(away_score)}
        )
        half_home = round(lam_home + (home_score - lam_home) * 0.5)
        half_away = round(lam_away + (away_score - lam_away) * 0.5)
        rows_half.append(
            {**common, "home_score": half_home, "away_score": half_away,
             "home_xg": float(half_home), "away_xg": float(half_away)}
        )
    return pd.DataFrame(rows_full), pd.DataFrame(rows_half), confederations


def test_dispersion_recovers_near_one_on_synthetic_poisson_data() -> None:
    full, _half, confederations = _synthetic_dispersion_matches()
    fit = fit_pure_model_v2(
        full, confederations, "goals",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=pd.Timestamp("2026-07-14"),
    )
    assert 0.8 <= fit.dispersion_phi <= 1.2


def test_dispersion_drops_when_variance_is_halved() -> None:
    full, half, confederations = _synthetic_dispersion_matches()
    fit_date = pd.Timestamp("2026-07-14")
    fit_full = fit_pure_model_v2(
        full, confederations, "goals",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=fit_date,
    )
    fit_half = fit_pure_model_v2(
        half, confederations, "goals",
        alpha_delta=1.0, alpha_conf=1.0, margin_cap_goals=5,
        recency_half_life_days=21, fit_date=fit_date,
    )
    assert fit_half.dispersion_phi < fit_full.dispersion_phi
    assert fit_half.dispersion_phi < 0.8  # materially below 1, not just "lower"
