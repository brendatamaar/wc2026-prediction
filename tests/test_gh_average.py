"""DOCS_C2.md section 6 tests 5-6 and DOCS_B2.md section 5 test 13 for the
Gauss-Hermite uncertainty-propagation averaging (``gh_average.py``):

5. GH zero-variance limit reproduces the point-estimate outcome exactly.
6. Averaged grid mass sums to 1; advance complementarity holds.
13. Doubling the injected covariance (i.e. doubling phi_hat) widens the
    averaged distribution -- top-scoreline probability strictly decreases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wc2026.config import load_config
from wc2026.gh_average import gauss_hermite_average
from wc2026.outcomes import evaluate_fixture

HOME, AWAY = "France", "Spain"  # both have shootout_history_alltime entries


@pytest.fixture
def cfg(data_dir: Path):
    return load_config(data_dir / "model_config.json").output


# --- test 5: GH zero-variance limit ------------------------------------------


@pytest.mark.parametrize(
    "mean_log_lambda", [np.array([0.0, 0.0]), np.array([0.3, -0.1]), np.array([1.0, 0.5])]
)
def test_zero_variance_reproduces_point_estimate(cfg, mean_log_lambda) -> None:
    zero_sigma = np.zeros((2, 2))
    gh = gauss_hermite_average(HOME, AWAY, mean_log_lambda, zero_sigma, cfg, gh_nodes=7)

    lam_home, lam_away = np.exp(mean_log_lambda)
    point = evaluate_fixture(HOME, AWAY, float(lam_home), float(lam_away), rho=0.0, cfg=cfg)

    assert np.allclose(gh.outcome.grid, point.grid, atol=1e-9)
    assert gh.outcome.p_home_win == pytest.approx(point.p_home_win, abs=1e-9)
    assert gh.outcome.p_draw == pytest.approx(point.p_draw, abs=1e-9)
    assert gh.outcome.p_away_win == pytest.approx(point.p_away_win, abs=1e-9)
    assert gh.outcome.p_home_advance == pytest.approx(point.p_home_advance, abs=1e-9)
    for (i1, j1, p1), (i2, j2, p2) in zip(gh.outcome.top_scores, point.top_scores):
        assert (i1, j1) == (i2, j2)
        assert p1 == pytest.approx(p2, abs=1e-9)


# --- test 6: averaged grid mass = 1; advance complementarity ----------------


@pytest.mark.parametrize(
    "mean_log_lambda,sigma_u",
    [
        (np.array([0.0, 0.0]), np.array([[0.05, 0.0], [0.0, 0.05]])),
        (np.array([0.3, -0.1]), np.array([[0.1, 0.02], [0.02, 0.08]])),
        (np.array([-0.02, -0.13]), np.array([[0.224, -0.005], [-0.005, 0.233]])),
    ],
)
def test_averaged_grid_mass_and_advance_complementarity(cfg, mean_log_lambda, sigma_u) -> None:
    gh = gauss_hermite_average(HOME, AWAY, mean_log_lambda, sigma_u, cfg, gh_nodes=7)

    assert gh.outcome.grid.sum() == pytest.approx(1.0, abs=1e-9)
    assert gh.outcome.p_home_win + gh.outcome.p_draw + gh.outcome.p_away_win == pytest.approx(
        1.0, abs=1e-9
    )
    assert gh.outcome.p_home_advance + gh.outcome.p_away_advance == pytest.approx(1.0, abs=1e-9)


# --- DOCS_B2.md test 13: GH scaling widens the averaged distribution --------


def test_doubling_sigma_u_strictly_decreases_top_scoreline_probability(cfg) -> None:
    mean_log_lambda = np.array([0.3, -0.1])  # a clear-ish favorite, unambiguous top scoreline
    sigma_u = np.array([[0.02, 0.0], [0.0, 0.02]])

    gh_1x = gauss_hermite_average(HOME, AWAY, mean_log_lambda, sigma_u, cfg, gh_nodes=7)
    gh_2x = gauss_hermite_average(HOME, AWAY, mean_log_lambda, 2.0 * sigma_u, cfg, gh_nodes=7)

    # Compare the SAME scoreline's probability across both runs (not just
    # "top_scores[0]", which could in principle name a different cell).
    top_scoreline = gh_1x.outcome.top_scores[0][:2]
    prob_1x = next(p for i, j, p in gh_1x.outcome.top_scores if (i, j) == top_scoreline)
    prob_2x = next(p for i, j, p in gh_2x.outcome.top_scores if (i, j) == top_scoreline)

    assert prob_2x < prob_1x
