"""Section-8 tests 2 and 3: score grid and advancement algebra."""

import itertools

import numpy as np
import pytest

from wc2026.config import OutputConfig, ShootoutRecord
from wc2026.outcomes import evaluate_fixture, score_grid

LAMBDAS = [0.3, 0.8, 1.4, 2.1, 2.8, 3.1]


def make_output_config(pen_tilt_cap: float = 0.07) -> OutputConfig:
    return OutputConfig(
        max_goals_grid=10,
        et_lambda_factor=0.3333,
        pen_base=0.5,
        pen_tilt_cap=pen_tilt_cap,
        shootout_history_alltime={
            "France": ShootoutRecord(played=11, won=5),
            "Spain": ShootoutRecord(played=14, won=7),
            "England": ShootoutRecord(played=12, won=4),
            "Argentina": ShootoutRecord(played=23, won=15),
        },
    )


# --- test 2: grid ---------------------------------------------------------


@pytest.mark.parametrize(("lam", "mu"), list(itertools.product(LAMBDAS, LAMBDAS)))
def test_grid_sums_to_one_after_renormalization(lam: float, mu: float) -> None:
    grid, pre_mass = score_grid(lam, mu, rho=0.0, max_goals=10)
    assert grid.sum() == pytest.approx(1.0, abs=1e-12)
    assert pre_mass >= 0.999


@pytest.mark.parametrize("rho", [-0.15, -0.05, 0.1])
def test_grid_sums_to_one_with_dixon_coles_rho(rho: float) -> None:
    grid, pre_mass = score_grid(1.4, 1.1, rho=rho, max_goals=10)
    assert grid.sum() == pytest.approx(1.0, abs=1e-12)
    assert pre_mass >= 0.999
    assert np.all(grid >= 0.0)


def test_grid_fails_loudly_at_spec_boundary() -> None:
    """Documented DOCS.md deviation (see NOTES.md).

    Section 8 test 2 asks for pre-mass >= 0.999 "for lam, mu <= 3.5", but with
    max_goals=10 the retained mass at lam=mu=3.5 is poisson.cdf(10, 3.5)^2
    ~= 0.99797 < 0.999, so that boundary is mathematically unreachable. The
    section-5 assert is the binding rule: the grid must fail loudly instead
    of silently renormalizing away real probability mass.
    """
    with pytest.raises(ValueError, match="pre-normalization mass"):
        score_grid(3.5, 3.5, rho=0.0, max_goals=10)


# --- test 3: advancement algebra ------------------------------------------


@pytest.mark.parametrize(
    ("lam_home", "lam_away"),
    [(0.3, 2.8), (1.4, 1.1), (2.5, 0.4), (1.9, 1.9), (3.1, 0.9)],
)
@pytest.mark.parametrize("rho", [0.0, -0.12])
def test_advance_probabilities_sum_to_one(
    lam_home: float, lam_away: float, rho: float
) -> None:
    cfg = make_output_config()
    outcome = evaluate_fixture("France", "Spain", lam_home, lam_away, rho, cfg)
    assert outcome.p_home_advance + outcome.p_away_advance == pytest.approx(
        1.0, abs=1e-9
    )


def test_penalty_tilt_capped() -> None:
    # England (4/12) vs Argentina (15/23): raw tilt -0.159 must clip to the cap.
    cfg = make_output_config(pen_tilt_cap=0.07)
    outcome = evaluate_fixture("England", "Argentina", 1.3, 1.3, 0.0, cfg)
    assert outcome.p_pen_home == pytest.approx(0.43, abs=1e-12)
    assert outcome.p_home_advance + outcome.p_away_advance == pytest.approx(
        1.0, abs=1e-9
    )
