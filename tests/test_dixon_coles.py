"""Section-8 tests 1 and 8: tau hand-computed, and AET exposure scaling."""

import math

import pytest

from wc2026.dixon_coles import match_rates, tau

LAM, MU, RHO = 1.4, 1.1, -0.1


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        # Hand-computed at lam=1.4, mu=1.1, rho=-0.1:
        (0, 0, 1.0 - 1.4 * 1.1 * -0.1),  # 1.154
        (1, 0, 1.0 + 1.1 * -0.1),        # 0.89
        (0, 1, 1.0 + 1.4 * -0.1),        # 0.86
        (1, 1, 1.0 - -0.1),              # 1.1
    ],
)
def test_tau_low_score_cells(x: int, y: int, expected: float) -> None:
    assert tau(x, y, LAM, MU, RHO) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("x", "y"), [(2, 0), (0, 2), (2, 1), (1, 2), (3, 3), (10, 10)])
def test_tau_is_one_elsewhere(x: int, y: int) -> None:
    assert tau(x, y, LAM, MU, RHO) == 1.0


def test_tau_is_one_everywhere_when_rho_zero() -> None:
    for x in range(4):
        for y in range(4):
            assert tau(x, y, LAM, MU, 0.0) == 1.0


# --- test 8: exposure ------------------------------------------------------


def test_aet_exposure_scales_rate_by_four_thirds() -> None:
    """An AET match (120') contributes rate * (4/3) relative to a 90' match."""
    lam_90, mu_90 = match_rates(
        c=0.3, gamma=0.25, att_home=0.4, def_away=-0.1,
        att_away=0.2, def_home=-0.3, exposure=1.0, neutral=True,
    )
    lam_120, mu_120 = match_rates(
        c=0.3, gamma=0.25, att_home=0.4, def_away=-0.1,
        att_away=0.2, def_home=-0.3, exposure=120 / 90, neutral=True,
    )
    assert lam_120 == pytest.approx(lam_90 * 4 / 3, rel=1e-12)
    assert mu_120 == pytest.approx(mu_90 * 4 / 3, rel=1e-12)


def test_home_advantage_only_applies_to_home_rate() -> None:
    lam_neutral, mu_neutral = match_rates(
        c=0.0, gamma=0.25, att_home=0.0, def_away=0.0,
        att_away=0.0, def_home=0.0, exposure=1.0, neutral=True,
    )
    lam_home, mu_home = match_rates(
        c=0.0, gamma=0.25, att_home=0.0, def_away=0.0,
        att_away=0.0, def_home=0.0, exposure=1.0, neutral=False,
    )
    assert lam_neutral == pytest.approx(1.0)
    assert mu_neutral == pytest.approx(1.0)
    assert lam_home == pytest.approx(math.exp(0.25), rel=1e-9)
    assert mu_home == pytest.approx(mu_neutral)  # gamma never applies to the away rate
