"""Section-8 test 4: synthetic recovery of the section-3.1 fitting machinery.

Generate 2,000 Poisson matches from known att/def (3 teams) with rho=0 and no
decay (uniform weights), then fit and recover parameters within +-0.05. The
draw itself needs randomness (unlike the production pipeline, which is fully
closed-form) -- a fixed seed keeps the test itself deterministic.
"""

import numpy as np
import pandas as pd
import pytest

from wc2026.dixon_coles import fit_dixon_coles_core, match_rates

SEED = 42
N_MATCHES = 2_000
TRUE_C = 0.10
TRUE_GAMMA = 0.25
# Sums to zero, consistent with the identification penalty's gauge choice.
TRUE_ATT = {"Alpha": 0.4, "Bravo": 0.0, "Charlie": -0.4}
TRUE_DEF = {"Alpha": -0.3, "Bravo": 0.1, "Charlie": 0.2}
TEAMS = list(TRUE_ATT)
TOLERANCE = 0.05


def _generate_synthetic_matches() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(N_MATCHES):
        home, away = rng.choice(TEAMS, size=2, replace=False)
        neutral = bool(rng.integers(0, 2))
        lam, mu = match_rates(
            TRUE_C, TRUE_GAMMA,
            TRUE_ATT[home], TRUE_DEF[away],
            TRUE_ATT[away], TRUE_DEF[home],
            exposure=1.0, neutral=neutral,
        )
        rows.append(
            {
                "home_team": home,
                "away_team": away,
                "home_score": int(rng.poisson(lam)),
                "away_score": int(rng.poisson(mu)),
                "exposure": 1.0,
                "neutral": neutral,
            }
        )
    return pd.DataFrame(rows)


def test_synthetic_recovery_within_tolerance() -> None:
    matches = _generate_synthetic_matches()
    weights = np.ones(len(matches))  # "no decay"

    fit = fit_dixon_coles_core(
        matches, weights, ridge_alpha=0.01, fit_rho=False, rho_fixed=0.0
    )

    assert fit.converged
    assert fit.rho == 0.0
    assert fit.c == pytest.approx(TRUE_C, abs=TOLERANCE)
    assert fit.gamma == pytest.approx(TRUE_GAMMA, abs=TOLERANCE)
    for team in TEAMS:
        assert fit.att[team] == pytest.approx(TRUE_ATT[team], abs=TOLERANCE)
        assert fit.deff[team] == pytest.approx(TRUE_DEF[team], abs=TOLERANCE)
