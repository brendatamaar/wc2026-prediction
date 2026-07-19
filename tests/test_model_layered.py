"""Section-8 tests 6-7: Model A Layers 2-3 (DOCS.md sections 3.2-3.3)."""

from pathlib import Path

import pandas as pd
import pytest

from wc2026.config import load_config
from wc2026.data import load_fifa_player_stats, load_fifa_team_stats
from wc2026.dixon_coles import DixonColesFit
from wc2026.model_layered import apply_layer3, compute_form_factor

# --- test 6: Layer 2 hand-built micro-case -----------------------------------


def _flat_fit(teams: tuple[str, ...]) -> DixonColesFit:
    """A Model A fit with c = 0 and every att/def = 0, so every implied rate
    collapses to exp(0) = 1 and expected_for/expected_against can be hand-verified
    as "sum of exposures"."""
    zeros = {t: 0.0 for t in teams}
    return DixonColesFit(
        teams=teams,
        c=0.0,
        gamma=0.0,
        rho=0.0,
        att=dict(zeros),
        deff=dict(zeros),
        n_matches=2,
        ridge_alpha=0.01,
        fit_rho=True,
        converged=True,
    )


def test_layer2_form_factor_matches_hand_calculation() -> None:
    fit = _flat_fit(("Test", "Opp1", "Opp2"))

    wc2026_matches = pd.DataFrame(
        [
            {
                "status": "Played",
                "home_team": "Test",
                "away_team": "Opp1",
                "home_xg": 1.5,
                "away_xg": 0.5,
                "exposure": 1.0,
            },
            {
                "status": "Played",
                "home_team": "Opp2",
                "away_team": "Test",
                "home_xg": 0.3,
                "away_xg": 0.7,
                "exposure": 1.0,
            },
        ]
    )
    fifa_team_stats = {"Test": {"attack": {"xG": 2.0}}}

    factor = compute_form_factor(
        "Test", wc2026_matches, fit, fifa_team_stats, form_clip=(0.7, 1.4)
    )

    # c = att = def = 0 everywhere => every implied rate is exp(0) = 1, so
    # expected_for = expected_against = 1.0 + 1.0 = 2.0 by hand.
    xg_for_sum = 1.5 + 0.7  # Test's own xG in each match (home_xg, then away_xg)
    xg_against_sum = 0.5 + 0.3  # opponent's xG in each match
    assert factor.xg_for_sum == pytest.approx(xg_for_sum)
    assert factor.xg_against_sum == pytest.approx(xg_against_sum)
    assert factor.f_att_raw == pytest.approx(xg_for_sum / 2.0)
    assert factor.f_def_raw == pytest.approx(xg_against_sum / 2.0)

    # f_att_raw = 1.1 stays inside [0.7, 1.4]; f_def_raw = 0.4 clips to 0.7.
    assert factor.f_att == pytest.approx(1.1)
    assert factor.f_def == pytest.approx(0.7)

    # cross-check: |2.2 - 2.0| / 2.0 = 0.1 (10%, within the 15% tolerance).
    assert factor.cross_check_delta == pytest.approx(0.1)


# --- test 7: Layer 3 Quansah multiplier on Argentina's lambda ----------------


def test_layer3_quansah_multiplier_on_argentina_lambda(data_dir: Path) -> None:
    """England's Jarell Quansah suspension (ENG-ARG semifinal, since played) is
    no longer in the live availability.json, which is now scoped to the final
    (ESP-ARG) only. Build the suspension inline so this Layer 3 unit test stays
    pinned to a fixed case instead of tracking the tournament's current state."""
    cfg = load_config(data_dir / "model_config.json")
    fifa_player_stats = load_fifa_player_stats(
        data_dir / "fifa_player_stats_semifinalists.json"
    )
    fifa_team_stats = load_fifa_team_stats(data_dir / "fifa_team_stats_semifinalists.json")
    availability = {
        "suspensions": [
            {
                "team": "England",
                "player": "Jarell Quansah",
                "position": "Defender",
                "out_for": ["Semifinal vs Argentina (2026-07-15)"],
                "reason": (
                    "FIFA two-match ban for serious foul play (red card, R16 vs "
                    "Mexico, 2026-07-06, min 54). First match served in QF vs Norway."
                ),
                "returns": "Final, if England qualify",
            }
        ],
    }

    mult_home, mult_away, adjustments = apply_layer3(
        "England", "Argentina", availability, fifa_player_stats, fifa_team_stats, cfg.layered
    )

    assert mult_home == pytest.approx(1.0)
    assert 1.0 < mult_away < 1.02

    assert len(adjustments) == 1
    adj = adjustments[0]
    assert adj.player == "Jarell Quansah"
    assert adj.team == "England"
    assert adj.role == "defender/goalkeeper"
    assert adj.applies_to == "Argentina"
