"""Scorer-layer tests (scorers.py): production weights, share normalization,
the grid-thinning identity P(scores) = 1 - pgf(1 - s), suspension exclusion,
and an end-to-end sanity pass on the real data files."""

import json
import math

import numpy as np
import pytest

from wc2026.data import load_fifa_player_stats
from wc2026.scorers import (
    production_weight,
    scorer_predictions,
    team_goal_pmf,
)


def _entry(team: str, name: str, goals, xg) -> dict:
    return {"team": team, "name": name, "stats": {"Goals": goals, "xG": xg}}


def _stats_file(*entries: dict) -> dict:
    return {f"{e['team']}:{e['name']}": e for e in entries}


NO_ABSENCES: dict = {"suspensions": []}

#: P(0 goals)=0.5, P(2 goals)=0.5 -- closed forms below are exact.
TWO_POINT_PMF = np.array([0.5, 0.0, 0.5])


class TestProductionWeight:
    def test_blends_goals_and_xg(self) -> None:
        assert production_weight({"Goals": 4, "xG": 2.0}, nu=0.5) == pytest.approx(3.0)
        assert production_weight({"Goals": 4, "xG": 2.0}, nu=0.0) == pytest.approx(4.0)
        assert production_weight({"Goals": 4, "xG": 2.0}, nu=1.0) == pytest.approx(2.0)

    def test_null_stats_count_zero(self) -> None:
        # Unused third keepers carry null Goals/xG in the real file.
        assert production_weight({"Goals": None, "xG": None}, nu=0.5) == 0.0


class TestTeamGoalPmf:
    def test_marginal_orientation(self) -> None:
        # grid[i, j] = P(home i, away j): all mass on (home=1, away=0).
        grid = np.zeros((3, 3))
        grid[1, 0] = 1.0
        assert team_goal_pmf(grid, "home")[1] == 1.0
        assert team_goal_pmf(grid, "away")[0] == 1.0

    def test_rejects_unknown_side(self) -> None:
        with pytest.raises(ValueError, match="side"):
            team_goal_pmf(np.eye(2), "neutral")


class TestScorerPredictions:
    def test_shares_sum_to_one_sorted_descending(self) -> None:
        stats = _stats_file(
            _entry("X", "A", 3, 3.0),
            _entry("X", "B", 1, 1.0),
            _entry("X", "C", 0, 2.0),
            _entry("X", "Keeper", 0, 0.0),  # zero production -> excluded
        )
        preds = scorer_predictions("X", "Y", TWO_POINT_PMF, stats, NO_ABSENCES, nu=0.5)
        assert sum(p.share for p in preds) == pytest.approx(1.0)
        assert [p.player for p in preds] == ["A", "B", "C"]  # weights 3, 1, 1 -> tie on name
        assert preds[1].share == preds[2].share
        assert all(p1.share >= p2.share for p1, p2 in zip(preds, preds[1:]))
        assert all(p.team == "X" for p in preds)
        assert "Keeper" not in {p.player for p in preds}

    def test_thinning_identity_on_two_point_pmf(self) -> None:
        # One player with share 0.5 of a 50/50 {0, 2}-goal team:
        # P(scores) = 1 - [0.5 + 0.5 * (1 - 0.5)^2] = 0.375; E = 0.5 * 1.0.
        stats = _stats_file(_entry("X", "A", 1, 1.0), _entry("X", "B", 1, 1.0))
        preds = scorer_predictions("X", "Y", TWO_POINT_PMF, stats, NO_ABSENCES, nu=0.5)
        for p in preds:
            assert p.share == pytest.approx(0.5)
            assert p.p_anytime == pytest.approx(0.375)
            assert p.expected_goals == pytest.approx(0.5)

    def test_expected_goals_decompose_team_mean(self) -> None:
        stats = _stats_file(
            _entry("X", "A", 5, 4.0), _entry("X", "B", 2, 3.0), _entry("X", "C", 1, 0.5)
        )
        pmf = np.array([0.2, 0.3, 0.3, 0.2])
        preds = scorer_predictions("X", "Y", pmf, stats, NO_ABSENCES, nu=0.5)
        team_mean = float((np.arange(4) * pmf).sum())
        assert sum(p.expected_goals for p in preds) == pytest.approx(team_mean)

    def test_poisson_pmf_reproduces_poisson_thinning(self) -> None:
        # Against a (truncated) Poisson pmf the identity collapses to the
        # textbook 1 - exp(-s * lam) up to truncation error.
        lam, share = 1.4, 0.25
        k = np.arange(15)
        pmf = np.exp(-lam) * lam**k / np.array([math.factorial(int(i)) for i in k])
        pmf /= pmf.sum()
        stats = _stats_file(_entry("X", "A", 1, 1.0), _entry("X", "B", 3, 3.0))
        preds = scorer_predictions("X", "Y", pmf, stats, NO_ABSENCES, nu=0.5)
        p_a = next(p for p in preds if p.player == "A")
        assert p_a.share == pytest.approx(share)
        assert p_a.p_anytime == pytest.approx(1.0 - math.exp(-share * lam), abs=1e-6)

    def test_suspended_player_excluded_and_shares_renormalized(self) -> None:
        stats = _stats_file(_entry("X", "A", 2, 2.0), _entry("X", "B", 2, 2.0))
        availability = {
            "suspensions": [
                {"team": "X", "player": "A", "position": "Forward", "out_for": ["vs Y (Final)"]}
            ]
        }
        preds = scorer_predictions("X", "Y", TWO_POINT_PMF, stats, availability, nu=0.5)
        assert [p.player for p in preds] == ["B"]
        assert preds[0].share == pytest.approx(1.0)

    def test_other_teams_suspensions_ignored(self) -> None:
        stats = _stats_file(_entry("X", "A", 2, 2.0), _entry("X", "B", 2, 2.0))
        availability = {
            "suspensions": [
                {"team": "Z", "player": "A", "position": "Forward", "out_for": ["vs Y (Final)"]}
            ]
        }
        preds = scorer_predictions("X", "Y", TWO_POINT_PMF, stats, availability, nu=0.5)
        assert {p.player for p in preds} == {"A", "B"}

    def test_zero_production_team_raises(self) -> None:
        stats = _stats_file(_entry("X", "Keeper", 0, 0.0))
        with pytest.raises(ValueError, match="no positive-production"):
            scorer_predictions("X", "Y", TWO_POINT_PMF, stats, NO_ABSENCES, nu=0.5)

    def test_extra_goals_shift_shares(self) -> None:
        # A and B tie on file production; one post-file goal for B must give
        # B the larger share -- and grant a share to C, who has none on file.
        stats = _stats_file(
            _entry("X", "A", 2, 2.0), _entry("X", "B", 2, 2.0), _entry("X", "C", 0, 0.0)
        )
        extra = {"X:B": 1, "X:C": 1}
        preds = scorer_predictions(
            "X", "Y", TWO_POINT_PMF, stats, NO_ABSENCES, nu=0.5, extra_goals=extra
        )
        by_name = {p.player: p for p in preds}
        # weights: A = 2, B = 0.5*2 + 0.5*3 = 2.5, C = 0.5*0 + 0.5*1 = 0.5
        assert by_name["B"].share > by_name["A"].share
        assert by_name["A"].share == pytest.approx(2.0 / 5.0)
        assert by_name["B"].share == pytest.approx(2.5 / 5.0)
        assert by_name["C"].share == pytest.approx(0.5 / 5.0)
        assert sum(p.share for p in preds) == pytest.approx(1.0)


class TestRealData:
    def test_semifinalists_end_to_end(self, data_dir) -> None:
        """Real files: shares normalize, probabilities are proper, null-stat
        third keepers don't crash the loader path, Messi tops Argentina."""
        stats = load_fifa_player_stats(data_dir / "fifa_player_stats_semifinalists.json")
        availability = json.loads(
            (data_dir / "availability.json").read_text(encoding="utf-8")
        )
        pmf = np.array([0.3, 0.4, 0.2, 0.1])
        for team in ("France", "Spain", "England", "Argentina"):
            preds = scorer_predictions(team, "Opponent", pmf, stats, availability, nu=0.5)
            assert sum(p.share for p in preds) == pytest.approx(1.0)
            assert all(0.0 < p.p_anytime < 1.0 for p in preds)
            assert all(0.0 < p.share <= 1.0 for p in preds)
        arg = scorer_predictions("Argentina", "Spain", pmf, stats, availability, nu=0.5)
        assert arg[0].player == "Lionel Messi"
