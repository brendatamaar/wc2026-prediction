"""Anytime-goalscorer layer (additive, shared by every model).

Each team's modeled goal count is thinned multinomially into its players:
every goal team T scores is attributed to player p with probability equal
to p's share of T's tournament goal production,

    w_p = nu * xG_p + (1 - nu) * Goals_p     (nu: config scorers.xg_blend_nu)
    s_p = w_p / sum over T's available players' w

Goals_p is the FIFA player file's count plus any post-file goal events
passed via ``extra_goals`` (the semifinal goals from ``semifinal_data/``,
loaded by :func:`data.load_semifinal_goal_events` -- the FIFA file predates
the semifinals). The xG component necessarily stays at the FIFA file's
vintage: no per-player semifinal xG exists in any source, so a semifinal
goal enters the blend at weight (1 - nu) rather than being invented an xG.

Given the model's final renormalized score grid, T's goal-count pmf is the
grid marginal, and

    P(p scores)  = 1 - sum_k P_T(k) * (1 - s_p)^k
    E[goals_p]   = s_p * sum_k k * P_T(k)

so scorer probabilities are exactly consistent with the grid each model
actually reported (Dixon-Coles tau, GH averaging, truncation and all) --
no second, independent Poisson assumption. Design choices, in the spirit
of the closed-form/no-RNG rules the rest of the pipeline follows:

- Production shares implicitly carry playing time: a player accrued his
  Goals/xG in the minutes he actually played, and pre-match there is no
  lineup information that would justify a separate expected-minutes
  reweighting.
- Players ruled out for the fixture (availability.json suspensions, the
  same :func:`model_layered.is_out_for_fixture` semantics Layer 3 uses)
  are excluded and the remaining shares renormalized -- coherent with
  Layer 3 having already shrunk the team lambda for the absence.
- Goalkeepers and unused squad players carry w_p ~= 0 and drop out
  naturally; entries with null stats (unused third keepers) count as 0.
- Own goals are ignored: the thinning attributes every team goal to one
  of the team's own players.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model_layered import is_out_for_fixture


@dataclass(frozen=True)
class ScorerPrediction:
    """One player's anytime-scorer line for one fixture under one model."""

    player: str
    team: str
    share: float  # s_p, share of the team's available production
    expected_goals: float  # s_p * E[team goals]
    p_anytime: float  # P(p scores >= 1)

    def to_json_dict(self) -> dict:
        return {
            "player": self.player,
            "team": self.team,
            "share": self.share,
            "expected_goals": self.expected_goals,
            "p_anytime": self.p_anytime,
        }


def team_goal_pmf(grid: np.ndarray, side: str) -> np.ndarray:
    """Marginal goal-count pmf for one side of a renormalized score grid
    (grid[i, j] = P(home i, away j), so home marginalizes over columns)."""
    if side == "home":
        return grid.sum(axis=1)
    if side == "away":
        return grid.sum(axis=0)
    raise ValueError(f"side must be 'home' or 'away', got {side!r}")


def production_weight(stats: dict, nu: float, extra_goals: float = 0.0) -> float:
    """w_p = nu*xG + (1-nu)*(Goals + extra_goals); null fields (unused third
    keepers) count 0. ``extra_goals`` carries goal events newer than the
    stats file (the semifinals)."""
    goals = float(stats.get("Goals") or 0.0) + extra_goals
    xg = float(stats.get("xG") or 0.0)
    return nu * xg + (1.0 - nu) * goals


def scorer_predictions(
    team: str,
    opponent: str,
    goal_pmf: np.ndarray,
    fifa_player_stats: dict,
    availability: dict,
    nu: float,
    extra_goals: dict[str, int] | None = None,
) -> list[ScorerPrediction]:
    """Every positive-share scorer line for ``team``, descending share.

    ``extra_goals`` (``"Team:Player"`` -> count, the FIFA player file's key
    convention) adds post-file goal events to the goals component. Ties
    break on player name so output ordering is deterministic.
    """
    extra = extra_goals or {}
    out = {
        entry["player"]
        for entry in availability.get("suspensions", [])
        if is_out_for_fixture(entry, team, opponent)
    }
    weights: dict[str, float] = {}
    for key, entry in fifa_player_stats.items():
        if entry["team"] != team or entry["name"] in out:
            continue
        w = production_weight(entry["stats"], nu, float(extra.get(key, 0)))
        if w > 0.0:
            weights[entry["name"]] = w
    total = sum(weights.values())
    if total <= 0.0:
        raise ValueError(f"no positive-production players available for {team!r}")

    k = np.arange(len(goal_pmf))
    mean_goals = float((k * goal_pmf).sum())
    preds = []
    for name, w in weights.items():
        share = w / total
        p_anytime = 1.0 - float((goal_pmf * (1.0 - share) ** k).sum())
        preds.append(
            ScorerPrediction(
                player=name,
                team=team,
                share=share,
                expected_goals=share * mean_goals,
                p_anytime=p_anytime,
            )
        )
    preds.sort(key=lambda p: (-p.share, p.player))
    return preds
