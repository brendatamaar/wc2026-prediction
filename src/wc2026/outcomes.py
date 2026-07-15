"""Outcome layer shared by all models (DOCS.md section 5).

From a pair of 90-minute rates (lam_home, lam_away):

1. Score grid  P[i, j] = tau(i, j) * Pois(i; lam_home) * Pois(j; lam_away)
   for i, j in [0, max_goals]; tau uses the model's rho (rho = 0, i.e.
   tau == 1, for Models B/C). The grid is renormalized to sum exactly 1
   after asserting the pre-normalization mass >= 0.999 (fail loudly on
   excessive truncation).
2. W/D/W from the grid triangles, top-8 scorelines by probability.
3. Advancement: replay the grid at extra-time rates (lam * et_lambda_factor,
   tau recomputed at the ET rates), then a penalty shootout tilted by
   all-time shootout win rates, capped at pen_tilt_cap:

       p_pen(home) = clip(0.5 + (wr_home - wr_away) / 2,
                          0.5 - cap, 0.5 + cap)
       P(home adv) = P(win) + P(draw) * [ P(win|ET) + P(draw|ET) * p_pen ]

Everything is closed-form; P(home adv) + P(away adv) == 1 by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

from .config import OutputConfig
from .dixon_coles import tau

#: Minimum probability mass the truncated grid must retain (section 5).
MIN_PRE_NORMALIZATION_MASS = 0.999


def score_grid(
    lam_home: float, lam_away: float, rho: float = 0.0, max_goals: int = 10
) -> tuple[np.ndarray, float]:
    """Renormalized (max_goals+1)^2 score grid and its pre-normalization mass."""
    goals = np.arange(max_goals + 1)
    grid = np.outer(poisson.pmf(goals, lam_home), poisson.pmf(goals, lam_away))
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        grid[i, j] *= tau(i, j, lam_home, lam_away, rho)

    pre_mass = float(grid.sum())
    if pre_mass < MIN_PRE_NORMALIZATION_MASS:
        raise ValueError(
            f"score grid truncated too hard: pre-normalization mass {pre_mass:.6f} "
            f"< {MIN_PRE_NORMALIZATION_MASS} at lam_home={lam_home}, "
            f"lam_away={lam_away}, max_goals={max_goals}"
        )
    return grid / pre_mass, pre_mass


def win_draw_win(grid: np.ndarray) -> tuple[float, float, float]:
    """(P(home win), P(draw), P(away win)) from a renormalized grid."""
    p_home = float(np.tril(grid, -1).sum())  # i > j
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, 1).sum())  # i < j
    return p_home, p_draw, p_away


def top_scorelines(grid: np.ndarray, n: int = 8) -> tuple[tuple[int, int, float], ...]:
    """Top-n (home_goals, away_goals, probability), descending probability.

    Ties break on the lower scoreline so output ordering is deterministic.
    """
    cells = [
        (int(i), int(j), float(grid[i, j]))
        for i in range(grid.shape[0])
        for j in range(grid.shape[1])
    ]
    cells.sort(key=lambda cell: (-cell[2], cell[0], cell[1]))
    return tuple(cells[:n])


def penalty_prob_home(home_team: str, away_team: str, cfg: OutputConfig) -> float:
    """Shootout probability for the home side, tilted by all-time win rates."""
    wr_home = cfg.shootout_history_alltime[home_team].win_rate
    wr_away = cfg.shootout_history_alltime[away_team].win_rate
    p = cfg.pen_base + (wr_home - wr_away) / 2.0
    return min(max(p, cfg.pen_base - cfg.pen_tilt_cap), cfg.pen_base + cfg.pen_tilt_cap)


@dataclass(frozen=True, eq=False)
class FixtureOutcome:
    """Everything the formatter (and later the JSON dump) needs for one fixture."""

    home_team: str
    away_team: str
    lam_home: float
    lam_away: float
    rho: float
    grid: np.ndarray
    pre_mass: float
    p_home_win: float
    p_draw: float
    p_away_win: float
    top_scores: tuple[tuple[int, int, float], ...]
    p_pen_home: float
    et_lambda_factor: float
    p_home_advance: float
    p_away_advance: float

    def to_json_dict(self) -> dict:
        """Machine-readable form for the section-6 ``prediction_<FIXTURE>_<model>.json`` dumps."""
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "lambda_home": self.lam_home,
            "lambda_away": self.lam_away,
            "rho": self.rho,
            "pre_normalization_mass": self.pre_mass,
            "p_home_win": self.p_home_win,
            "p_draw": self.p_draw,
            "p_away_win": self.p_away_win,
            "top_scores": [[i, j, p] for i, j, p in self.top_scores],
            "grid": self.grid.tolist(),
            "p_pen_home": self.p_pen_home,
            "et_lambda_factor": self.et_lambda_factor,
            "p_home_advance": self.p_home_advance,
            "p_away_advance": self.p_away_advance,
        }


def evaluate_fixture(
    home_team: str,
    away_team: str,
    lam_home: float,
    lam_away: float,
    rho: float,
    cfg: OutputConfig,
) -> FixtureOutcome:
    """Run the full section-5 outcome layer for one fixture."""
    grid, pre_mass = score_grid(lam_home, lam_away, rho, cfg.max_goals_grid)
    p_home, p_draw, p_away = win_draw_win(grid)

    f = cfg.et_lambda_factor
    et_grid, _ = score_grid(lam_home * f, lam_away * f, rho, cfg.max_goals_grid)
    p_home_et, p_draw_et, p_away_et = win_draw_win(et_grid)

    p_pen_home = penalty_prob_home(home_team, away_team, cfg)
    p_home_adv = p_home + p_draw * (p_home_et + p_draw_et * p_pen_home)
    p_away_adv = p_away + p_draw * (p_away_et + p_draw_et * (1.0 - p_pen_home))

    return FixtureOutcome(
        home_team=home_team,
        away_team=away_team,
        lam_home=lam_home,
        lam_away=lam_away,
        rho=rho,
        grid=grid,
        pre_mass=pre_mass,
        p_home_win=p_home,
        p_draw=p_draw,
        p_away_win=p_away,
        top_scores=top_scorelines(grid, 8),
        p_pen_home=p_pen_home,
        et_lambda_factor=f,
        p_home_advance=p_home_adv,
        p_away_advance=p_away_adv,
    )
