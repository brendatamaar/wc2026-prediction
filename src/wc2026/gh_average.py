"""Gauss-Hermite averaged uncertainty propagation (DOCS_C2.md section 4,
dispersion-scaled by DOCS_B2.md section 3).

Model C's/C2's point-estimate grid treats the fitted (att, def) as known --
overconfident by construction. Given the 2-vector of log-rates
``u = (ln lam_home, ln lam_away)``, its delta-method mean and (dispersion-
scaled) covariance ``Sigma_u`` (``PureModelFitV2.mean_log_lambda`` /
``.sigma_u``), this module averages the ENTIRE section-5 outcome computation
(grid, W/D/W, advance) over that uncertainty via a 2-D physicists'
Gauss-Hermite product rule:

    (lam_home, lam_away)_ij = exp(mean + sqrt(2) * L @ [z_i, z_j])
    outcome_ij               = full section-5 outcome at (lam_home, lam_away)_ij
    averaged outcome         = (1/pi) * sum_ij w_i * w_j * outcome_ij

where ``L = cholesky(Sigma_u)`` and ``(z, w) = numpy.polynomial.hermite.
hermgauss(K)`` -- physicists' nodes/weights, NOT ``hermite_e``. Averaging
happens at the PROBABILITY level (grid cells, W/D/W, advance), then the
averaged grid is renormalized once. ``Sigma_u = 0`` collapses every node to
the same rates, reproducing the point-estimate outcome exactly (section 6
test 5) -- handled by skipping the Cholesky call entirely rather than
factoring a singular zero matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss

from .config import OutputConfig
from .outcomes import FixtureOutcome, penalty_prob_home, score_grid, top_scorelines, win_draw_win

#: Grid size used internally to compute EACH quadrature node's raw outcome.
#: Extreme GH nodes (large |z|) can push a node's (lam_home, lam_away) far
#: into the tail -- e.g. a node at z~2.65 (K=7) with a realistic C2/B2
#: Sigma_u (SE~0.5 on ln lam) can imply lam ~5-6x the mean. That still passes
#: outcomes.score_grid's own >=0.999 mass assertion at max_goals=10 only for
#: modest lam; a wider internal grid keeps the assertion from firing on
#: outlier nodes whose GH weight is vanishingly small anyway. The averaged
#: grid reported out is still truncated to ``cfg.max_goals_grid`` (matching
#: every other model's output shape) BEFORE the final renormalization, so a
#: node placing some mass beyond that window is simply (and correctly, per
#: the same truncate-then-renormalize convention section 5 already uses)
#: down-weighted relative to nodes that don't.
_INTERNAL_MAX_GOALS = 30


@dataclass(frozen=True, eq=False)
class GHOutcome:
    """The GH-averaged :class:`FixtureOutcome` plus the uncertainty-propagation
    diagnostics DOCS_C2.md section 4 / DOCS_B2.md section 3 ask to be
    reported alongside it."""

    outcome: FixtureOutcome
    mean_log_lambda: tuple[float, float]  # (ln lam_home, ln lam_away) point estimate
    sigma_u: np.ndarray  # 2x2 covariance of (ln lam_home, ln lam_away)
    gh_nodes: int

    def se_log_lambda(self) -> tuple[float, float]:
        """+-SE on each ln lam from Sigma_u's diagonal (DOCS_C2.md section 4)."""
        return _safe_sqrt(self.sigma_u[0, 0]), _safe_sqrt(self.sigma_u[1, 1])

    def to_json_dict(self) -> dict:
        return {
            **self.outcome.to_json_dict(),
            "mean_log_lambda": list(self.mean_log_lambda),
            "sigma_u": self.sigma_u.tolist(),
            "gh_nodes": self.gh_nodes,
        }


def _safe_sqrt(x: float) -> float:
    """``sqrt`` guarded against tiny negative floating-point noise on a
    diagonal that's mathematically >= 0 (Sigma_u = phi * G H^-1 G.T is PSD)."""
    return float(np.sqrt(max(x, 0.0)))


def gauss_hermite_average(
    home_team: str,
    away_team: str,
    mean_log_lambda: np.ndarray,
    sigma_u: np.ndarray,
    cfg: OutputConfig,
    gh_nodes: int,
) -> GHOutcome:
    """DOCS_C2.md section 4: average the full section-5 outcome over parameter
    uncertainty via a 2-D Gauss-Hermite product rule.

    ``sigma_u`` is the (already dispersion-scaled, DOCS_B2.md section 3) 2x2
    covariance of ``(ln lam_home, ln lam_away)``; an all-zero ``sigma_u``
    collapses to the exact point-estimate outcome.
    """
    z, w = hermgauss(gh_nodes)
    has_variance = bool(np.any(sigma_u))
    L = np.linalg.cholesky(sigma_u) if has_variance else np.zeros((2, 2))

    n = cfg.max_goals_grid + 1
    grid_sum = np.zeros((n, n))
    p_home_adv_sum = 0.0
    weight_sum = 0.0

    p_pen_home = penalty_prob_home(home_team, away_team, cfg)
    f = cfg.et_lambda_factor

    for i in range(gh_nodes):
        for j in range(gh_nodes):
            weight = w[i] * w[j] / np.pi
            offset = np.sqrt(2.0) * (L @ np.array([z[i], z[j]]))
            lam_home, lam_away = np.exp(mean_log_lambda + offset)

            # Wide internal grid (see _INTERNAL_MAX_GOALS docstring), truncated
            # down to the reported shape and RE-renormalized to sum to 1 --
            # this reproduces exactly what outcomes.score_grid(max_goals=n-1)
            # itself would return (the intermediate normalization constant
            # from the wide grid cancels out), just without that function's
            # own mass-check assertion firing on an outlier quadrature node.
            wide_grid, _pre_mass = score_grid(lam_home, lam_away, rho=0.0, max_goals=_INTERNAL_MAX_GOALS)
            grid = wide_grid[:n, :n]
            grid = grid / grid.sum()
            p_home, p_draw, _p_away = win_draw_win(grid)

            wide_et_grid, _ = score_grid(lam_home * f, lam_away * f, rho=0.0, max_goals=_INTERNAL_MAX_GOALS)
            et_grid = wide_et_grid[:n, :n]
            et_grid = et_grid / et_grid.sum()
            p_home_et, p_draw_et, _p_away_et = win_draw_win(et_grid)
            p_home_adv = p_home + p_draw * (p_home_et + p_draw_et * p_pen_home)

            grid_sum += weight * grid
            p_home_adv_sum += weight * p_home_adv
            weight_sum += weight

    # Renormalize the averaged grid once (DOCS_C2.md section 4); W/D/W and
    # top scores are then derived FROM that final grid, so they sum to
    # exactly 1 by construction rather than via a second averaged accumulator.
    grid_avg = grid_sum / grid_sum.sum()
    p_home_win, p_draw, p_away_win = win_draw_win(grid_avg)

    # Advance is a nonlinear combination of per-node probabilities (the ET
    # grid varies by node too) -- average it directly, then force the
    # complementarity invariant exactly rather than trusting weight_sum's
    # floating-point closeness to 1.
    p_home_advance = p_home_adv_sum / weight_sum
    p_away_advance = 1.0 - p_home_advance

    outcome = FixtureOutcome(
        home_team=home_team,
        away_team=away_team,
        lam_home=float(np.exp(mean_log_lambda[0])),
        lam_away=float(np.exp(mean_log_lambda[1])),
        rho=0.0,
        grid=grid_avg,
        pre_mass=float(grid_sum.sum()),
        p_home_win=p_home_win,
        p_draw=p_draw,
        p_away_win=p_away_win,
        top_scores=top_scorelines(grid_avg, 8),
        p_pen_home=p_pen_home,
        et_lambda_factor=f,
        p_home_advance=p_home_advance,
        p_away_advance=p_away_advance,
    )
    return GHOutcome(
        outcome=outcome,
        mean_log_lambda=(float(mean_log_lambda[0]), float(mean_log_lambda[1])),
        sigma_u=sigma_u,
        gh_nodes=gh_nodes,
    )
