"""Models B and C: pure-WC2026 Poisson rate models (DOCS.md section 4).

One shared fitting routine, two targets. Each of the 100 Played matches
contributes two observations (one per team). For observation m of team t
against opponent o, with exposure E_m = nominal_minutes / 90:

    r_m = E_m * exp(c + att_t - def_o)

No home-advantage term (hosts eliminated), no time decay (30-day window),
no Dixon-Coles tau (204 observations cannot support rho) -- documented
limitations, stated as such in the output assumptions line.

Objective, minimized over theta = (c, att_1..n, def_1..n):

    L(theta) = sum_m [ r_m - y_m * ln(r_m) ]
             + alpha * sum_t (att_t^2 + def_t^2)             # ridge
             + kappa * [ (sum att)^2 + (sum def)^2 ]         # identification

For Model C (target = goals, integer y) the data term is the Poisson NLL up
to the parameter-free constant ln(y!). For Model B (target = per-match xG,
continuous y) the spec's Poisson deviance  y*ln(y/r) - (y - r)  equals the
same data term up to parameter-free y-only terms (y*ln y - y), so both
targets genuinely share this one code path; y = 0 is handled since
y*ln(r) -> 0 and no ln(y) is ever evaluated.

Honest standard errors: the exact analytic Hessian of the penalized
objective at the optimum, H = X' diag(r) X + penalty curvature, inverted;
SE = sqrt(diag(H^-1)). This is exact where res.hess_inv would be an L-BFGS
approximation (see NOTES.md). With ridge alpha = 1.0 and ~2 observations per
parameter, the shrinkage IS the model -- the error bars are part of the
experiment's point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .dixon_coles import IDENTIFICATION_KAPPA

Target = Literal["goals", "xg"]

_TARGET_COLUMNS: dict[str, tuple[str, str]] = {
    "goals": ("home_score", "away_score"),
    "xg": ("home_xg", "away_xg"),
}


@dataclass(frozen=True)
class PureModelFit:
    """Fitted pure-WC2026 model: intercept, per-team strengths, and SEs."""

    target: str
    ridge_alpha: float
    teams: tuple[str, ...]
    c: float
    att: dict[str, float]
    deff: dict[str, float]
    se_att: dict[str, float]
    se_def: dict[str, float]
    n_matches: int
    converged: bool

    def lambdas(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Predicted 90-minute rates for a neutral fixture (exposure = 1)."""
        lam_home = math.exp(self.c + self.att[home_team] - self.deff[away_team])
        lam_away = math.exp(self.c + self.att[away_team] - self.deff[home_team])
        return lam_home, lam_away

    def to_json_dict(self) -> dict:
        """Full fit, for the section-6 machine-readable prediction dumps."""
        return {
            "target": self.target,
            "ridge_alpha": self.ridge_alpha,
            "teams": list(self.teams),
            "c": self.c,
            "att": self.att,
            "deff": self.deff,
            "se_att": self.se_att,
            "se_def": self.se_def,
            "n_matches": self.n_matches,
            "converged": self.converged,
        }


def fit_pure_model(
    matches: pd.DataFrame, target: Target, ridge_alpha: float
) -> PureModelFit:
    """Fit the shared pure-WC2026 model on the 100 Played rows of section 2.1."""
    if target not in _TARGET_COLUMNS:
        raise ValueError(f"unknown target {target!r}, expected 'goals' or 'xg'")
    home_col, away_col = _TARGET_COLUMNS[target]

    played = matches[matches["status"] == "Played"]
    teams = tuple(sorted(set(played["home_team"]) | set(played["away_team"])))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    p = 1 + 2 * n  # theta = [c, att (n), def (n)]

    # Two observations per match: (home vs away defense) and (away vs home defense).
    team_i = np.concatenate(
        [played["home_team"].map(idx).to_numpy(), played["away_team"].map(idx).to_numpy()]
    )
    opp_i = np.concatenate(
        [played["away_team"].map(idx).to_numpy(), played["home_team"].map(idx).to_numpy()]
    )
    y = np.concatenate(
        [played[home_col].to_numpy(float), played[away_col].to_numpy(float)]
    )
    exposure = np.concatenate([played["exposure"].to_numpy(float)] * 2)

    n_obs = len(y)
    X = np.zeros((n_obs, p))
    X[:, 0] = 1.0
    X[np.arange(n_obs), 1 + team_i] = 1.0
    X[np.arange(n_obs), 1 + n + opp_i] = -1.0

    ridge_mask = np.ones(p)
    ridge_mask[0] = 0.0  # the intercept c is not shrunk
    u_att = np.zeros(p)
    u_att[1 : 1 + n] = 1.0
    u_def = np.zeros(p)
    u_def[1 + n :] = 1.0
    kappa = IDENTIFICATION_KAPPA

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ theta
        r = exposure * np.exp(eta)
        data = float(np.sum(r - y * np.log(r)))
        sum_att = float(u_att @ theta)
        sum_def = float(u_def @ theta)
        value = (
            data
            + ridge_alpha * float(np.sum(ridge_mask * theta**2))
            + kappa * (sum_att**2 + sum_def**2)
        )
        grad = (
            X.T @ (r - y)
            + 2.0 * ridge_alpha * ridge_mask * theta
            + 2.0 * kappa * (sum_att * u_att + sum_def * u_def)
        )
        return value, grad

    res = minimize(
        objective,
        x0=np.zeros(p),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 10_000, "maxfun": 10_000},
    )
    theta = res.x

    # Exact Hessian of the penalized objective at the optimum.
    r_hat = exposure * np.exp(X @ theta)
    hessian = (
        X.T @ (r_hat[:, None] * X)
        + 2.0 * ridge_alpha * np.diag(ridge_mask)
        + 2.0 * kappa * (np.outer(u_att, u_att) + np.outer(u_def, u_def))
    )
    se = np.sqrt(np.diag(np.linalg.inv(hessian)))

    return PureModelFit(
        target=target,
        ridge_alpha=ridge_alpha,
        teams=teams,
        c=float(theta[0]),
        att={t: float(theta[1 + idx[t]]) for t in teams},
        deff={t: float(theta[1 + n + idx[t]]) for t in teams},
        se_att={t: float(se[1 + idx[t]]) for t in teams},
        se_def={t: float(se[1 + n + idx[t]]) for t in teams},
        n_matches=len(played),
        converged=bool(res.success),
    )
