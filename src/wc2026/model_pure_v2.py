"""Model C2/B2: the shared "pure-WC2026-v2" estimator (DOCS_C2.md section 2,
generalized over target by DOCS_B2.md section 1). One routine serves both
``target="goals"`` (C2) and ``target="xg"`` (B2) -- Models B and C themselves
(``model_pure.py``) are untouched and stay frozen.

Team strengths are pooled by confederation. For team t in confederation c(t):

    att_t = m_att[c(t)] + delta_att[t]        (same shape for def)

Free parameters theta = (a, m_att[6], m_def[6], delta_att[48], delta_def[48]).
Rates, as in Model C (no home term, no tau):

    r_m(team) = E_m * exp(a + att_team - def_opp)

Two upgrades feed the fit-only data term (never applied at prediction):

    y_fit = min(y, margin_cap_goals)                      # margin cap
    w_m   = 0.5 ** (delta_days / recency_half_life_days)   # recency weight
    delta_days = fit_date - match_date (days, >= 0)

Objective, minimized over theta:

    NLL = sum_m w_m * [ (r_home - y_home*ln r_home) + (r_away - y_away*ln r_away) ]
          + alpha_delta * sum_t (delta_att[t]^2 + delta_def[t]^2)
          + alpha_conf  * sum_c (m_att[c]^2 + m_def[c]^2)
          + kappa * [ (sum_t att_t)^2 + (sum_t def_t)^2 ]   # identification,
                                                             # on the COMPOSED att/def

Optimizer, analytic gradient, and exact Hessian of the penalized objective at
the optimum follow Model C's conventions (dixon_coles.py / model_pure.py).
The Hessian is computed and stored now (needed by the Gauss-Hermite
uncertainty propagation of DOCS_C2.md section 4 -- not yet wired in Phase 1)
but not exposed in ``to_json_dict`` until that phase lands.
"""

from __future__ import annotations

import math
import sys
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

#: Canonical confederation column order -- matches confederations.json's
#: ``_meta.confederations`` list.
CONFEDERATION_ORDER: tuple[str, ...] = (
    "UEFA", "CONMEBOL", "CONCACAF", "CAF", "AFC", "OFC",
)


def cv_fold(match_id: int, folds: int) -> int:
    """DOCS_C2.md section 3: fold(match) = match_id % folds -- deterministic,
    no RNG. Used by the (Phase 2) ``wc2026 cv`` grid search; the assignment
    function itself is exercised standalone by test 3 (fold determinism and
    completeness) ahead of that command landing."""
    return int(match_id) % folds


def recency_weight(
    match_date: pd.Timestamp, fit_date: pd.Timestamp, half_life_days: float
) -> float:
    """w_m = 0.5 ** (delta_days / half_life_days), DOCS_C2.md section 2 upgrade 4."""
    delta_days = (fit_date - match_date).days
    return 0.5 ** (delta_days / half_life_days)


@dataclass(frozen=True)
class PureModelFitV2:
    """Fitted C2/B2 model: intercept, confederation means, team offsets."""

    target: str
    alpha_delta: float
    alpha_conf: float
    margin_cap_goals: float
    recency_half_life_days: float
    fit_date: str
    teams: tuple[str, ...]
    confederations: dict[str, str]
    a: float
    m_att: dict[str, float]
    m_def: dict[str, float]
    delta_att: dict[str, float]
    delta_def: dict[str, float]
    att: dict[str, float]  # composed: m_att[conf(t)] + delta_att[t]
    deff: dict[str, float]  # composed: m_def[conf(t)] + delta_def[t]
    n_matches: int
    converged: bool
    cap_bound_count: int
    hessian: np.ndarray  # exact penalized Hessian at theta_hat -- for GH (DOCS_C2.md section 4)
    dispersion_phi: float  # Pearson dispersion phi_hat, DOCS_B2.md section 3
    p_eff: float  # effective dof under shrinkage, DOCS_B2.md section 3

    def lambdas(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Predicted 90-minute rates for a neutral fixture (exposure = 1)."""
        lam_home = math.exp(self.a + self.att[home_team] - self.deff[away_team])
        lam_away = math.exp(self.a + self.att[away_team] - self.deff[home_team])
        return lam_home, lam_away

    def mean_log_lambda(self, home_team: str, away_team: str) -> np.ndarray:
        """``(ln lam_home, ln lam_away)`` -- the GH quadrature's expansion point
        (DOCS_C2.md section 4: ``mean = G theta_hat``, equivalently the log of
        :meth:`lambdas` since exposure is 1 at prediction time)."""
        lam_home, lam_away = self.lambdas(home_team, away_team)
        return np.array([math.log(lam_home), math.log(lam_away)])

    def g_matrix(self, home_team: str, away_team: str) -> np.ndarray:
        """The 2xp matrix G with ``(ln lam_home, ln lam_away) = G @ theta``
        (DOCS_C2.md section 4) -- entries select ``a``, the two teams'
        confederation means, and their own offsets (att adds, def subtracts),
        in the same parameter order :func:`_prepare_observations` builds."""
        n_conf = len(CONFEDERATION_ORDER)
        n = len(self.teams)
        idx = {t: k for k, t in enumerate(self.teams)}
        conf_idx = {c: k for k, c in enumerate(CONFEDERATION_ORDER)}
        p = 1 + 2 * n_conf + 2 * n

        def row(team: str, opponent: str) -> np.ndarray:
            g = np.zeros(p)
            g[0] = 1.0
            g[1 + conf_idx[self.confederations[team]]] = 1.0
            g[1 + n_conf + conf_idx[self.confederations[opponent]]] = -1.0
            g[1 + 2 * n_conf + idx[team]] = 1.0
            g[1 + 2 * n_conf + n + idx[opponent]] = -1.0
            return g

        return np.vstack([row(home_team, away_team), row(away_team, home_team)])

    def sigma_u(self, home_team: str, away_team: str) -> np.ndarray:
        """Dispersion-scaled 2x2 covariance of ``(ln lam_home, ln lam_away)``
        (DOCS_C2.md section 4, amended by DOCS_B2.md section 3):
        ``Sigma_u = phi_hat * G @ H^-1 @ G.T``, using ``np.linalg.solve``
        rather than an explicit inverse for stability."""
        g = self.g_matrix(home_team, away_team)
        h_inv_gt = np.linalg.solve(self.hessian, g.T)
        return self.dispersion_phi * (g @ h_inv_gt)

    def to_json_dict(self) -> dict:
        """Prediction-dump form (DOCS.md section 6 convention). The Hessian
        is deliberately omitted -- large, and consumed only via
        :meth:`sigma_u` at predict time, not needed verbatim in the dump."""
        return {
            "target": self.target,
            "alpha_delta": self.alpha_delta,
            "alpha_conf": self.alpha_conf,
            "margin_cap_goals": self.margin_cap_goals,
            "recency_half_life_days": self.recency_half_life_days,
            "fit_date": self.fit_date,
            "teams": list(self.teams),
            "confederations": self.confederations,
            "a": self.a,
            "m_att": self.m_att,
            "m_def": self.m_def,
            "delta_att": self.delta_att,
            "delta_def": self.delta_def,
            "att": self.att,
            "deff": self.deff,
            "n_matches": self.n_matches,
            "converged": self.converged,
            "cap_bound_count": self.cap_bound_count,
            "dispersion_phi": self.dispersion_phi,
            "p_eff": self.p_eff,
        }


def _prepare_observations(
    matches: pd.DataFrame,
    confederations: dict[str, str],
    target: Target,
    margin_cap_goals: float,
    recency_half_life_days: float,
    fit_date: pd.Timestamp,
):
    """Shared setup: teams/confederation indices, design matrix, y/weights."""
    home_col, away_col = _TARGET_COLUMNS[target]
    played = matches[matches["status"] == "Played"]

    teams = tuple(sorted(set(played["home_team"]) | set(played["away_team"])))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    conf_idx = {c: k for k, c in enumerate(CONFEDERATION_ORDER)}
    n_conf = len(CONFEDERATION_ORDER)
    team_conf = {t: conf_idx[confederations[t]] for t in teams}
    p = 1 + 2 * n_conf + 2 * n

    team_i = np.concatenate(
        [played["home_team"].map(idx).to_numpy(), played["away_team"].map(idx).to_numpy()]
    )
    opp_i = np.concatenate(
        [played["away_team"].map(idx).to_numpy(), played["home_team"].map(idx).to_numpy()]
    )
    team_conf_i = np.array([team_conf[teams[k]] for k in team_i])
    opp_conf_i = np.array([team_conf[teams[k]] for k in opp_i])

    y_raw = np.concatenate(
        [played[home_col].to_numpy(float), played[away_col].to_numpy(float)]
    )
    y_fit = np.minimum(y_raw, margin_cap_goals)
    cap_bound_count = int(np.sum(y_raw > margin_cap_goals))

    exposure = np.concatenate([played["exposure"].to_numpy(float)] * 2)

    per_match_weight = np.array(
        [recency_weight(d, fit_date, recency_half_life_days) for d in played["date"]]
    )
    w = np.concatenate([per_match_weight, per_match_weight])

    n_obs = len(y_raw)
    X = np.zeros((n_obs, p))
    X[:, 0] = 1.0
    rows = np.arange(n_obs)
    X[rows, 1 + team_conf_i] = 1.0
    X[rows, 1 + n_conf + opp_conf_i] = -1.0
    X[rows, 1 + 2 * n_conf + team_i] = 1.0
    X[rows, 1 + 2 * n_conf + n + opp_i] = -1.0

    conf_mask = np.zeros(p)
    conf_mask[1 : 1 + 2 * n_conf] = 1.0
    delta_mask = np.zeros(p)
    delta_mask[1 + 2 * n_conf :] = 1.0

    conf_counts = np.zeros(n_conf)
    for t in teams:
        conf_counts[team_conf[t]] += 1.0

    u_att = np.zeros(p)
    u_att[1 : 1 + n_conf] = conf_counts
    u_att[1 + 2 * n_conf : 1 + 2 * n_conf + n] = 1.0
    u_def = np.zeros(p)
    u_def[1 + n_conf : 1 + 2 * n_conf] = conf_counts
    u_def[1 + 2 * n_conf + n :] = 1.0

    return {
        "teams": teams, "idx": idx, "n": n, "n_conf": n_conf, "p": p,
        "team_conf": team_conf, "X": X, "y_raw": y_raw, "y_fit": y_fit,
        "exposure": exposure, "w": w, "conf_mask": conf_mask,
        "delta_mask": delta_mask, "u_att": u_att, "u_def": u_def,
        "cap_bound_count": cap_bound_count, "n_matches": len(played),
    }


def _fit_penalized_poisson(
    prep: dict, alpha_a: float, alpha_b: float, mask_a: np.ndarray, mask_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Shared L-BFGS-B fit of ``sum w*(r - y*ln r) + alpha_a*mask_a.theta^2 +
    alpha_b*mask_b.theta^2 + kappa*[(u_att.theta)^2 + (u_def.theta)^2]``.

    ``mask_a``/``alpha_a`` and ``mask_b``/``alpha_b`` are two independent
    ridge groups (confederation means vs. team offsets); pass the same mask
    twice with alpha_b=0 for a single-group (flat) fit.
    """
    X, y, w, exposure = prep["X"], prep["y_fit"], prep["w"], prep["exposure"]
    u_att, u_def = prep["u_att"], prep["u_def"]
    p = prep["p"]
    kappa = IDENTIFICATION_KAPPA

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ theta
        r = exposure * np.exp(eta)
        data = float(np.sum(w * (r - y * np.log(r))))
        sum_att = float(u_att @ theta)
        sum_def = float(u_def @ theta)
        value = (
            data
            + alpha_a * float(np.sum(mask_a * theta**2))
            + alpha_b * float(np.sum(mask_b * theta**2))
            + kappa * (sum_att**2 + sum_def**2)
        )
        grad = (
            X.T @ (w * (r - y))
            + 2.0 * alpha_a * mask_a * theta
            + 2.0 * alpha_b * mask_b * theta
            + 2.0 * kappa * (sum_att * u_att + sum_def * u_def)
        )
        return value, grad

    # Tighter than scipy's L-BFGS-B defaults: the hierarchy-reduction limit
    # (alpha_conf up to 1e6, DOCS_C2.md section 2 test 4) is ill-conditioned
    # -- the confederation-mean directions carry ~1e6x the curvature of the
    # team-offset directions, and the default ftol/gtol stop the optimizer
    # while the offsets are still ~1e-3 off, well before the confederation
    # means (which converge fast regardless) would suggest.
    res = minimize(
        objective,
        x0=np.zeros(p),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 50_000, "maxfun": 50_000, "ftol": 1e-14, "gtol": 1e-12},
    )
    theta = res.x

    r_hat = exposure * np.exp(X @ theta)
    hessian = (
        X.T @ (r_hat[:, None] * X)
        + 2.0 * alpha_a * np.diag(mask_a)
        + 2.0 * alpha_b * np.diag(mask_b)
        + 2.0 * kappa * (np.outer(u_att, u_att) + np.outer(u_def, u_def))
    )
    return theta, hessian, r_hat, bool(res.success)


def _dispersion(
    prep: dict, hessian: np.ndarray, r_hat: np.ndarray
) -> tuple[float, float]:
    """Pearson dispersion phi_hat and effective dof p_eff (DOCS_B2.md section
    3), on the RAW (uncapped) targets and their fitted rates -- unweighted,
    over all N team-match observations (N=200 on the real data):

        H0    = X.T @ diag(r_hat) @ X          # data-only Hessian (no penalty)
        p_eff = trace(H0 @ H^-1)               # effective dof under shrinkage
        phi   = sum((y - r_hat)^2 / r_hat) / (N - p_eff)

    ``trace(H0 @ H^-1) == trace(H^-1 @ H0)`` (cyclic property of trace), so
    this is computed via ``np.linalg.solve`` rather than an explicit inverse.
    """
    X, y_raw = prep["X"], prep["y_raw"]
    h0 = X.T @ (r_hat[:, None] * X)
    p_eff = float(np.trace(np.linalg.solve(hessian, h0)))
    n_obs = len(y_raw)
    phi_hat = float(np.sum((y_raw - r_hat) ** 2 / r_hat) / (n_obs - p_eff))
    return phi_hat, p_eff


def fit_pure_model_v2(
    matches: pd.DataFrame,
    confederations: dict[str, str],
    target: Target,
    alpha_delta: float,
    alpha_conf: float,
    margin_cap_goals: float,
    recency_half_life_days: float,
    fit_date: pd.Timestamp,
) -> PureModelFitV2:
    """Fit the shared C2/B2 hierarchical model (DOCS_C2.md section 2).

    ``confederations`` maps every team appearing in ``matches``' Played rows
    to one of :data:`data.ALLOWED_CONFEDERATIONS` -- validate with
    :func:`data.validate_confederation_coverage` before calling.
    """
    if target not in _TARGET_COLUMNS:
        raise ValueError(f"unknown target {target!r}, expected 'goals' or 'xg'")

    prep = _prepare_observations(
        matches, confederations, target, margin_cap_goals, recency_half_life_days, fit_date
    )
    if target == "xg" and prep["cap_bound_count"] > 0:
        print(
            f"WARNING: margin_cap_goals={margin_cap_goals} bound on "
            f"{prep['cap_bound_count']} xG observation(s) -- expected to be "
            f"inert for xG (DOCS_B2.md section 1); see NOTES.md",
            file=sys.stderr,
        )

    theta, hessian, r_hat, converged = _fit_penalized_poisson(
        prep, alpha_conf, alpha_delta, prep["conf_mask"], prep["delta_mask"]
    )
    dispersion_phi, p_eff = _dispersion(prep, hessian, r_hat)

    n, n_conf = prep["n"], prep["n_conf"]
    teams = prep["teams"]
    idx = prep["idx"]
    team_conf = prep["team_conf"]

    a = float(theta[0])
    m_att = {c: float(theta[1 + k]) for k, c in enumerate(CONFEDERATION_ORDER)}
    m_def = {c: float(theta[1 + n_conf + k]) for k, c in enumerate(CONFEDERATION_ORDER)}
    delta_att = {t: float(theta[1 + 2 * n_conf + idx[t]]) for t in teams}
    delta_def = {t: float(theta[1 + 2 * n_conf + n + idx[t]]) for t in teams}
    att = {t: m_att[CONFEDERATION_ORDER[team_conf[t]]] + delta_att[t] for t in teams}
    deff = {t: m_def[CONFEDERATION_ORDER[team_conf[t]]] + delta_def[t] for t in teams}

    return PureModelFitV2(
        target=target,
        alpha_delta=alpha_delta,
        alpha_conf=alpha_conf,
        margin_cap_goals=margin_cap_goals,
        recency_half_life_days=recency_half_life_days,
        fit_date=fit_date.date().isoformat(),
        teams=teams,
        confederations={t: confederations[t] for t in teams},
        a=a,
        m_att=m_att,
        m_def=m_def,
        delta_att=delta_att,
        delta_def=delta_def,
        att=att,
        deff=deff,
        n_matches=prep["n_matches"],
        converged=converged,
        cap_bound_count=prep["cap_bound_count"],
        hessian=hessian,
        dispersion_phi=dispersion_phi,
        p_eff=p_eff,
    )


def fit_plain_ridge_reference(
    matches: pd.DataFrame,
    confederations: dict[str, str],
    target: Target,
    alpha_delta: float,
    margin_cap_goals: float,
    recency_half_life_days: float,
    fit_date: pd.Timestamp,
) -> dict[str, dict[str, float]]:
    """Flat (non-hierarchical) per-team ridge fit with the same weights/cap
    as :func:`fit_pure_model_v2` -- i.e. Model C's ridge-to-zero objective
    (model_pure.py) plus recency weighting and margin capping.

    Exists solely for DOCS_C2.md section 2's reduction sanity test: with
    ``alpha_conf`` -> large, ``fit_pure_model_v2``'s composed att/def must
    converge to this within tolerance (confederation means driven to ~0
    routes every team's signal through its own ridge-penalized offset,
    which is exactly this flat fit). Builds its own two-column-group-free
    design matrix -- deliberately NOT the confederation-augmented one from
    :func:`_prepare_observations`, since reusing it would let the optimizer
    cheaply route shared signal through the (still-present) ``m`` columns
    instead of paying the per-team ridge, which is exactly the structural
    difference this test needs to rule out. Returns
    ``{"att": {...}, "def": {...}}``.
    """
    home_col, away_col = _TARGET_COLUMNS[target]
    played = matches[matches["status"] == "Played"]
    teams = tuple(sorted(set(played["home_team"]) | set(played["away_team"])))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    p = 1 + 2 * n

    team_i = np.concatenate(
        [played["home_team"].map(idx).to_numpy(), played["away_team"].map(idx).to_numpy()]
    )
    opp_i = np.concatenate(
        [played["away_team"].map(idx).to_numpy(), played["home_team"].map(idx).to_numpy()]
    )
    y_raw = np.concatenate(
        [played[home_col].to_numpy(float), played[away_col].to_numpy(float)]
    )
    y_fit = np.minimum(y_raw, margin_cap_goals)
    exposure = np.concatenate([played["exposure"].to_numpy(float)] * 2)
    per_match_weight = np.array(
        [recency_weight(d, fit_date, recency_half_life_days) for d in played["date"]]
    )
    w = np.concatenate([per_match_weight, per_match_weight])

    n_obs = len(y_raw)
    X = np.zeros((n_obs, p))
    X[:, 0] = 1.0
    rows = np.arange(n_obs)
    X[rows, 1 + team_i] = 1.0
    X[rows, 1 + n + opp_i] = -1.0

    ridge_mask = np.zeros(p)
    ridge_mask[1:] = 1.0
    u_att = np.zeros(p)
    u_att[1 : 1 + n] = 1.0
    u_def = np.zeros(p)
    u_def[1 + n :] = 1.0

    prep = {
        "X": X, "y_fit": y_fit, "w": w, "exposure": exposure, "p": p,
        "u_att": u_att, "u_def": u_def,
    }
    theta, _hessian, _r_hat, _converged = _fit_penalized_poisson(
        prep, alpha_delta, 0.0, ridge_mask, np.zeros(p)
    )
    att = {t: float(theta[1 + idx[t]]) for t in teams}
    deff = {t: float(theta[1 + n + idx[t]]) for t in teams}
    return {"att": att, "def": deff}
