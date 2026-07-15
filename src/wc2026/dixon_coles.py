"""Dixon-Coles machinery: tau, weighted NLL, fitting (DOCS.md section 3.1).

The Dixon-Coles correction perturbs the independent-Poisson score grid on the
four low-score cells (all other cells keep factor 1):

    tau(0,0) = 1 - lam*mu*rho      tau(1,0) = 1 + mu*rho
    tau(0,1) = 1 + lam*rho         tau(1,1) = 1 - rho

rho < 0 shifts mass from 0-0/1-1 toward 1-0/0-1, matching the empirical
excess of low draws in football scores.

Rate structure for match m (home h, away a), exposure E_m:

    lam_m = E_m * exp(c + att[h] - def[a] + gamma * home_adv_m)
    mu_m  = E_m * exp(c + att[a] - def[h])

fit_dixon_coles_core minimizes the weighted, ridge- and identification-
penalized negative log-likelihood over theta = (c, gamma, [rho], att, def)
with an analytic gradient -- required for tractability at ~600+ parameters.
fit_baseline is the DOCS.md-section-3.1 entry point: it resolves the section
2.5 competition-weight mini-DSL, the half-life decay, and the England-regime
downweight into per-match weights, then calls the core routine.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import LayeredConfig

#: Identification penalty weight kappa from section 3.1:
#: kappa * [ (sum att)^2 + (sum def)^2 ] pins the sum-to-zero gauge freedom.
#: Shared by the pure models (section 4: "Identification penalty as in 3.1").
IDENTIFICATION_KAPPA = 10.0

#: rho is bounded to this range during optimization (section 3.1).
RHO_BOUNDS: tuple[float, float] = (-0.2, 0.2)

#: Fixed "as of" date for the exponential time-decay weight (section 3.1) --
#: not "today": pinned so `predict` stays deterministic across calendar days.
FIT_DATE = pd.Timestamp("2026-07-13")

#: tau(x, y) can, at an infeasible trial theta during optimization (rho > 0
#: with a large lam*mu product), evaluate to <= 0 before the optimizer has
#: found its way back to the well-behaved region. Clipping to this epsilon
#: keeps log() finite everywhere with a well-defined (if saturated) gradient,
#: without affecting the converged answer for real football-sized rates.
_TAU_EPS = 1e-8


def tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles correction factor for the score (x, y) at rates (lam, mu)."""
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def match_rates(
    c: float,
    gamma: float,
    att_home: float,
    def_away: float,
    att_away: float,
    def_home: float,
    exposure: float,
    neutral: bool,
) -> tuple[float, float]:
    """(lam_home, lam_away) for one fixture; home_adv applies only to lam_home."""
    home_adv = 0.0 if neutral else 1.0
    lam = exposure * math.exp(c + att_home - def_away + gamma * home_adv)
    mu = exposure * math.exp(c + att_away - def_home)
    return lam, mu


def comp_weight(tournament: str, weights_config: dict[str, float]) -> float:
    """Resolve one tournament name through the section-2.5 mini-DSL.

    Keys are tried in config order (first match wins): ``exact:X`` requires
    literal equality; ``contains:A|B|C`` requires any ``|``-separated
    alternative to appear as a literal (case-sensitive) substring;
    ``default`` is skipped during the scan and used only as the fallback.
    """
    for key, weight in weights_config.items():
        if key == "default":
            continue
        kind, _, pattern = key.partition(":")
        if kind == "exact":
            if tournament == pattern:
                return weight
        elif kind == "contains":
            if any(alt in tournament for alt in pattern.split("|")):
                return weight
        else:
            raise ValueError(f"unrecognized competition_weights key {key!r}")
    return weights_config["default"]


def match_weight(
    date: pd.Timestamp,
    tournament: str,
    home_team: str,
    away_team: str,
    cfg: LayeredConfig,
    fit_date: pd.Timestamp = FIT_DATE,
) -> float:
    """w_m = decay * comp_weight * regime, section 3.1."""
    delta_years = (fit_date - date).days / 365.25
    decay = 0.5 ** (delta_years / cfg.half_life_years)
    weight = comp_weight(tournament, cfg.competition_weights)
    regime = 1.0
    is_pre_regime = date < pd.Timestamp(cfg.england_regime.start)
    if (home_team == "England" or away_team == "England") and is_pre_regime:
        regime = cfg.england_regime.pre_regime_weight_multiplier
    return decay * weight * regime


def compute_weights(historical: pd.DataFrame, cfg: LayeredConfig) -> np.ndarray:
    """Vector of w_m, one per row of ``historical``, in row order."""
    return historical.apply(
        lambda row: match_weight(
            row["date"], row["tournament"], row["home_team"], row["away_team"], cfg
        ),
        axis=1,
    ).to_numpy(dtype=float)


@dataclass(frozen=True)
class DixonColesFit:
    """A fitted Model A baseline: intercept, home advantage, rho, per-team strengths."""

    teams: tuple[str, ...]
    c: float
    gamma: float
    rho: float
    att: dict[str, float]
    deff: dict[str, float]
    n_matches: int
    ridge_alpha: float
    fit_rho: bool
    converged: bool

    def lambdas(self, home_team: str, away_team: str, exposure: float = 1.0, neutral: bool = True) -> tuple[float, float]:
        """Predicted rates for a fixture at the given exposure/neutrality."""
        return match_rates(
            self.c,
            self.gamma,
            self.att[home_team],
            self.deff[away_team],
            self.att[away_team],
            self.deff[home_team],
            exposure,
            neutral,
        )

    def top_attack(self, n: int = 10) -> list[tuple[str, float]]:
        """Top-n teams by fitted attack rating, descending."""
        return sorted(self.att.items(), key=lambda kv: -kv[1])[:n]

    def to_json_dict(self) -> dict:
        return {
            "teams": list(self.teams),
            "c": self.c,
            "gamma": self.gamma,
            "rho": self.rho,
            "att": self.att,
            "deff": self.deff,
            "n_matches": self.n_matches,
            "ridge_alpha": self.ridge_alpha,
            "fit_rho": self.fit_rho,
            "converged": self.converged,
        }

    @staticmethod
    def from_json_dict(raw: dict) -> "DixonColesFit":
        return DixonColesFit(
            teams=tuple(raw["teams"]),
            c=raw["c"],
            gamma=raw["gamma"],
            rho=raw["rho"],
            att=dict(raw["att"]),
            deff=dict(raw["deff"]),
            n_matches=raw["n_matches"],
            ridge_alpha=raw["ridge_alpha"],
            fit_rho=raw["fit_rho"],
            converged=raw["converged"],
        )


def fit_dixon_coles_core(
    matches: pd.DataFrame,
    weights: np.ndarray,
    ridge_alpha: float,
    fit_rho: bool = True,
    rho_fixed: float = 0.0,
) -> DixonColesFit:
    """Low-level weighted Dixon-Coles fit (section 3.1 machinery only).

    ``matches`` needs columns home_team, away_team, home_score, away_score,
    exposure, neutral (bool); ``weights`` is w_m in the same row order (pass
    all-ones for an unweighted fit, e.g. the synthetic-recovery test).
    Optimized with L-BFGS-B from a zeros init using an analytic gradient --
    required for tractability at the real fit's ~600+ parameters.
    """
    teams = tuple(sorted(set(matches["home_team"]) | set(matches["away_team"])))
    idx = {t: k for k, t in enumerate(teams)}
    n_teams = len(teams)

    home_i = matches["home_team"].map(idx).to_numpy()
    away_i = matches["away_team"].map(idx).to_numpy()
    x = matches["home_score"].to_numpy(dtype=float)
    y = matches["away_score"].to_numpy(dtype=float)
    exposure = matches["exposure"].to_numpy(dtype=float)
    home_adv = (~matches["neutral"].to_numpy(dtype=bool)).astype(float)
    w = np.asarray(weights, dtype=float)

    n_scalar = 3 if fit_rho else 2  # c, gamma, [rho]
    n_params = n_scalar + 2 * n_teams

    m00 = (x == 0) & (y == 0)
    m10 = (x == 1) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m11 = (x == 1) & (y == 1)

    def unpack(theta: np.ndarray):
        c = theta[0]
        gamma = theta[1]
        rho = theta[2] if fit_rho else rho_fixed
        att = theta[n_scalar : n_scalar + n_teams]
        deff = theta[n_scalar + n_teams :]
        return c, gamma, rho, att, deff

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        c, gamma, rho, att, deff = unpack(theta)
        lam = exposure * np.exp(c + att[home_i] - deff[away_i] + gamma * home_adv)
        mu = exposure * np.exp(c + att[away_i] - deff[home_i])

        ln_tau = np.zeros_like(lam)
        d_ln_tau_dlam = np.zeros_like(lam)
        d_ln_tau_dmu = np.zeros_like(lam)
        d_ln_tau_drho = np.zeros_like(lam)

        f00 = np.maximum(1.0 - lam[m00] * mu[m00] * rho, _TAU_EPS)
        ln_tau[m00] = np.log(f00)
        d_ln_tau_dlam[m00] = -mu[m00] * rho / f00
        d_ln_tau_dmu[m00] = -lam[m00] * rho / f00
        d_ln_tau_drho[m00] = -lam[m00] * mu[m00] / f00

        f10 = np.maximum(1.0 + mu[m10] * rho, _TAU_EPS)
        ln_tau[m10] = np.log(f10)
        d_ln_tau_dmu[m10] = rho / f10
        d_ln_tau_drho[m10] = mu[m10] / f10

        f01 = np.maximum(1.0 + lam[m01] * rho, _TAU_EPS)
        ln_tau[m01] = np.log(f01)
        d_ln_tau_dlam[m01] = rho / f01
        d_ln_tau_drho[m01] = lam[m01] / f01

        f11 = np.maximum(1.0 - rho, _TAU_EPS)
        ln_tau[m11] = np.log(f11)
        d_ln_tau_drho[m11] = -1.0 / f11

        ll = ln_tau + x * np.log(lam) - lam + y * np.log(mu) - mu
        data = -np.sum(w * ll)

        sum_att = att.sum()
        sum_def = deff.sum()
        ridge = ridge_alpha * (np.sum(att**2) + np.sum(deff**2))
        ident = IDENTIFICATION_KAPPA * (sum_att**2 + sum_def**2)
        value = data + ridge + ident

        dll_dlam = d_ln_tau_dlam + x / lam - 1.0
        dll_dmu = d_ln_tau_dmu + y / mu - 1.0

        g_c = -np.sum(w * (dll_dlam * lam + dll_dmu * mu))
        g_gamma = -np.sum(w * dll_dlam * lam * home_adv)

        contrib_home = -w * dll_dlam * lam  # d(data)/d(att[home team of m])
        contrib_away = -w * dll_dmu * mu  # d(data)/d(att[away team of m])
        g_att = np.bincount(home_i, weights=contrib_home, minlength=n_teams)
        g_att += np.bincount(away_i, weights=contrib_away, minlength=n_teams)
        g_def = np.bincount(away_i, weights=-contrib_home, minlength=n_teams)
        g_def += np.bincount(home_i, weights=-contrib_away, minlength=n_teams)

        g_att = g_att + 2.0 * ridge_alpha * att + 2.0 * IDENTIFICATION_KAPPA * sum_att
        g_def = g_def + 2.0 * ridge_alpha * deff + 2.0 * IDENTIFICATION_KAPPA * sum_def

        grad = np.empty(n_params)
        grad[0] = g_c
        grad[1] = g_gamma
        if fit_rho:
            grad[2] = -np.sum(w * d_ln_tau_drho)
        grad[n_scalar : n_scalar + n_teams] = g_att
        grad[n_scalar + n_teams :] = g_def
        return float(value), grad

    bounds = [(None, None), (None, None)]
    if fit_rho:
        bounds.append(RHO_BOUNDS)
    bounds += [(None, None)] * (2 * n_teams)

    res = minimize(
        objective,
        x0=np.zeros(n_params),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 20_000, "maxfun": 20_000},
    )

    c, gamma, rho, att, deff = unpack(res.x)
    return DixonColesFit(
        teams=teams,
        c=float(c),
        gamma=float(gamma),
        rho=float(rho),
        att={t: float(att[idx[t]]) for t in teams},
        deff={t: float(deff[idx[t]]) for t in teams},
        n_matches=len(matches),
        ridge_alpha=ridge_alpha,
        fit_rho=fit_rho,
        converged=bool(res.success),
    )


def fit_baseline(
    historical_with_exposure: pd.DataFrame, cfg: LayeredConfig
) -> DixonColesFit:
    """DOCS.md section 3.1 entry point: resolve weights, then fit.

    ``historical_with_exposure`` is the output of
    ``data.join_exposure(historical, wc2026_matches)`` -- must carry the
    ``exposure`` and boolean ``neutral`` columns.
    """
    weights = compute_weights(historical_with_exposure, cfg)
    return fit_dixon_coles_core(
        historical_with_exposure,
        weights,
        ridge_alpha=cfg.baseline_ridge_alpha,
        fit_rho=True,
    )


def save_fit(fit: DixonColesFit, path: str | Path) -> None:
    """Cache the fitted baseline to JSON (section 3.1: "refit only with --refit")."""
    Path(path).write_text(json.dumps(fit.to_json_dict(), indent=2), encoding="utf-8")


def load_fit(path: str | Path) -> DixonColesFit:
    """Load a previously cached baseline fit."""
    return DixonColesFit.from_json_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sanity_gates(fit: DixonColesFit) -> list[str]:
    """Section-3.1 post-fit sanity gates. Returns violation messages (warn, don't crash)."""
    warnings: list[str] = []

    att_spain = fit.att.get("Spain")
    att_saudi = fit.att.get("Saudi Arabia")
    if att_spain is None or att_saudi is None:
        warnings.append("sanity gate skipped: Spain or Saudi Arabia missing from fit")
    elif not (att_spain > att_saudi):
        warnings.append(
            f"att[Spain]={att_spain:.3f} does not exceed att[Saudi Arabia]={att_saudi:.3f}"
        )

    top10 = fit.top_attack(10)
    top10_teams = [t for t, _ in top10]
    mean_att = sum(fit.att[t] for t in top10_teams) / len(top10_teams)
    mean_def = sum(fit.deff[t] for t in top10_teams) / len(top10_teams)
    lam_top10 = math.exp(fit.c + mean_att - mean_def)
    if not (0.8 <= lam_top10 <= 2.5):
        warnings.append(
            f"implied neutral top10-vs-top10 lambda={lam_top10:.3f} outside [0.8, 2.5]"
        )

    if not (RHO_BOUNDS[0] < fit.rho < 0.0):
        warnings.append(f"rho={fit.rho:.4f} not in (-0.2, 0)")

    return warnings
