"""``wc2026 cv`` (DOCS_C2.md section 3, generalized to both targets by
DOCS_B2.md section 2): 10-fold grid search over the 5x5 (alpha_delta,
alpha_conf) grid for the shared C2/B2 hierarchical estimator.

Held-out metric is **unweighted Poisson NLL on raw (uncapped) goals**,
identical for both b2 and c2 (DOCS_B2.md section 2) -- for b2 this is the one
deliberate place goals enter the b2 pipeline (hyperparameter selection only,
never the fit itself, which stays on xG).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import ModelConfig
from .model_pure_v2 import PureModelFitV2, Target, cv_fold, fit_pure_model_v2


class CVCacheError(RuntimeError):
    """``cv_<model>.json`` is missing or stale relative to model_config.json."""


def _config_snapshot(cfg: ModelConfig) -> dict:
    """The slice of ``pure_2026_v2`` the CV grid search actually depends on --
    used both to stamp a freshly written cache and to detect staleness in
    :func:`load_cv_selection`. Deliberately excludes ``gh_nodes`` (Phase 3,
    unrelated to CV) so a GH-only config edit doesn't spuriously invalidate
    an otherwise-valid cache."""
    v2 = cfg.pure_2026_v2
    return {
        "margin_cap_goals": v2.margin_cap_goals,
        "recency_half_life_days": v2.recency_half_life_days,
        "fit_date": v2.fit_date,
        "cv": {
            "folds": v2.cv.folds,
            "fold_rule": v2.cv.fold_rule,
            "alpha_delta_grid": list(v2.cv.alpha_delta_grid),
            "alpha_conf_grid": list(v2.cv.alpha_conf_grid),
            "heldout_metric": v2.cv.heldout_metric,
        },
    }


def _heldout_poisson_nll(fit: PureModelFitV2, holdout: pd.DataFrame) -> float:
    """Sum of unweighted Poisson NLL, ``r - y*ln(r)``, over both team-match
    observations of every held-out row, using ``fit``'s composed att/def and
    the row's own exposure -- mirrors the fit's own data term (DOCS_C2.md
    section 2) but on raw (uncapped) goals with weight 1, per section 3."""
    total = 0.0
    for row in holdout.itertuples():
        lam_home = row.exposure * math.exp(
            fit.a + fit.att[row.home_team] - fit.deff[row.away_team]
        )
        lam_away = row.exposure * math.exp(
            fit.a + fit.att[row.away_team] - fit.deff[row.home_team]
        )
        total += lam_home - row.home_score * math.log(lam_home)
        total += lam_away - row.away_score * math.log(lam_away)
    return total


@dataclass(frozen=True)
class CVResult:
    """One target's full grid-search outcome (DOCS_C2.md section 3)."""

    target: str
    scores: dict[tuple[float, float], float]
    selected_alpha_delta: float
    selected_alpha_conf: float
    config_snapshot: dict

    def to_json_dict(self) -> dict:
        return {
            "target": self.target,
            "scores": [
                {"alpha_delta": ad, "alpha_conf": am, "score": score}
                for (ad, am), score in self.scores.items()
            ],
            "selected": {
                "alpha_delta": self.selected_alpha_delta,
                "alpha_conf": self.selected_alpha_conf,
            },
            "config_snapshot": self.config_snapshot,
        }


def _select_best(scores: dict[tuple[float, float], float]) -> tuple[float, float]:
    """Minimizing (alpha_delta, alpha_conf); ties break toward the larger
    *sum* of alphas (more shrinkage) -- DOCS_C2.md section 3 says "ties break
    toward larger alpha values" without disambiguating a tie on only one
    axis, so this is the simplest reading (NOTES.md)."""
    return min(scores, key=lambda pair: (scores[pair], -(pair[0] + pair[1])))


def run_cv(
    matches: pd.DataFrame,
    confederations: dict[str, str],
    target: Target,
    cfg: ModelConfig,
) -> CVResult:
    """DOCS_C2.md section 3: fit each of the 5x5 (alpha_delta, alpha_conf)
    grid points on 9-of-10 folds (fold(match) = match_id % folds), score the
    held-out fold, sum across folds, then select via :func:`_select_best`."""
    v2cfg = cfg.pure_2026_v2
    fit_date = pd.Timestamp(v2cfg.fit_date)

    played = matches[matches["status"] == "Played"].copy()
    played["fold"] = played["match_id"].apply(lambda mid: cv_fold(mid, v2cfg.cv.folds))

    scores: dict[tuple[float, float], float] = {}
    for alpha_delta in v2cfg.cv.alpha_delta_grid:
        for alpha_conf in v2cfg.cv.alpha_conf_grid:
            total = 0.0
            for k in range(v2cfg.cv.folds):
                train = played[played["fold"] != k]
                test = played[played["fold"] == k]
                fit = fit_pure_model_v2(
                    train,
                    confederations,
                    target,
                    alpha_delta=alpha_delta,
                    alpha_conf=alpha_conf,
                    margin_cap_goals=v2cfg.margin_cap_goals,
                    recency_half_life_days=v2cfg.recency_half_life_days,
                    fit_date=fit_date,
                )
                total += _heldout_poisson_nll(fit, test)
            scores[(alpha_delta, alpha_conf)] = total

    best_pair = _select_best(scores)
    return CVResult(
        target=target,
        scores=scores,
        selected_alpha_delta=best_pair[0],
        selected_alpha_conf=best_pair[1],
        config_snapshot=_config_snapshot(cfg),
    )


def save_cv_result(result: CVResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result.to_json_dict(), indent=2), encoding="utf-8")


def load_cv_selection(
    model_key: str, cfg: ModelConfig, outputs_dir: Path
) -> tuple[float, float]:
    """Load the CV-selected ``(alpha_delta, alpha_conf)`` for ``model_key``
    ("c2" or "b2"). Fails loudly (DOCS_C2.md section 3) if the cache is
    missing, or if its stamped config snapshot no longer matches the current
    ``model_config.json`` (test 10)."""
    path = Path(outputs_dir) / f"cv_{model_key}.json"
    if not path.exists():
        raise CVCacheError(f"no {path} cache found -- run `wc2026 cv` first")

    raw = json.loads(path.read_text(encoding="utf-8"))
    current = _config_snapshot(cfg)
    if raw["config_snapshot"] != current:
        raise CVCacheError(
            f"{path} is stale (model_config.json changed since it was written) "
            f"-- run `wc2026 cv` first"
        )
    return raw["selected"]["alpha_delta"], raw["selected"]["alpha_conf"]
