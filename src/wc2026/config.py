"""Typed mirror of ``data/model_config.json`` (DOCS.md section 2.5).

Every tunable knob lives in the JSON file; this module only gives it a typed,
frozen shape. The competition-weight mini-DSL (``exact:`` / ``contains:`` /
``default`` keys) is stored verbatim here; its resolver ships with Model A in
Phase 2, which is the only consumer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EnglandRegime:
    start: str
    pre_regime_weight_multiplier: float
    rationale: str


@dataclass(frozen=True)
class FatigueModifier:
    enabled: bool
    note: str


@dataclass(frozen=True)
class LayeredConfig:
    history_start: str
    half_life_years: float
    baseline_ridge_alpha: float
    competition_weights: dict[str, float]
    england_regime: EnglandRegime
    form_blend_weight_w: float
    form_sweep: tuple[float, ...]
    form_clip: tuple[float, float]
    replacement_discount: float
    fatigue_modifier: FatigueModifier


@dataclass(frozen=True)
class Pure2026Config:
    ridge_alpha_default: float
    ridge_sweep: tuple[float, ...]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class CVConfig:
    folds: int
    fold_rule: str
    alpha_delta_grid: tuple[float, ...]
    alpha_conf_grid: tuple[float, ...]
    heldout_metric: str


@dataclass(frozen=True)
class Pure2026V2Config:
    margin_cap_goals: float
    recency_half_life_days: float
    fit_date: str
    cv: CVConfig
    gh_nodes: int


@dataclass(frozen=True)
class ScorersConfig:
    xg_blend_nu: float  # weight on xG (vs goals) in the production blend
    top_n_shown: int  # scorer rows printed per team (JSON dumps carry all)
    #: Top up the goals component with the per-match semifinal goal events
    #: (semifinal_data/, data.load_semifinal_goal_events). Off = shares come
    #: from the aggregate FIFA player file alone (its vintage: through QF).
    use_semifinal_goal_events: bool


@dataclass(frozen=True)
class ShootoutRecord:
    played: int
    won: int

    @property
    def win_rate(self) -> float:
        return self.won / self.played


@dataclass(frozen=True)
class OutputConfig:
    max_goals_grid: int
    et_lambda_factor: float
    pen_base: float
    pen_tilt_cap: float
    shootout_history_alltime: dict[str, ShootoutRecord]


@dataclass(frozen=True)
class MarketReference:
    source: str
    fixtures: dict[str, dict[str, float]]  # "FRA-ESP" -> {"France": 0.409, ...}


@dataclass(frozen=True)
class ModelConfig:
    layered: LayeredConfig
    pure_2026: Pure2026Config
    pure_2026_v2: Pure2026V2Config
    output: OutputConfig
    scorers: ScorersConfig
    market_reference: MarketReference


def load_config(path: str | Path) -> ModelConfig:
    """Load and type ``model_config.json``. Raises on missing keys (loudly)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    lay = raw["layered"]
    layered = LayeredConfig(
        history_start=lay["history_start"],
        half_life_years=lay["half_life_years"],
        baseline_ridge_alpha=lay["baseline_ridge_alpha"],
        competition_weights=dict(lay["competition_weights"]),
        england_regime=EnglandRegime(**lay["england_regime"]),
        form_blend_weight_w=lay["form_blend_weight_w"],
        form_sweep=tuple(lay["form_sweep"]),
        form_clip=(lay["form_clip"][0], lay["form_clip"][1]),
        replacement_discount=lay["replacement_discount"],
        fatigue_modifier=FatigueModifier(**lay["fatigue_modifier"]),
    )

    pure = raw["pure_2026"]
    pure_2026 = Pure2026Config(
        ridge_alpha_default=pure["ridge_alpha_default"],
        ridge_sweep=tuple(pure["ridge_sweep"]),
        targets=tuple(pure["targets"]),
    )

    pure_v2 = raw["pure_2026_v2"]
    cv_raw = pure_v2["cv"]
    pure_2026_v2 = Pure2026V2Config(
        margin_cap_goals=pure_v2["margin_cap_goals"],
        recency_half_life_days=pure_v2["recency_half_life_days"],
        fit_date=pure_v2["fit_date"],
        cv=CVConfig(
            folds=cv_raw["folds"],
            fold_rule=cv_raw["fold_rule"],
            alpha_delta_grid=tuple(cv_raw["alpha_delta_grid"]),
            alpha_conf_grid=tuple(cv_raw["alpha_conf_grid"]),
            heldout_metric=cv_raw["heldout_metric"],
        ),
        gh_nodes=pure_v2["gh_nodes"],
    )

    out = raw["output"]
    output = OutputConfig(
        max_goals_grid=out["max_goals_grid"],
        et_lambda_factor=out["et_lambda_factor"],
        pen_base=out["pen_base"],
        pen_tilt_cap=out["pen_tilt_cap"],
        shootout_history_alltime={
            team: ShootoutRecord(**rec)
            for team, rec in out["shootout_history_alltime"].items()
        },
    )

    sco = raw["scorers"]
    scorers = ScorersConfig(
        xg_blend_nu=sco["xg_blend_nu"],
        top_n_shown=sco["top_n_shown"],
        use_semifinal_goal_events=sco["use_semifinal_goal_events"],
    )

    market_raw = raw["market_reference"]
    market = MarketReference(
        source=market_raw["source"],
        fixtures={k: dict(v) for k, v in market_raw.items() if k != "source"},
    )

    return ModelConfig(
        layered=layered,
        pure_2026=pure_2026,
        pure_2026_v2=pure_2026_v2,
        output=output,
        scorers=scorers,
        market_reference=market,
    )
