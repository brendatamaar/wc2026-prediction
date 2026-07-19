"""argparse entry point (DOCS.md section 7).

``fit``/``predict`` cover Models A, B, C; ``sweep`` (Model A's Layer-2 weight
w) and ``ablate`` (Model A refit on 2016+ vs full history) are Phase 4
additions, per DOCS.md section 9's phasing. ``cv`` (DOCS_C2.md section 3 /
DOCS_B2.md section 2) is C2/B2's Phase 2: it must be run at least once before
``predict --model c2|b2`` will work. ``score`` (DOCS_C2.md section 5, C2/B2's
Phase 4) grades the pre-registered ``predict`` dumps against a realized
result -- it does not refit anything. Run from the repository root (data/ and
outputs/ are resolved relative to the current working directory):

    uv run wc2026 fit --model a
    uv run wc2026 predict --match FRA-ESP --model all
    uv run wc2026 sweep
    uv run wc2026 ablate
    uv run wc2026 cv --model both
    uv run wc2026 score --match FRA-ESP --result 2-1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ModelConfig, load_config
from .cv import CVCacheError, load_cv_selection, run_cv, save_cv_result
from .data import (
    SEMIFINALISTS,
    join_exposure,
    load_confederations,
    load_fifa_player_stats,
    load_fifa_team_stats,
    load_historical_results,
    load_semifinal_goal_events,
    load_wc2026_matches,
    validate_confederation_coverage,
    validate_team_coverage,
)
from .dixon_coles import DixonColesFit, fit_baseline, load_fit, sanity_gates, save_fit
from .formatting import (
    ComparisonRow,
    SweepRow,
    format_ablate_report,
    format_comparison_table,
    format_cv_report,
    format_dixon_coles_diagnostics,
    format_gh_diagnostics,
    format_layer23_diagnostics,
    format_layer3_diagnostics,
    format_prediction_block,
    format_pure_strengths,
    format_pure_strengths_v2,
    format_score_table,
    format_sweep_table,
    scorer_column_lines,
)
from .gh_average import gauss_hermite_average
from .model_layered import (
    apply_layer2,
    apply_layer3,
    compute_form_factor,
    layer2_cross_check_warnings,
)
from .model_pure import fit_pure_model
from .model_pure_v2 import fit_pure_model_v2
from .outcomes import FixtureOutcome, evaluate_fixture
from .score import build_score_report, parse_result, score_fixture
from .scorers import scorer_predictions, team_goal_pmf

TEAM_BY_CODE = {"FRA": "France", "ESP": "Spain", "ENG": "England", "ARG": "Argentina"}
FIXTURES = ("FRA-ESP", "ENG-ARG", "ESP-ARG")

#: DOCS.md section 0 kickoff table (UTC), used by DOCS_C2.md section 0's
#: pre-registration honesty rule: a C2/B2 prediction for a fixture whose
#: kickoff has already passed is a retrodiction, not a forecast.
FIXTURE_KICKOFF_UTC = {
    "FRA-ESP": datetime(2026, 7, 14, 19, 0, tzinfo=timezone.utc),
    "ENG-ARG": datetime(2026, 7, 15, 19, 0, tzinfo=timezone.utc),
    "ESP-ARG": datetime(2026, 7, 19, 19, 0, tzinfo=timezone.utc),
}


def _is_retrodiction(match_code: str) -> bool:
    return datetime.now(timezone.utc) >= FIXTURE_KICKOFF_UTC[match_code]

PARAMS_LAYERED_PATH = Path("outputs") / "params_layered.json"
OUTPUTS_DIR = Path("outputs")

#: Per-player semifinal goal events (scorer layer): the FIFA player-stats
#: file predates the semifinals, so the scorer shares top up their goals
#: component from this supplementary file (data.load_semifinal_goal_events).
SEMIFINAL_PLAYER_UPDATE_PATH = Path("semifinal_data") / "semifinal_player_stats_update.json"

#: ``ablate``'s restricted-history cutoff, per DOCS.md section 7's literal
#: text ("A refit on 2016+ vs full") -- not config-driven, since no config
#: key names it (NOTES.md).
ABLATE_CUTOFF = pd.Timestamp("2016-01-01")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wc2026", description="WC2026 semifinal predictions (see DOCS.md)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit model(s) and print diagnostics")
    fit.add_argument("--model", choices=["a", "b", "c", "all"], default="all")
    fit.add_argument("--refit", action="store_true", help="ignore Model A's params cache")

    predict = sub.add_parser("predict", help="print prediction block(s) for a fixture")
    predict.add_argument("--match", required=True, choices=FIXTURES)
    predict.add_argument(
        "--model", choices=["a", "b", "c", "b2", "c2", "all"], default="all"
    )

    sub.add_parser("sweep", help="Model A: W/D/W table across form_sweep weights")
    sub.add_parser("ablate", help="Model A: refit on 2016+ vs full history, show delta")

    cv = sub.add_parser("cv", help="10-fold CV grid search for C2/B2 (alpha_delta, alpha_conf)")
    cv.add_argument("--model", choices=["c2", "b2", "both"], default="both")

    score = sub.add_parser(
        "score", help="grade pre-registered prediction dumps against a realized result"
    )
    score.add_argument("--match", required=True, choices=FIXTURES)
    score.add_argument(
        "--result", required=True, help="90-minute score '<home_goals>-<away_goals>', e.g. '2-1'"
    )
    return parser


def _fixture_teams(match_code: str) -> tuple[str, str]:
    home_code, away_code = match_code.split("-")
    return TEAM_BY_CODE[home_code], TEAM_BY_CODE[away_code]


def _fixture_stage(matches: pd.DataFrame, home: str, away: str) -> str | None:
    """CSV ``stage`` of the (home, away) pairing -- the latest row, should a
    pairing ever recur across stages. Drives the stage-aware output labels
    (``[Final]`` header tag, ``win title``/``P(title)``)."""
    rows = matches[(matches["home_team"] == home) & (matches["away_team"] == away)]
    return str(rows.iloc[-1]["stage"]) if not rows.empty else None


def _scorer_outputs(
    home: str,
    away: str,
    outcome: FixtureOutcome,
    fifa_player_stats: dict,
    availability: dict,
    cfg: ModelConfig,
) -> tuple[list[str], dict]:
    """Scorer layer (scorers.py) for one model's outcome: the rendered
    right-column lines for the prediction block, plus the ``"scorers"``
    payload for the JSON dump. Production shares are model-independent, but
    each model thins them through its OWN grid marginals, so P(anytime)
    stays exactly consistent with the grid that model just reported.

    The semifinal goal-events top-up is config-gated
    (``scorers.use_semifinal_goal_events``); off means shares come from the
    aggregate FIFA player file alone, and ``semifinal_data/`` is not read."""
    nu = cfg.scorers.xg_blend_nu
    if cfg.scorers.use_semifinal_goal_events:
        semifinal_goals = load_semifinal_goal_events(
            SEMIFINAL_PLAYER_UPDATE_PATH, fifa_player_stats
        )
    else:
        semifinal_goals = {}
    home_scorers = scorer_predictions(
        home, away, team_goal_pmf(outcome.grid, "home"), fifa_player_stats,
        availability, nu, semifinal_goals,
    )
    away_scorers = scorer_predictions(
        away, home, team_goal_pmf(outcome.grid, "away"), fifa_player_stats,
        availability, nu, semifinal_goals,
    )
    lines = scorer_column_lines(
        home, away, home_scorers, away_scorers, nu, cfg.scorers.top_n_shown
    )
    payload = {
        "xg_blend_nu": nu,
        "use_semifinal_goal_events": cfg.scorers.use_semifinal_goal_events,
        "semifinal_goals_added": semifinal_goals,
        "home": [s.to_json_dict() for s in home_scorers],
        "away": [s.to_json_dict() for s in away_scorers],
    }
    return lines, payload


def _load_model_a(
    cfg: ModelConfig, data_dir: Path, refit: bool
) -> tuple[DixonColesFit, int, list[str]]:
    """Fit-or-load-cache Model A. Always re-runs the exposure join/coverage
    check (cheap; keeps the section-2 fail-loud guarantees live on every run).
    """
    wc2026_matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")
    validate_team_coverage(wc2026_matches, historical)
    historical_exp, n_joined = join_exposure(historical, wc2026_matches)

    if not refit and PARAMS_LAYERED_PATH.exists():
        fit = load_fit(PARAMS_LAYERED_PATH)
    else:
        fit = fit_baseline(historical_exp, cfg.layered)
        PARAMS_LAYERED_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_fit(fit, PARAMS_LAYERED_PATH)

    if not fit.converged:
        print("WARNING: Model A optimizer did not report convergence", file=sys.stderr)
    return fit, n_joined, sanity_gates(fit)


def _predict_model_a(
    home: str, away: str, cfg: ModelConfig, data_dir: Path, stage: str | None = None
) -> tuple[str, FixtureOutcome, dict, dict]:
    fit, n_joined, warnings = _load_model_a(cfg, data_dir, refit=False)
    wc2026_matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    fifa_team_stats = load_fifa_team_stats(data_dir / "fifa_team_stats_semifinalists.json")
    fifa_player_stats = load_fifa_player_stats(
        data_dir / "fifa_player_stats_semifinalists.json"
    )
    availability = json.loads((data_dir / "availability.json").read_text(encoding="utf-8"))

    # Neither semifinal is hosted by a semifinalist (hosts: USA/Mexico/Canada).
    lam_home, lam_away = fit.lambdas(home, away, exposure=1.0, neutral=True)

    home_factor = compute_form_factor(
        home, wc2026_matches, fit, fifa_team_stats, cfg.layered.form_clip
    )
    away_factor = compute_form_factor(
        away, wc2026_matches, fit, fifa_team_stats, cfg.layered.form_clip
    )
    lam_home, lam_away = apply_layer2(
        lam_home, lam_away, home_factor, away_factor, cfg.layered.form_blend_weight_w
    )
    layer2_warnings = layer2_cross_check_warnings([home_factor, away_factor])

    mult_home, mult_away, availability_adjustments = apply_layer3(
        home, away, availability, fifa_player_stats, fifa_team_stats, cfg.layered
    )
    lam_home *= mult_home
    lam_away *= mult_away

    outcome = evaluate_fixture(home, away, lam_home, lam_away, rho=fit.rho, cfg=cfg.output)
    scorer_lines, scorers_payload = _scorer_outputs(
        home, away, outcome, fifa_player_stats, availability, cfg
    )
    assumptions = (
        f"half-life={cfg.layered.half_life_years:g}y, ridge={fit.ridge_alpha:g}, "
        f"γ={fit.gamma:+.3f}, ρ={fit.rho:+.3f}, form w={cfg.layered.form_blend_weight_w:g}"
    )
    block = (
        format_dixon_coles_diagnostics(fit, n_joined, warnings, teams=(home, away))
        + "\n\n"
        + format_layer23_diagnostics(
            home_factor, away_factor, layer2_warnings, availability_adjustments
        )
        + "\n\n"
        + format_prediction_block(outcome, "A/layered", assumptions, stage, scorer_lines)
    )
    params_used = {
        "baseline": fit.to_json_dict(),
        "n_exposure_joined": n_joined,
        "form_blend_weight_w": cfg.layered.form_blend_weight_w,
        "layer2_form_factors": {"home": asdict(home_factor), "away": asdict(away_factor)},
        "layer3_availability_adjustments": [asdict(a) for a in availability_adjustments],
    }
    return block, outcome, params_used, scorers_payload


def _predict_pure_model(
    home: str,
    away: str,
    cfg: ModelConfig,
    matches,
    data_dir: Path,
    target: str,
    model_label: str,
    stage: str | None = None,
) -> tuple[str, FixtureOutcome, dict, dict]:
    fit = fit_pure_model(matches, target, cfg.pure_2026.ridge_alpha_default)
    if not fit.converged:
        print(f"WARNING: {model_label} optimizer did not report convergence", file=sys.stderr)
    lam_home, lam_away = fit.lambdas(home, away)

    # Layer 3 (availability) applies to B/C too, per user ruling (NOTES.md
    # Phase 4 addendum): fifa_team/player_stats_semifinalists.json and
    # availability.json are WC2026 tournament data, not an external form
    # rating, so folding them in doesn't double-count "the tournament IS the
    # data" the way Layer 2's form multiplier would (that compares actual
    # xG against a fitted baseline B/C don't have, and would re-use the same
    # 100 matches B/C already fit on).
    fifa_team_stats = load_fifa_team_stats(data_dir / "fifa_team_stats_semifinalists.json")
    fifa_player_stats = load_fifa_player_stats(
        data_dir / "fifa_player_stats_semifinalists.json"
    )
    availability = json.loads((data_dir / "availability.json").read_text(encoding="utf-8"))
    mult_home, mult_away, availability_adjustments = apply_layer3(
        home, away, availability, fifa_player_stats, fifa_team_stats, cfg.layered
    )
    lam_home *= mult_home
    lam_away *= mult_away

    outcome = evaluate_fixture(home, away, lam_home, lam_away, rho=0.0, cfg=cfg.output)
    scorer_lines, scorers_payload = _scorer_outputs(
        home, away, outcome, fifa_player_stats, availability, cfg
    )
    assumptions = (
        f"ridge={fit.ridge_alpha:g}, target={target}, WC2026-only ({fit.n_matches} "
        f"matches), no τ, no Layer 2 form multiplier, Layer 3 availability applied"
    )
    block = (
        format_pure_strengths(fit, model_label, teams=(home, away))
        + "\n\n"
        + format_layer3_diagnostics(availability_adjustments)
        + "\n\n"
        + format_prediction_block(outcome, model_label, assumptions, stage, scorer_lines)
    )
    params_used = {
        "fit": fit.to_json_dict(),
        "layer3_availability_adjustments": [asdict(a) for a in availability_adjustments],
    }
    return block, outcome, params_used, scorers_payload


def _predict_pure_model_v2(
    home: str,
    away: str,
    match_code: str,
    cfg: ModelConfig,
    matches: pd.DataFrame,
    data_dir: Path,
    target: str,
    model_label: str,
    model_key: str,
    stage: str | None = None,
) -> tuple[str, FixtureOutcome, dict, dict]:
    """Shared C2/B2 predict path (DOCS_C2.md, generalized over target by
    DOCS_B2.md). (alpha_delta, alpha_conf) come from the CV cache (DOCS_C2.md
    section 3) -- ``load_cv_selection`` fails loudly (raises
    ``CVCacheError``, caught by ``cmd_predict``) if ``outputs/cv_<model_key>
    .json`` is missing or stale relative to model_config.json. The point
    estimate (ln lam_home, ln lam_away) and its dispersion-scaled covariance
    (``fit.mean_log_lambda``/``fit.sigma_u``, DOCS_C2.md section 4 amended by
    DOCS_B2.md section 3) are averaged over via Gauss-Hermite quadrature
    (``gauss_hermite_average``) -- the FixtureOutcome downstream (grid, W/D/W,
    top scores, advance) is the AVERAGED one, not the raw point estimate.
    Layer 3 availability is applied to the mean log-rate before averaging
    (a deterministic shift, no added uncertainty), mirroring the same user
    ruling B/C already follow (NOTES.md Phase 4 addendum): the FIFA/
    availability files are WC2026 tournament data regardless of which
    estimator is fitting the rates. Layer 2 stays out for the same reason it
    stays out of B/C -- no independent baseline to compare actual xG against.
    """
    v2cfg = cfg.pure_2026_v2
    confederations = load_confederations(data_dir / "confederations.json")
    validate_confederation_coverage(matches, confederations)

    alpha_delta, alpha_conf = load_cv_selection(model_key, cfg, OUTPUTS_DIR)
    fit = fit_pure_model_v2(
        matches,
        confederations,
        target,
        alpha_delta=alpha_delta,
        alpha_conf=alpha_conf,
        margin_cap_goals=v2cfg.margin_cap_goals,
        recency_half_life_days=v2cfg.recency_half_life_days,
        fit_date=pd.Timestamp(v2cfg.fit_date),
    )
    if not fit.converged:
        print(f"WARNING: {model_label} optimizer did not report convergence", file=sys.stderr)
    mean_log_lambda = fit.mean_log_lambda(home, away)
    sigma_u = fit.sigma_u(home, away)

    fifa_team_stats = load_fifa_team_stats(data_dir / "fifa_team_stats_semifinalists.json")
    fifa_player_stats = load_fifa_player_stats(
        data_dir / "fifa_player_stats_semifinalists.json"
    )
    availability = json.loads((data_dir / "availability.json").read_text(encoding="utf-8"))
    mult_home, mult_away, availability_adjustments = apply_layer3(
        home, away, availability, fifa_player_stats, fifa_team_stats, cfg.layered
    )
    # A deterministic multiplier on lam is an additive shift on ln lam --
    # applied to the mean before GH averaging, Sigma_u untouched (Layer 3
    # carries no fitted uncertainty of its own).
    mean_log_lambda = mean_log_lambda + np.array([math.log(mult_home), math.log(mult_away)])

    gh_result = gauss_hermite_average(
        home, away, mean_log_lambda, sigma_u, cfg.output, v2cfg.gh_nodes
    )
    outcome = gh_result.outcome
    scorer_lines, scorers_payload = _scorer_outputs(
        home, away, outcome, fifa_player_stats, availability, cfg
    )

    retro = _is_retrodiction(match_code)
    assumptions = (
        f"target={target}, cap={v2cfg.margin_cap_goals:g}g, "
        f"half-life={v2cfg.recency_half_life_days:g}d, "
        f"α_δ={alpha_delta:g} α_m={alpha_conf:g} (CV-selected, {v2cfg.cv.folds}-fold), "
        f"K={v2cfg.gh_nodes} GH nodes (dispersion-scaled Σ_u), "
        f"Layer 3 availability applied"
        + (", RETRODICTION" if retro else "")
    )
    block = (
        format_pure_strengths_v2(fit, model_label, teams=(home, away))
        + "\n\n"
        + format_gh_diagnostics(model_label, gh_result, fit.dispersion_phi, fit.p_eff)
        + "\n\n"
        + format_layer3_diagnostics(availability_adjustments)
        + "\n\n"
        + ("[RETRODICTION -- match already played]\n" if retro else "")
        + format_prediction_block(outcome, model_label, assumptions, stage, scorer_lines)
    )
    params_used = {
        "fit": fit.to_json_dict(),
        "cv_selected": {"alpha_delta": alpha_delta, "alpha_conf": alpha_conf},
        "gh": {
            "mean_log_lambda": list(gh_result.mean_log_lambda),
            "sigma_u": gh_result.sigma_u.tolist(),
            "gh_nodes": gh_result.gh_nodes,
        },
        "layer3_availability_adjustments": [asdict(a) for a in availability_adjustments],
        "retrodiction": retro,
    }
    return block, outcome, params_used, scorers_payload


def _predict_model_c2(
    home: str, away: str, match_code: str, cfg: ModelConfig, matches, data_dir: Path,
    stage: str | None = None,
) -> tuple[str, FixtureOutcome, dict, dict]:
    return _predict_pure_model_v2(
        home, away, match_code, cfg, matches, data_dir, "goals", "C2/pure-goals-v2", "c2",
        stage,
    )


def _predict_model_b2(
    home: str, away: str, match_code: str, cfg: ModelConfig, matches, data_dir: Path,
    stage: str | None = None,
) -> tuple[str, FixtureOutcome, dict, dict]:
    return _predict_pure_model_v2(
        home, away, match_code, cfg, matches, data_dir, "xg", "B2/pure-xg-v2", "b2", stage
    )


def _predict_model_b(
    home: str, away: str, cfg: ModelConfig, matches, data_dir: Path, stage: str | None = None
) -> tuple[str, FixtureOutcome, dict, dict]:
    return _predict_pure_model(home, away, cfg, matches, data_dir, "xg", "B/pure-xg", stage)


def _predict_model_c(
    home: str, away: str, cfg: ModelConfig, matches, data_dir: Path, stage: str | None = None
) -> tuple[str, FixtureOutcome, dict, dict]:
    return _predict_pure_model(home, away, cfg, matches, data_dir, "goals", "C/pure-goals", stage)


def _dump_prediction_json(
    match_code: str,
    model_key: str,
    outcome: FixtureOutcome,
    params_used: dict,
    scorers: dict,
) -> None:
    """Section 6: ``outputs/prediction_<FIXTURE>_<model>.json`` -- lambdas,
    W/D/W, full grid, advance, scorer lines, params used. Written for every
    model a ``predict`` invocation actually computes (not just under
    ``--model all``)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "fixture": match_code,
        "model": model_key,
        **outcome.to_json_dict(),
        "scorers": scorers,
        "params_used": params_used,
    }
    path = OUTPUTS_DIR / f"prediction_{match_code}_{model_key}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def cmd_fit(args: argparse.Namespace) -> int:
    data_dir = Path("data")
    cfg = load_config(data_dir / "model_config.json")
    requested = ["a", "b", "c"] if args.model == "all" else [args.model]

    blocks: list[str] = []
    matches: pd.DataFrame | None = None
    for model in requested:
        if model == "a":
            fit, n_joined, warnings = _load_model_a(cfg, data_dir, args.refit)
            blocks.append(format_dixon_coles_diagnostics(fit, n_joined, warnings))
        else:
            if matches is None:
                matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
            target = "xg" if model == "b" else "goals"
            label = "B/pure-xg" if model == "b" else "C/pure-goals"
            fit = fit_pure_model(matches, target, cfg.pure_2026.ridge_alpha_default)
            if not fit.converged:
                print(f"WARNING: {label} optimizer did not report convergence", file=sys.stderr)
            blocks.append(format_pure_strengths(fit, label))
    print("\n\n".join(blocks))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    data_dir = Path("data")
    cfg = load_config(data_dir / "model_config.json")
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    home, away = _fixture_teams(args.match)

    scheduled = matches[
        (matches["status"] == "Scheduled")
        & (matches["home_team"] == home)
        & (matches["away_team"] == away)
    ]
    if scheduled.empty:
        print(f"error: no Scheduled fixture {home} vs {away} in the data", file=sys.stderr)
        return 2
    stage = str(scheduled.iloc[0]["stage"])

    requested = ["a", "b", "b2", "c", "c2"] if args.model == "all" else [args.model]
    blocks: list[str] = []
    outcomes: dict[str, FixtureOutcome] = {}
    predictors = {
        "a": lambda: _predict_model_a(home, away, cfg, data_dir, stage),
        "b": lambda: _predict_model_b(home, away, cfg, matches, data_dir, stage),
        "c": lambda: _predict_model_c(home, away, cfg, matches, data_dir, stage),
        "b2": lambda: _predict_model_b2(home, away, args.match, cfg, matches, data_dir, stage),
        "c2": lambda: _predict_model_c2(home, away, args.match, cfg, matches, data_dir, stage),
    }

    for model in requested:
        try:
            block, outcome, params_used, scorers_payload = predictors[model]()
        except CVCacheError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        blocks.append(block)
        outcomes[model] = outcome
        _dump_prediction_json(args.match, model, outcome, params_used, scorers_payload)

    if args.model == "all":
        blocks.append(_comparison_table(home, away, args.match, outcomes, cfg, stage))
    print("\n\n".join(blocks))
    return 0


def _comparison_table(
    home: str,
    away: str,
    match_code: str,
    outcomes: dict[str, FixtureOutcome],
    cfg: ModelConfig,
    stage: str | None = None,
) -> str:
    rows = [
        ComparisonRow(
            label,
            outcomes[key].p_home_win,
            outcomes[key].p_draw,
            outcomes[key].p_away_win,
            outcomes[key].p_home_advance,
        )
        for label, key in (
            ("A/layered", "a"),
            ("B/pure-xg", "b"),
            ("B2/pure-xg-v2", "b2"),
            ("C/pure-goals", "c"),
            ("C2/pure-goals-v2", "c2"),
        )
    ]

    market = cfg.market_reference.fixtures[match_code]
    rows.append(
        ComparisonRow(
            "market_reference", market[home], market["Draw"], market[away], None
        )
    )
    return format_comparison_table(home, away, rows, stage)


def cmd_sweep(args: argparse.Namespace) -> int:
    """DOCS.md section 7 ``sweep``: Model A's W/D/W (+ advance) across
    ``form_sweep`` Layer-2 weights, for both fixtures. Layer 3 (availability)
    is held fixed at its configured multiplier -- only w is swept."""
    data_dir = Path("data")
    cfg = load_config(data_dir / "model_config.json")
    fit, _n_joined, _warnings = _load_model_a(cfg, data_dir, refit=False)
    wc2026_matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    fifa_team_stats = load_fifa_team_stats(data_dir / "fifa_team_stats_semifinalists.json")
    fifa_player_stats = load_fifa_player_stats(
        data_dir / "fifa_player_stats_semifinalists.json"
    )
    availability = json.loads((data_dir / "availability.json").read_text(encoding="utf-8"))

    blocks: list[str] = []
    for match_code in FIXTURES:
        home, away = _fixture_teams(match_code)
        lam_home_base, lam_away_base = fit.lambdas(home, away, exposure=1.0, neutral=True)
        home_factor = compute_form_factor(
            home, wc2026_matches, fit, fifa_team_stats, cfg.layered.form_clip
        )
        away_factor = compute_form_factor(
            away, wc2026_matches, fit, fifa_team_stats, cfg.layered.form_clip
        )
        mult_home, mult_away, _adjustments = apply_layer3(
            home, away, availability, fifa_player_stats, fifa_team_stats, cfg.layered
        )

        rows = []
        for w in cfg.layered.form_sweep:
            lam_home, lam_away = apply_layer2(
                lam_home_base, lam_away_base, home_factor, away_factor, w
            )
            lam_home *= mult_home
            lam_away *= mult_away
            outcome = evaluate_fixture(home, away, lam_home, lam_away, rho=fit.rho, cfg=cfg.output)
            rows.append(
                SweepRow(w, outcome.p_home_win, outcome.p_draw, outcome.p_away_win,
                          outcome.p_home_advance)
            )
        blocks.append(
            format_sweep_table(home, away, rows, _fixture_stage(wc2026_matches, home, away))
        )

    print("\n\n".join(blocks))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    """DOCS.md section 7 ``ablate``: Model A refit on 2016+ vs the full
    2010+ history, showing the delta (expected close to 0 -- the half-life
    decay already discounts pre-cutoff matches heavily)."""
    data_dir = Path("data")
    cfg = load_config(data_dir / "model_config.json")
    wc2026_matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")
    validate_team_coverage(wc2026_matches, historical)
    historical_exp, _n_joined = join_exposure(historical, wc2026_matches)

    full_fit = fit_baseline(historical_exp, cfg.layered)
    restricted = historical_exp[historical_exp["date"] >= ABLATE_CUTOFF]
    restricted_fit = fit_baseline(restricted, cfg.layered)

    if not full_fit.converged or not restricted_fit.converged:
        print("WARNING: one of the ablate fits did not report convergence", file=sys.stderr)

    rows: list[tuple[str, float, float]] = [
        ("c", full_fit.c, restricted_fit.c),
        ("γ (home adv.)", full_fit.gamma, restricted_fit.gamma),
        ("ρ (Dixon-Coles)", full_fit.rho, restricted_fit.rho),
    ]
    for team in SEMIFINALISTS:
        rows.append((f"{team} att", full_fit.att[team], restricted_fit.att[team]))
        rows.append((f"{team} def", full_fit.deff[team], restricted_fit.deff[team]))
    for match_code in FIXTURES:
        home, away = _fixture_teams(match_code)
        lam_h_full, lam_a_full = full_fit.lambdas(home, away, exposure=1.0, neutral=True)
        lam_h_restr, lam_a_restr = restricted_fit.lambdas(home, away, exposure=1.0, neutral=True)
        rows.append((f"{match_code} λ_home", lam_h_full, lam_h_restr))
        rows.append((f"{match_code} λ_away", lam_a_full, lam_a_restr))

    print(
        format_ablate_report(
            ABLATE_CUTOFF.date().isoformat(), full_fit.n_matches, restricted_fit.n_matches, rows
        )
    )
    return 0


_CV_TARGET_BY_MODEL = {"c2": "goals", "b2": "xg"}
_CV_LABEL_BY_MODEL = {"c2": "C2/pure-goals-v2", "b2": "B2/pure-xg-v2"}


def cmd_cv(args: argparse.Namespace) -> int:
    """DOCS_C2.md section 3 / DOCS_B2.md section 2 ``wc2026 cv``: 10-fold CV
    grid search over (alpha_delta, alpha_conf) for c2 and/or b2. Writes
    ``outputs/cv_<model>.json`` (full grid, selection, config snapshot) --
    the cache ``predict --model c2|b2`` requires."""
    data_dir = Path("data")
    cfg = load_config(data_dir / "model_config.json")
    matches = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")
    validate_confederation_coverage(matches, confederations)

    requested = ["c2", "b2"] if args.model == "both" else [args.model]
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for model in requested:
        result = run_cv(matches, confederations, _CV_TARGET_BY_MODEL[model], cfg)
        save_cv_result(result, OUTPUTS_DIR / f"cv_{model}.json")
        blocks.append(format_cv_report(_CV_LABEL_BY_MODEL[model], result))

    print("\n\n".join(blocks))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """DOCS_C2.md section 5 ``wc2026 score``: grades the pre-registered
    ``outputs/prediction_<FIXTURE>_<model>.json`` dumps against a realized
    result -- not a refit. Writes ``outputs/score_<FIXTURE>.json`` alongside
    the stdout table."""
    try:
        result = parse_result(args.result)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    home, away = _fixture_teams(args.match)
    scores = score_fixture(args.match, result, OUTPUTS_DIR)
    report = build_score_report(args.match, result, scores)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / f"score_{args.match}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(format_score_table(home, away, result, scores))
    return 0


def main(argv: list[str] | None = None) -> int:
    # Keep λ/×/→/± printable when stdout is redirected on Windows (cp1252).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.command == "fit":
        return cmd_fit(args)
    if args.command == "predict":
        return cmd_predict(args)
    if args.command == "sweep":
        return cmd_sweep(args)
    if args.command == "ablate":
        return cmd_ablate(args)
    if args.command == "cv":
        return cmd_cv(args)
    if args.command == "score":
        return cmd_score(args)
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
