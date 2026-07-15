"""argparse entry point (DOCS.md section 7).

``fit``/``predict`` cover Models A, B, C; ``sweep`` (Model A's Layer-2 weight
w) and ``ablate`` (Model A refit on 2016+ vs full history) are Phase 4
additions, per DOCS.md section 9's phasing. Run from the repository root
(data/ and outputs/ are resolved relative to the current working directory):

    uv run wc2026 fit --model a
    uv run wc2026 predict --match FRA-ESP --model all
    uv run wc2026 sweep
    uv run wc2026 ablate
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .config import ModelConfig, load_config
from .data import (
    SEMIFINALISTS,
    join_exposure,
    load_fifa_player_stats,
    load_fifa_team_stats,
    load_historical_results,
    load_wc2026_matches,
    validate_team_coverage,
)
from .dixon_coles import DixonColesFit, fit_baseline, load_fit, sanity_gates, save_fit
from .formatting import (
    ComparisonRow,
    SweepRow,
    format_ablate_report,
    format_comparison_table,
    format_dixon_coles_diagnostics,
    format_layer23_diagnostics,
    format_layer3_diagnostics,
    format_prediction_block,
    format_pure_strengths,
    format_sweep_table,
)
from .model_layered import (
    apply_layer2,
    apply_layer3,
    compute_form_factor,
    layer2_cross_check_warnings,
)
from .model_pure import fit_pure_model
from .outcomes import FixtureOutcome, evaluate_fixture

TEAM_BY_CODE = {"FRA": "France", "ESP": "Spain", "ENG": "England", "ARG": "Argentina"}
FIXTURES = ("FRA-ESP", "ENG-ARG")

PARAMS_LAYERED_PATH = Path("outputs") / "params_layered.json"
OUTPUTS_DIR = Path("outputs")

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
    predict.add_argument("--model", choices=["a", "b", "c", "all"], default="all")

    sub.add_parser("sweep", help="Model A: W/D/W table across form_sweep weights")
    sub.add_parser("ablate", help="Model A: refit on 2016+ vs full history, show delta")
    return parser


def _fixture_teams(match_code: str) -> tuple[str, str]:
    home_code, away_code = match_code.split("-")
    return TEAM_BY_CODE[home_code], TEAM_BY_CODE[away_code]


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
    home: str, away: str, cfg: ModelConfig, data_dir: Path
) -> tuple[str, FixtureOutcome, dict]:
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
    assumptions = (
        f"half-life={cfg.layered.half_life_years:g}y, ridge={fit.ridge_alpha:g}, "
        f"γ={fit.gamma:+.3f}, ρ={fit.rho:+.3f}, form w={cfg.layered.form_blend_weight_w:g}"
    )
    block = (
        format_dixon_coles_diagnostics(fit, n_joined, warnings)
        + "\n\n"
        + format_layer23_diagnostics(
            home_factor, away_factor, layer2_warnings, availability_adjustments
        )
        + "\n\n"
        + format_prediction_block(outcome, "A/layered", assumptions)
    )
    params_used = {
        "baseline": fit.to_json_dict(),
        "n_exposure_joined": n_joined,
        "form_blend_weight_w": cfg.layered.form_blend_weight_w,
        "layer2_form_factors": {"home": asdict(home_factor), "away": asdict(away_factor)},
        "layer3_availability_adjustments": [asdict(a) for a in availability_adjustments],
    }
    return block, outcome, params_used


def _predict_pure_model(
    home: str, away: str, cfg: ModelConfig, matches, data_dir: Path, target: str, model_label: str
) -> tuple[str, FixtureOutcome, dict]:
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
    assumptions = (
        f"ridge={fit.ridge_alpha:g}, target={target}, WC2026-only ({fit.n_matches} "
        f"matches), no τ, no Layer 2 form multiplier, Layer 3 availability applied"
    )
    block = (
        format_pure_strengths(fit, model_label)
        + "\n\n"
        + format_layer3_diagnostics(availability_adjustments)
        + "\n\n"
        + format_prediction_block(outcome, model_label, assumptions)
    )
    params_used = {
        "fit": fit.to_json_dict(),
        "layer3_availability_adjustments": [asdict(a) for a in availability_adjustments],
    }
    return block, outcome, params_used


def _predict_model_b(
    home: str, away: str, cfg: ModelConfig, matches, data_dir: Path
) -> tuple[str, FixtureOutcome, dict]:
    return _predict_pure_model(home, away, cfg, matches, data_dir, "xg", "B/pure-xg")


def _predict_model_c(
    home: str, away: str, cfg: ModelConfig, matches, data_dir: Path
) -> tuple[str, FixtureOutcome, dict]:
    return _predict_pure_model(home, away, cfg, matches, data_dir, "goals", "C/pure-goals")


def _dump_prediction_json(
    match_code: str, model_key: str, outcome: FixtureOutcome, params_used: dict
) -> None:
    """Section 6: ``outputs/prediction_<FIXTURE>_<model>.json`` -- lambdas,
    W/D/W, full grid, advance, params used. Written for every model a
    ``predict`` invocation actually computes (not just under ``--model all``)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "fixture": match_code,
        "model": model_key,
        **outcome.to_json_dict(),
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

    requested = ["a", "b", "c"] if args.model == "all" else [args.model]
    blocks: list[str] = []
    outcomes: dict[str, FixtureOutcome] = {}
    predictors = {
        "a": lambda: _predict_model_a(home, away, cfg, data_dir),
        "b": lambda: _predict_model_b(home, away, cfg, matches, data_dir),
        "c": lambda: _predict_model_c(home, away, cfg, matches, data_dir),
    }
    for model in requested:
        block, outcome, params_used = predictors[model]()
        blocks.append(block)
        outcomes[model] = outcome
        _dump_prediction_json(args.match, model, outcome, params_used)

    if args.model == "all":
        blocks.append(_comparison_table(home, away, args.match, outcomes, cfg))
    print("\n\n".join(blocks))
    return 0


def _comparison_table(
    home: str,
    away: str,
    match_code: str,
    outcomes: dict[str, FixtureOutcome],
    cfg: ModelConfig,
) -> str:
    rows = [
        ComparisonRow(
            label,
            outcomes[key].p_home_win,
            outcomes[key].p_draw,
            outcomes[key].p_away_win,
            outcomes[key].p_home_advance,
        )
        for label, key in (("A/layered", "a"), ("B/pure-xg", "b"), ("C/pure-goals", "c"))
    ]

    market = cfg.market_reference.fixtures[match_code]
    rows.append(
        ComparisonRow(
            "market_reference", market[home], market["Draw"], market[away], None
        )
    )
    return format_comparison_table(home, away, rows)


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
        blocks.append(format_sweep_table(home, away, rows))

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
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
