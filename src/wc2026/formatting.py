"""ASCII output blocks (DOCS.md section 6).

The per-model prediction block reproduces the section-6 template exactly
(fixture orientation home-first). ``format_comparison_table`` is the
``--model all`` addition: rows A/B/C/market_reference, columns P(home)/
P(draw)/P(away)/P(home advance) (market row's advance column is blank, per
section 6 -- it's a static reference, not a knockout-advance model).

Stage-aware labels: callers may pass the fixture's CSV ``stage``; it is shown
in the block header, and for the Final the advance quantity is relabeled
``win title`` / ``P(title)`` -- a final's winner is champion, not an
advancer. Numbers and the ET/penalty mechanics are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cv import CVResult
from .data import SEMIFINALISTS
from .dixon_coles import DixonColesFit
from .gh_average import GHOutcome
from .model_layered import AvailabilityAdjustment, FormFactor
from .model_pure import PureModelFit
from .model_pure_v2 import PureModelFitV2
from .outcomes import FixtureOutcome
from .score import MODEL_LABEL, ModelScore, RealizedResult
from .scorers import ScorerPrediction

RULE = "=" * 42


def _pct(p: float) -> str:
    return f"{100.0 * p:.1f}%"


def _two_columns(left: list[str], right: list[str], gap: int = 3) -> list[str]:
    """Merge two line lists side by side; whichever column is shorter pads
    with blanks, and merged lines are right-stripped."""
    left_width = max(len(line) for line in left)
    merged = []
    for k in range(max(len(left), len(right))):
        l = left[k] if k < len(left) else ""
        r = right[k] if k < len(right) else ""
        merged.append((l.ljust(left_width + gap) + r).rstrip())
    return merged


def format_prediction_block(
    outcome: FixtureOutcome,
    model_label: str,
    assumptions: str,
    stage: str | None = None,
    scorer_lines: list[str] | None = None,
) -> str:
    """One section-6 ASCII block, e.g. header ``France  vs  Spain   [model: C/pure-goals]``.

    ``scorer_lines`` (:func:`scorer_column_lines`) render as a second column
    beside the top-8 scorelines; ``None`` keeps the single-column layout."""
    header = f"  {outcome.home_team}  vs  {outcome.away_team}".ljust(29)
    if stage:
        header += f"[{stage}] "
    header += f"[model: {model_label}]"

    labels = [
        f"P({outcome.home_team} win):",
        "P(Draw):",
        f"P({outcome.away_team} win):",
    ]
    width = max(len(label) for label in labels) + 1
    probs = [outcome.p_home_win, outcome.p_draw, outcome.p_away_win]

    lines = [RULE, header, RULE]
    lines += [f"  {label.ljust(width)}{_pct(p)}" for label, p in zip(labels, probs)]
    lines.append("")
    score_lines = ["  Most likely scores (top 8):"]
    score_lines += [f"    {i}-{j}  →  {_pct(p)}" for i, j, p in outcome.top_scores]
    if scorer_lines is None:
        lines += score_lines
    else:
        lines += _two_columns(score_lines, scorer_lines)
    lines.append("")
    advance_label = "win title" if stage == "Final" else "advance"
    lines.append(
        f"  Extra Time at λ×{outcome.et_lambda_factor:.2f}; "
        f"Penalties p({outcome.home_team})={outcome.p_pen_home:.2f}"
    )
    lines.append(f"  P({outcome.home_team} {advance_label}): {_pct(outcome.p_home_advance)}")
    lines.append(f"  Assumptions: {assumptions}")
    lines.append(RULE)
    return "\n".join(lines)


def format_pure_strengths(
    fit: PureModelFit, model_label: str, teams: tuple[str, ...] | None = None
) -> str:
    """Section-4 mandatory honesty output: semifinalist att/def with SEs.

    The error bars are part of the experiment's point -- print them, don't
    bury them. ``teams`` restricts the rows (predict passes the fixture's two
    sides, home-first); default is all semifinalists (the ``fit`` command).
    """
    lines = [
        f"Fitted strengths [{model_label}] on {fit.n_matches} WC2026 matches, "
        f"ridge α={fit.ridge_alpha:g} (SEs: exact Hessian of the penalized "
        f"objective):",
        f"  {'team':<12}{'att':>16}{'def':>16}",
    ]
    for team in (teams if teams is not None else SEMIFINALISTS):
        att = f"{fit.att[team]:+.3f} ± {fit.se_att[team]:.3f}"
        deff = f"{fit.deff[team]:+.3f} ± {fit.se_def[team]:.3f}"
        lines.append(f"  {team:<12}{att:>16}{deff:>16}")
    return "\n".join(lines)


def format_pure_strengths_v2(
    fit: PureModelFitV2, model_label: str, teams: tuple[str, ...] | None = None
) -> str:
    """Honesty output for C2/B2: composed att/def plus the confederation-mean
    / team-offset decomposition that produces them (DOCS_C2.md section 2).
    No per-team SEs here -- DOCS_C2.md section 4's Gauss-Hermite uncertainty
    is fixture-specific (Sigma_u depends on which two teams are playing), so
    it's reported per-prediction by :func:`format_gh_diagnostics`, not here.
    ``teams`` restricts the rows as in :func:`format_pure_strengths`."""
    lines = [
        f"Fitted strengths [{model_label}] on {fit.n_matches} WC2026 matches, "
        f"alpha_delta={fit.alpha_delta:g} alpha_conf={fit.alpha_conf:g} "
        f"(confederation-pooled; fixture-level SEs in the GH block below):",
        f"  {'team':<12}{'confederation':<14}{'att':>10}{'def':>10}"
        f"{'(m_att+d_att)':>16}{'(m_def+d_def)':>16}",
    ]
    for team in (teams if teams is not None else SEMIFINALISTS):
        conf = fit.confederations[team]
        att_decomp = f"{fit.m_att[conf]:+.3f}{fit.delta_att[team]:+.3f}"
        def_decomp = f"{fit.m_def[conf]:+.3f}{fit.delta_def[team]:+.3f}"
        lines.append(
            f"  {team:<12}{conf:<14}{fit.att[team]:>+10.4f}{fit.deff[team]:>+10.4f}"
            f"{att_decomp:>16}{def_decomp:>16}"
        )
    return "\n".join(lines)


def format_gh_diagnostics(
    model_label: str, gh: GHOutcome, dispersion_phi: float, p_eff: float
) -> str:
    """DOCS_C2.md section 4 / DOCS_B2.md section 3: the Gauss-Hermite
    uncertainty-propagation report -- Sigma_u's diagonal as +-SE on each ln
    lambda, the node count K, and the dispersion diagnostics (phi_hat, p_eff)
    that scaled Sigma_u in the first place."""
    se_home, se_away = gh.se_log_lambda()
    ln_home, ln_away = gh.mean_log_lambda
    return "\n".join(
        [
            f"Uncertainty propagation [{model_label}] (K={gh.gh_nodes} nodes):",
            f"  ln λ({gh.outcome.home_team}) = {ln_home:+.4f} ± {se_home:.4f}",
            f"  ln λ({gh.outcome.away_team}) = {ln_away:+.4f} ± {se_away:.4f}",
            f"  dispersion φ̂={dispersion_phi:.4f}, p_eff={p_eff:.2f}",
        ]
    )


def format_cv_report(model_label: str, result: CVResult) -> str:
    """DOCS_C2.md section 3 ``wc2026 cv`` output: the full 5x5 held-out-NLL
    grid plus the selected (alpha_delta, alpha_conf) pair, for one target."""
    alpha_delta_grid = sorted({ad for ad, _ in result.scores})
    alpha_conf_grid = sorted({am for _, am in result.scores})

    header = ["α_δ \\ α_m"] + [f"{am:g}" for am in alpha_conf_grid]
    table_rows = [
        [f"{ad:g}"] + [f"{result.scores[(ad, am)]:.2f}" for am in alpha_conf_grid]
        for ad in alpha_delta_grid
    ]
    widths = [
        max(len(header[c]), *(len(r[c]) for r in table_rows)) for c in range(len(header))
    ]

    def fmt_row(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    cv_meta = result.config_snapshot["cv"]
    lines = [
        f"CV grid search [{model_label}] target={result.target}, "
        f"{len(alpha_delta_grid)}x{len(alpha_conf_grid)} grid, "
        f"{cv_meta['folds']}-fold, held-out metric={cv_meta['heldout_metric']}:",
        fmt_row(header),
        fmt_row(["-" * w for w in widths]),
    ]
    lines += [fmt_row(r) for r in table_rows]
    selected_score = result.scores[(result.selected_alpha_delta, result.selected_alpha_conf)]
    lines.append(
        f"  Selected: α_δ={result.selected_alpha_delta:g}, "
        f"α_m={result.selected_alpha_conf:g} (held-out NLL={selected_score:.2f})"
    )
    return "\n".join(lines)


def format_dixon_coles_diagnostics(
    fit: DixonColesFit, n_joined: int, warnings: list[str],
    teams: tuple[str, ...] | None = None,
) -> str:
    """Model A post-fit report: exposure join count, top-10 attack, c/gamma/rho, sanity gates.

    ``teams`` restricts the ratings table as in :func:`format_pure_strengths`;
    the top-10 attack list is model-wide and never filtered."""
    lines = [
        f"Model A baseline fit on {fit.n_matches} historical rows "
        f"(exposure join: {n_joined}/102 WC2026 rows matched):",
        f"  c (intercept)     = {fit.c:+.4f}",
        f"  γ (home adv.)     = {fit.gamma:+.4f}",
        f"  ρ (Dixon-Coles)   = {fit.rho:+.4f}",
        "",
        "  Top-10 by attack rating:",
    ]
    lines += [f"    {i + 1:>2}. {team:<24}{att:+.3f}" for i, (team, att) in enumerate(fit.top_attack(10))]
    lines.append("")
    roster_label = "Fixture teams" if teams is not None else "Semifinalists"
    lines.append(f"  {roster_label} — attack AND defense ratings:")
    lines.append(f"    {'team':<12}{'att':>10}{'def':>10}")
    lines += [
        f"    {team:<12}{fit.att[team]:>+10.4f}{fit.deff[team]:>+10.4f}"
        for team in (teams if teams is not None else SEMIFINALISTS)
    ]
    if warnings:
        lines.append("")
        lines += [f"  WARNING: {w}" for w in warnings]
    return "\n".join(lines)


def format_layer23_diagnostics(
    home_factor: FormFactor,
    away_factor: FormFactor,
    layer2_warnings: list[str],
    availability_adjustments: list[AvailabilityAdjustment],
) -> str:
    """Layer 2 (section 3.2) form factors and Layer 3 (section 3.3)
    availability adjustments applied to one fixture's Model A lambdas."""
    lines = ["Layer 2 (WC2026 xG form) + Layer 3 (availability):"]
    for f in (home_factor, away_factor):
        lines.append(
            f"  {f.team:<12}F_att={f.f_att_raw:.3f}->{f.f_att:.3f}  "
            f"F_def={f.f_def_raw:.3f}->{f.f_def:.3f}  "
            f"xG cross-check |Σsofascore-FIFA|/FIFA={f.cross_check_delta:.1%}"
        )
    if layer2_warnings:
        lines += [f"  WARNING: {w}" for w in layer2_warnings]

    if availability_adjustments:
        lines.append("")
        for adj in availability_adjustments:
            share = (
                f"share_att={adj.share_att:.4f}"
                if adj.share_att is not None
                else f"mins_share={adj.mins_share:.4f}"
            )
            lines.append(
                f"  {adj.player} ({adj.team}, {adj.position}, out) "
                f"[{adj.role}]: {share} -> ×{adj.multiplier:.4f} on {adj.applies_to}'s λ"
            )
    return "\n".join(lines)


def format_layer3_diagnostics(availability_adjustments: list[AvailabilityAdjustment]) -> str:
    """Layer 3 (section 3.3) availability adjustments applied to Models B/C's
    lambdas -- these fit the tournament only, so unlike Layer 2 (a form
    multiplier derived from the same fitted baseline they don't have) Layer 3
    is genuinely new information: who's unavailable for the actual fixture."""
    if not availability_adjustments:
        return "Layer 3 (availability): no suspensions apply to this fixture."
    lines = ["Layer 3 (availability):"]
    for adj in availability_adjustments:
        share = (
            f"share_att={adj.share_att:.4f}"
            if adj.share_att is not None
            else f"mins_share={adj.mins_share:.4f}"
        )
        lines.append(
            f"  {adj.player} ({adj.team}, {adj.position}, out) "
            f"[{adj.role}]: {share} -> ×{adj.multiplier:.4f} on {adj.applies_to}'s λ"
        )
    return "\n".join(lines)


def scorer_column_lines(
    home_team: str,
    away_team: str,
    home_scorers: list[ScorerPrediction],
    away_scorers: list[ScorerPrediction],
    nu: float,
    top_n: int,
) -> list[str]:
    """Anytime-scorer table for one fixture under one model (scorers.py),
    as unindented lines for :func:`format_prediction_block`'s right column
    beside the top-8 scorelines. Top-n rows per team; shares are tournament
    production shares, and P(anytime) is thinned through the same grid the
    scorelines next to it come from, so the two are exactly consistent."""
    headers = ["player", "share", "E[goals]", "P(anytime)"]
    sections = [(home_team, home_scorers[:top_n]), (away_team, away_scorers[:top_n])]
    table_rows = {
        team: [
            [p.player, _pct(p.share), f"{p.expected_goals:.2f}", _pct(p.p_anytime)]
            for p in preds
        ]
        for team, preds in sections
    }

    all_rows = [r for rows in table_rows.values() for r in rows]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in all_rows)) for c in range(len(headers))
    ]
    widths[0] = max(widths[0], *(len(team) for team, _ in sections))

    def fmt_row(cells: list[str]) -> str:
        return "  ".join(cell.ljust(w) for cell, w in zip(cells, widths)).rstrip()

    lines = [f"Most likely scorer (top {top_n}/team)"]
    for team, _preds in sections:
        lines.append(fmt_row([team, *headers[1:]]))
        lines.append(fmt_row(["-" * w for w in widths]))
        lines += [fmt_row(r) for r in table_rows[team]]
    return lines


@dataclass(frozen=True)
class ComparisonRow:
    """One row of the ``--model all`` comparison table (section 6).

    ``p_home_advance`` is ``None`` for the market row -- it's a static
    reference, not a knockout-advance model.
    """

    label: str
    p_home: float | None
    p_draw: float | None
    p_away: float | None
    p_home_advance: float | None
    note: str = ""


def format_comparison_table(
    home_team: str, away_team: str, rows: list[ComparisonRow], stage: str | None = None
) -> str:
    """Section 6: one comparison table per fixture, columns P(home)/P(draw)/
    P(away)/P(home advance)."""
    adv_header = "P(title)" if stage == "Final" else "P(adv)"
    headers = ["model", f"P({home_team})", "P(Draw)", f"P({away_team})", adv_header]

    def cell(p: float | None) -> str:
        return _pct(p) if p is not None else "n/a"

    table_rows = [
        [row.label, cell(row.p_home), cell(row.p_draw), cell(row.p_away), cell(row.p_home_advance)]
        for row in rows
    ]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in table_rows)) for c in range(len(headers))
    ]

    def fmt_row(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    lines = [
        f"Comparison — {home_team} vs {away_team}:",
        fmt_row(headers),
        fmt_row(["-" * w for w in widths]),
    ]
    lines += [fmt_row(r) for r in table_rows]
    notes = [f"  {row.label}: {row.note}" for row in rows if row.note]
    if notes:
        lines.append("")
        lines += notes
    return "\n".join(lines)


@dataclass(frozen=True)
class SweepRow:
    """One row of the ``sweep`` command's table (section 7): outcome at one form weight w."""

    w: float
    p_home: float
    p_draw: float
    p_away: float
    p_home_advance: float


def format_sweep_table(
    home_team: str, away_team: str, rows: list[SweepRow], stage: str | None = None
) -> str:
    """Section 7 ``sweep``: Model A's W/D/W (+ advance) at each Layer-2 weight
    w in ``form_sweep``, Layer 3 held fixed."""
    adv_header = "P(title)" if stage == "Final" else "P(adv)"
    headers = ["w", f"P({home_team})", "P(Draw)", f"P({away_team})", adv_header]
    table_rows = [
        [f"{r.w:g}", _pct(r.p_home), _pct(r.p_draw), _pct(r.p_away), _pct(r.p_home_advance)]
        for r in rows
    ]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in table_rows)) for c in range(len(headers))
    ]

    def fmt_row(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    lines = [
        f"Model A form-weight sweep — {home_team} vs {away_team} "
        f"(Layer 3 fixed at its configured value):",
        fmt_row(headers),
        fmt_row(["-" * w for w in widths]),
    ]
    lines += [fmt_row(r) for r in table_rows]
    return "\n".join(lines)


def format_score_table(
    home_team: str, away_team: str, result: RealizedResult, scores: list[ModelScore]
) -> str:
    """DOCS_C2.md section 5 ``wc2026 score``: grades every model's
    pre-registered dump against the realized result -- models never run for
    this fixture (no dump on disk) show n/a in both columns."""

    def cell(x: float | None) -> str:
        return f"{x:.4f}" if x is not None else "n/a"

    headers = ["model", "W/D/W log-loss", "scoreline log-loss"]
    table_rows = [
        [MODEL_LABEL[s.model], cell(s.wdw_log_loss), cell(s.scoreline_log_loss)]
        for s in scores
    ]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in table_rows)) for c in range(len(headers))
    ]

    def fmt_row(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    lines = [
        f"Score — {home_team} vs {away_team}, realized "
        f"{result.home_goals}-{result.away_goals} ({result.outcome}):",
        fmt_row(headers),
        fmt_row(["-" * w for w in widths]),
    ]
    lines += [fmt_row(r) for r in table_rows]
    return "\n".join(lines)


def format_ablate_report(
    cutoff: str, n_full: int, n_restricted: int, rows: list[tuple[str, float, float]]
) -> str:
    """Section 7 ``ablate``: Model A refit on 2010+ vs ``cutoff``+, per-quantity delta.

    ``rows`` is ``(label, full_value, restricted_value)``; delta is computed
    here as ``full - restricted``. Small deltas are the expected result --
    the half-life decay already makes pre-cutoff history contribute little.
    """
    headers = ["quantity", "full (2010+)", f"restricted ({cutoff}+)", "Δ"]
    table_rows = [
        [label, f"{full:+.4f}", f"{restricted:+.4f}", f"{full - restricted:+.4f}"]
        for label, full, restricted in rows
    ]
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in table_rows)) for c in range(len(headers))
    ]

    def fmt_row(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    lines = [
        f"Model A ablation: full history (n={n_full} rows) vs restricted to "
        f"{cutoff}+ (n={n_restricted} rows):",
        fmt_row(headers),
        fmt_row(["-" * w for w in widths]),
    ]
    lines += [fmt_row(r) for r in table_rows]
    return "\n".join(lines)
