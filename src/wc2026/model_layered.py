"""Model A layers 2-3 (DOCS.md sections 3.2-3.3).

Layer 2 computes a WC2026 xG "form" multiplier per semifinalist from their 6
played WC2026 matches: how much more (or less) xG a team generated/conceded
than the fitted baseline (section 3.1) would expect from a neutral matchup
against each of its actual opponents. Opponent lookups resolve through
:func:`data.to_historical_name` -- WC2026-file opponents (e.g. Cabo Verde,
Congo DR) can differ from the historical-file spelling the fit's att/def
dicts are keyed by, and missing this at even one lookup would silently
mis-price that opponent's contribution.

Layer 3 computes an availability multiplier from ``availability.json`` +
the FIFA per-player stats file, for suspended players only -- entries under
``injury_watch`` are not confirmed absences, so they are not treated as
ruled out (section 2.4: "the human refreshes this file ... the code just
consumes it").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .config import LayeredConfig
from .data import to_historical_name
from .dixon_coles import DixonColesFit

#: Section 3.2 cross-check tolerance: |Sofascore-sum xG_for - FIFA xG total|
#: / FIFA total, warn (don't fail) above this.
FIFA_XG_CROSS_CHECK_TOLERANCE = 0.15

#: Section 3.3 role split. Any position outside these two sets is unexpected
#: data and should fail loudly rather than silently default to a branch.
DEFENSIVE_POSITIONS = {"Defender", "Goalkeeper"}
ATTACKING_POSITIONS = {"Forward", "Midfielder", "Attacker", "Winger"}


@dataclass(frozen=True)
class FormFactor:
    """Section 3.2 result for one semifinalist."""

    team: str
    f_att_raw: float
    f_def_raw: float
    f_att: float  # clipped to config form_clip
    f_def: float  # clipped to config form_clip
    xg_for_sum: float
    xg_against_sum: float
    fifa_xg_total: float
    cross_check_delta: float  # |xg_for_sum - fifa_xg_total| / fifa_xg_total


def _team_wc2026_matches(team: str, wc2026_matches: pd.DataFrame) -> pd.DataFrame:
    played = wc2026_matches[wc2026_matches["status"] == "Played"]
    return played[(played["home_team"] == team) | (played["away_team"] == team)]


def compute_form_factor(
    team: str,
    wc2026_matches: pd.DataFrame,
    fit: DixonColesFit,
    fifa_team_stats: dict,
    form_clip: tuple[float, float],
) -> FormFactor:
    """DOCS.md section 3.2: F_att/F_def for one semifinalist over its 6 matches.

    ``expected_for``/``expected_against`` are the baseline's neutral,
    90-minute-exposure-scaled expectation against each actual opponent;
    ``fit.att``/``fit.deff`` are keyed by historical-file team names, so
    every opponent lookup goes through :func:`to_historical_name`.
    """
    rows = _team_wc2026_matches(team, wc2026_matches)
    if rows.empty:
        raise ValueError(f"no played WC2026 matches found for {team!r}")

    att_t = fit.att[team]
    def_t = fit.deff[team]

    expected_for = 0.0
    expected_against = 0.0
    xg_for_sum = 0.0
    xg_against_sum = 0.0

    for _, row in rows.iterrows():
        is_home = bool(row["home_team"] == team)
        opponent = row["away_team"] if is_home else row["home_team"]
        opp_hist = to_historical_name(opponent)
        exposure = float(row["exposure"])

        att_opp = fit.att[opp_hist]
        def_opp = fit.deff[opp_hist]

        expected_for += exposure * math.exp(fit.c + att_t - def_opp)
        expected_against += exposure * math.exp(fit.c + att_opp - def_t)

        if is_home:
            xg_for_sum += float(row["home_xg"])
            xg_against_sum += float(row["away_xg"])
        else:
            xg_for_sum += float(row["away_xg"])
            xg_against_sum += float(row["home_xg"])

    f_att_raw = xg_for_sum / expected_for
    f_def_raw = xg_against_sum / expected_against
    lo, hi = form_clip
    f_att = min(max(f_att_raw, lo), hi)
    f_def = min(max(f_def_raw, lo), hi)

    fifa_total = float(fifa_team_stats[team]["attack"]["xG"])
    cross_check_delta = abs(xg_for_sum - fifa_total) / fifa_total

    return FormFactor(
        team=team,
        f_att_raw=f_att_raw,
        f_def_raw=f_def_raw,
        f_att=f_att,
        f_def=f_def,
        xg_for_sum=xg_for_sum,
        xg_against_sum=xg_against_sum,
        fifa_xg_total=fifa_total,
        cross_check_delta=cross_check_delta,
    )


def layer2_cross_check_warnings(factors: list[FormFactor]) -> list[str]:
    """Section 3.2: warn (don't crash) if a team's cross-check delta exceeds 15%."""
    return [
        f"{f.team}: Sofascore-sum vs FIFA-total xG delta "
        f"{f.cross_check_delta:.1%} exceeds {FIFA_XG_CROSS_CHECK_TOLERANCE:.0%}"
        for f in factors
        if f.cross_check_delta > FIFA_XG_CROSS_CHECK_TOLERANCE
    ]


def apply_layer2(
    lam_home: float,
    lam_away: float,
    home_factor: FormFactor,
    away_factor: FormFactor,
    w: float,
) -> tuple[float, float]:
    """DOCS.md section 3.2 application: lam_A *= F_att(A)^w * F_def(B)^w."""
    lam_home2 = lam_home * (home_factor.f_att**w) * (away_factor.f_def**w)
    lam_away2 = lam_away * (away_factor.f_att**w) * (home_factor.f_def**w)
    return lam_home2, lam_away2


@dataclass(frozen=True)
class AvailabilityAdjustment:
    """Section 3.3 result for one suspended/ruled-out player."""

    player: str
    team: str
    opponent: str
    position: str
    role: str  # "attacker/midfielder" or "defender/goalkeeper"
    share_att: float | None
    mins_share: float | None
    multiplier: float
    applies_to: str  # team whose lambda the multiplier is applied to


def _team_attack_totals(fifa_team_stats: dict, team: str) -> tuple[float, float, float]:
    attack = fifa_team_stats[team]["attack"]
    return float(attack["Goals"]), float(attack["Assists"]), float(attack["xG"])


def _team_total_minutes(fifa_player_stats: dict, team: str) -> float:
    return sum(
        float(v["stats"]["Minutes Played"])
        for v in fifa_player_stats.values()
        if v["team"] == team
    )


def compute_availability_adjustment(
    team: str,
    opponent: str,
    player: str,
    position: str,
    fifa_player_stats: dict,
    fifa_team_stats: dict,
    replacement_discount: float,
) -> AvailabilityAdjustment:
    """DOCS.md section 3.3 multiplier for one suspended/ruled-out player p of team."""
    key = f"{team}:{player}"
    if key not in fifa_player_stats:
        raise ValueError(f"availability.json references unknown player {key!r}")
    p_stats = fifa_player_stats[key]["stats"]

    r = replacement_discount

    if position in DEFENSIVE_POSITIONS:
        role = "defender/goalkeeper"
        total_minutes = _team_total_minutes(fifa_player_stats, team)
        mins_p = float(p_stats["Minutes Played"])
        mins_share = mins_p / total_minutes
        multiplier = 1.0 + mins_share * (1.0 - r) * 0.5
        return AvailabilityAdjustment(
            player=player,
            team=team,
            opponent=opponent,
            position=position,
            role=role,
            share_att=None,
            mins_share=mins_share,
            multiplier=multiplier,
            applies_to=opponent,
        )

    if position in ATTACKING_POSITIONS:
        role = "attacker/midfielder"
        g_t, a_t, xg_t = _team_attack_totals(fifa_team_stats, team)
        g_p = float(p_stats["Goals"])
        a_p = float(p_stats["Assists"])
        xg_p = p_stats.get("xG")
        share_att = 0.5 * (g_p + a_p) / (g_t + a_t)
        if xg_p is not None:
            share_att += 0.5 * (float(xg_p) / xg_t)
        multiplier = 1.0 - share_att * (1.0 - r)
        return AvailabilityAdjustment(
            player=player,
            team=team,
            opponent=opponent,
            position=position,
            role=role,
            share_att=share_att,
            mins_share=None,
            multiplier=multiplier,
            applies_to=team,
        )

    raise ValueError(f"unrecognized position {position!r} for {key!r}")


def is_out_for_fixture(entry: dict, team: str, opponent: str) -> bool:
    """True if this availability.json suspension entry rules a ``team`` player
    out of the fixture against ``opponent``. Shared with the scorer layer
    (scorers.py) so both exclude exactly the same players."""
    if entry["team"] != team:
        return False
    return any(opponent in out for out in entry["out_for"])


def apply_layer3(
    home_team: str,
    away_team: str,
    availability: dict,
    fifa_player_stats: dict,
    fifa_team_stats: dict,
    cfg: LayeredConfig,
) -> tuple[float, float, list[AvailabilityAdjustment]]:
    """DOCS.md section 3.3: fold every suspension applicable to this fixture
    into a pair of lambda multipliers. ``injury_watch`` entries are excluded
    (not confirmed absences)."""
    mult_home = 1.0
    mult_away = 1.0
    adjustments: list[AvailabilityAdjustment] = []

    for entry in availability.get("suspensions", []):
        for team, opponent in ((home_team, away_team), (away_team, home_team)):
            if not is_out_for_fixture(entry, team, opponent):
                continue
            adj = compute_availability_adjustment(
                team,
                opponent,
                entry["player"],
                entry["position"],
                fifa_player_stats,
                fifa_team_stats,
                cfg.replacement_discount,
            )
            adjustments.append(adj)
            if adj.applies_to == home_team:
                mult_home *= adj.multiplier
            else:
                mult_away *= adj.multiplier

    return mult_home, mult_away, adjustments
