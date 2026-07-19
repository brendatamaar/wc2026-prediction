"""Loaders + validation for the read-only inputs in ``data/`` (DOCS.md section 2).

Both loaders fail loudly (raise :class:`DataValidationError`) when the file
does not match the documented schema. The two sources must NEVER be
concatenated: Model A fits on the historical file alone (it already contains
WC2026), Models B/C fit on the WC2026 file's Played rows alone.

The two files spell 7 of the 48 WC2026 teams differently (FIFA vs. martj42
naming). :data:`TEAM_ALIASES` and :func:`to_historical_name` are the single
source of truth for that mapping -- every wc2026<->historical boundary
(the exposure join below, and Layer 2's opponent lookups in
``model_layered.py``) must resolve through it rather than comparing names
directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SEMIFINALISTS: tuple[str, ...] = ("France", "Spain", "England", "Argentina")

#: WC2026-file spelling -> historical-file spelling, for the 7 teams that
#: differ between the FIFA-sourced and martj42-sourced files (NOTES.md).
TEAM_ALIASES: dict[str, str] = {
    "Cabo Verde": "Cape Verde",
    "Czechia": "Czech Republic",
    "Congo DR": "DR Congo",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Türkiye": "Turkey",
    "USA": "United States",
}

#: DOCS.md section-2.2 exposure join requires >=20 historical matches per
#: WC2026 team to be a meaningful join target; enforced by
#: :func:`validate_team_coverage`.
MIN_HISTORICAL_MATCHES = 20

#: DOCS_C2.md section 1.1: the six confederations every WC2026 team must map
#: to in ``confederations.json``.
ALLOWED_CONFEDERATIONS: frozenset[str] = frozenset(
    {"UEFA", "CONMEBOL", "CONCACAF", "CAF", "AFC", "OFC"}
)


def to_historical_name(team: str) -> str:
    """Resolve a WC2026-file team name to its historical-file spelling."""
    return TEAM_ALIASES.get(team, team)

WC2026_COLUMNS = [
    "match_id", "date", "stage", "home_team", "away_team",
    "home_score", "away_score", "home_xg", "away_xg",
    "result_type", "nominal_minutes", "status",
]

HISTORICAL_COLUMNS = [
    "date", "home_team", "away_team", "home_score", "away_score",
    "tournament", "city", "country", "neutral",
]


class DataValidationError(ValueError):
    """A data file failed its load-time schema/content validation."""


def _require_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing column(s) {missing}")


def load_wc2026_matches(path: str | Path) -> pd.DataFrame:
    """Load ``wc2026_matches.csv`` (section 2.1) and validate it.

    Checks (fail loudly): exactly 102 Played + 2 Scheduled rows (post-semifinal:
    third place and final remain Scheduled); every Played row has both xG
    values; Played nominal_minutes in {90, 120}. Scheduled rows are fixtures
    and have blank scores/xG/minutes by design. Adds an ``exposure`` column =
    nominal_minutes / 90 (used everywhere as Poisson exposure; an AET match
    counts 4/3).
    """
    df = pd.read_csv(path)
    _require_columns(df, WC2026_COLUMNS, "wc2026_matches")

    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")

    played = df[df["status"] == "Played"]
    scheduled = df[df["status"] == "Scheduled"]
    if len(played) != 102 or len(scheduled) != 2:
        raise DataValidationError(
            f"wc2026_matches: expected exactly 102 Played + 2 Scheduled rows, "
            f"got {len(played)} Played + {len(scheduled)} Scheduled "
            f"(total {len(df)})"
        )

    missing_xg = played[played["home_xg"].isna() | played["away_xg"].isna()]
    if not missing_xg.empty:
        raise DataValidationError(
            f"wc2026_matches: {len(missing_xg)} Played row(s) missing xG, "
            f"match_id(s) {missing_xg['match_id'].tolist()}"
        )

    bad_minutes = played[~played["nominal_minutes"].isin([90, 120])]
    if not bad_minutes.empty:
        raise DataValidationError(
            f"wc2026_matches: nominal_minutes must be 90 or 120 on Played rows, "
            f"offending match_id(s) {bad_minutes['match_id'].tolist()}"
        )

    df["exposure"] = df["nominal_minutes"] / 90.0
    return df


def load_historical_results(path: str | Path) -> pd.DataFrame:
    """Load ``historical_results_2010plus.csv`` (section 2.2) and validate it.

    Checks (fail loudly): martj42 schema columns present; no missing scores or
    dates; the file contains exactly 102 WC2026 rows (tournament ==
    "FIFA World Cup" in 2026, post-semifinal) and each semifinalist appears in
    exactly 7 of them. ``neutral`` ends up as bool -- pandas' CSV parser already infers
    "TRUE"/"FALSE" text as native bool, so this only does string parsing if
    a future data refresh ever lands as plain strings instead. The
    extra-time exposure join against wc2026_matches is provided separately by
    :func:`join_exposure` (Model A machinery, dixon_coles.py's caller).
    """
    df = pd.read_csv(path)
    _require_columns(df, HISTORICAL_COLUMNS, "historical_results")

    if df["home_score"].isna().any() or df["away_score"].isna().any():
        n_bad = int((df["home_score"].isna() | df["away_score"].isna()).sum())
        raise DataValidationError(
            f"historical_results: {n_bad} row(s) with missing score(s)"
        )

    if df["neutral"].dtype != bool:
        bad_neutral = ~df["neutral"].isin(["TRUE", "FALSE"])
        if bad_neutral.any():
            raise DataValidationError(
                f"historical_results: {int(bad_neutral.sum())} row(s) with a "
                f"'neutral' value other than TRUE/FALSE"
            )
        df["neutral"] = df["neutral"] == "TRUE"

    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")

    wc2026 = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)]
    if len(wc2026) != 102:
        raise DataValidationError(
            f"historical_results: expected exactly 102 WC2026 rows, got {len(wc2026)}"
        )
    for team in SEMIFINALISTS:
        n = int(((wc2026["home_team"] == team) | (wc2026["away_team"] == team)).sum())
        if n != 7:
            raise DataValidationError(
                f"historical_results: semifinalist {team} appears in {n} WC2026 "
                f"rows, expected exactly 7"
            )

    return df


def validate_team_coverage(
    wc2026_matches: pd.DataFrame, historical: pd.DataFrame
) -> None:
    """Fail loudly unless every WC2026 team resolves to a well-populated team.

    Requirement: all 48 WC2026 team names must resolve (via
    :func:`to_historical_name`) to a historical team with at least
    :data:`MIN_HISTORICAL_MATCHES` matches since 2010 -- otherwise Model A
    would be fitting that team's att/def off too little data to trust.
    """
    wc_teams = sorted(set(wc2026_matches["home_team"]) | set(wc2026_matches["away_team"]))
    if len(wc_teams) != 48:
        raise DataValidationError(
            f"wc2026_matches: expected exactly 48 distinct teams, found {len(wc_teams)}"
        )

    counts = pd.concat([historical["home_team"], historical["away_team"]]).value_counts()
    shortfall = []
    for team in wc_teams:
        hist_name = to_historical_name(team)
        n = int(counts.get(hist_name, 0))
        if n < MIN_HISTORICAL_MATCHES:
            shortfall.append(f"{team} -> {hist_name}: {n} matches")
    if shortfall:
        raise DataValidationError(
            f"teams with fewer than {MIN_HISTORICAL_MATCHES} historical matches "
            f"since 2010: " + "; ".join(shortfall)
        )


def load_confederations(path: str | Path) -> dict[str, str]:
    """Load ``confederations.json`` (DOCS_C2.md section 1.1): team -> confederation.

    ``_meta`` is dropped; validation that every WC2026 team resolves to one of
    the six confederations is :func:`validate_confederation_coverage`, run at
    load time by the C2/B2 predict path (fail loudly, per DOCS_C2.md section 1.1).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(raw["teams"])


def validate_confederation_coverage(
    wc2026_matches: pd.DataFrame, confederations: dict[str, str]
) -> None:
    """Fail loudly unless every wc2026_matches.csv team maps to one of
    :data:`ALLOWED_CONFEDERATIONS` (DOCS_C2.md section 1.1)."""
    wc_teams = sorted(set(wc2026_matches["home_team"]) | set(wc2026_matches["away_team"]))

    missing = [t for t in wc_teams if t not in confederations]
    if missing:
        raise DataValidationError(
            f"confederations.json: no confederation mapping for team(s) {missing}"
        )

    bad = {
        t: confederations[t] for t in wc_teams if confederations[t] not in ALLOWED_CONFEDERATIONS
    }
    if bad:
        raise DataValidationError(
            f"confederations.json: unrecognized confederation value(s) {bad}"
        )


def load_fifa_team_stats(path: str | Path) -> dict:
    """Load ``fifa_team_stats_semifinalists.json`` (section 2.3).

    Reference/cross-check data only (Layer 2's xG-total sanity check) -- no
    team aggregate from this file enters any lambda directly. Returns the
    raw per-team dicts, keyed by team name, with ``_metadata`` dropped.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {team: stats for team, stats in raw.items() if team != "_metadata"}


def load_fifa_player_stats(path: str | Path) -> dict:
    """Load ``fifa_player_stats_semifinalists.json`` (section 2.3).

    Feeds Layer 3 shares only. Returns the raw ``"Team:Player Name"`` -> {
    "team", "name", "stats"} dicts, with ``_metadata`` dropped.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: entry for key, entry in raw.items() if key != "_metadata"}


#: Goal-event ``type`` values :func:`load_semifinal_goal_events` credits to
#: the scorer's production. Anything else (e.g. a future ``own_goal``) is
#: unexpected data and fails loudly rather than silently mis-crediting.
CREDITED_GOAL_TYPES: frozenset[str | None] = frozenset({None, "penalty"})


def load_semifinal_goal_events(path: str | Path, fifa_player_stats: dict) -> dict[str, int]:
    """Per-player semifinal goal counts, keyed ``"Team:Player"`` like the
    FIFA player-stats file.

    The FIFA-schema player file (section 2.3) predates the semifinals
    (``_metadata.updated`` 2026-07-13), so the supplementary Sofascore/ESPN
    file in ``semifinal_data/`` is the only per-player record of semifinal
    scoring. Only its ``goals`` events are consumed -- scorer attribution is
    reliable there, while per-player semifinal xG/minutes exist in no
    source. Fail-loud checks: every scorer must resolve to an existing
    ``"Team:Player"`` key of ``fifa_player_stats`` (Sofascore vs FIFA name
    drift would otherwise silently drop a goal), and only
    :data:`CREDITED_GOAL_TYPES` are accepted.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for match_key, match in raw.items():
        if match_key == "_metadata":
            continue
        for event in match["goals"]:
            goal_type = event.get("type")
            if goal_type not in CREDITED_GOAL_TYPES:
                raise DataValidationError(
                    f"semifinal goal events: unhandled goal type {goal_type!r} "
                    f"in {match_key} ({event['team']}: {event['player']})"
                )
            key = f"{event['team']}:{event['player']}"
            if key not in fifa_player_stats:
                raise DataValidationError(
                    f"semifinal goal events: scorer {key!r} in {match_key} has no "
                    f"matching entry in the FIFA player-stats file"
                )
            counts[key] = counts.get(key, 0) + 1
    return counts


def join_exposure(
    historical: pd.DataFrame, wc2026_matches: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Attach a per-row ``exposure`` column to the historical results.

    DOCS.md section 2.2: the historical file does not flag extra time. For
    rows joinable to wc2026_matches.csv (same team pair, within date +/-1 day)
    use its ``nominal_minutes``-derived exposure; every other historical row
    is assumed to be 90' (exposure 1.0). Home/away order matches between the
    two files for 97 of the 100 WC2026 rows; 3 are flipped (verified against
    the real data -- NOTES.md), so the join checks both orders. Exposure
    itself doesn't depend on which side is "home", so this is safe either
    way. Returns ``(historical_with_exposure, n_joined)`` -- the caller
    logs/prints ``n_joined`` (expect 100). Raises if any join is ambiguous
    (more than one historical row matches a single WC2026 fixture).
    """
    hist = historical.copy()
    hist["exposure"] = 1.0

    played = wc2026_matches[wc2026_matches["status"] == "Played"]
    hist_home_norm = hist["home_team"].map(to_historical_name)
    hist_away_norm = hist["away_team"].map(to_historical_name)

    n_joined = 0
    for _, wc_row in played.iterrows():
        home_norm = to_historical_name(wc_row["home_team"])
        away_norm = to_historical_name(wc_row["away_team"])
        date_delta = (hist["date"] - wc_row["date"]).abs()
        same_order = (hist_home_norm == home_norm) & (hist_away_norm == away_norm)
        swapped_order = (hist_home_norm == away_norm) & (hist_away_norm == home_norm)
        mask = (same_order | swapped_order) & (date_delta <= pd.Timedelta(days=1))
        matched = hist.index[mask]
        if len(matched) > 1:
            raise DataValidationError(
                f"ambiguous exposure join for {wc_row['home_team']} vs "
                f"{wc_row['away_team']} on {wc_row['date'].date()}: "
                f"{len(matched)} historical rows matched"
            )
        if len(matched) == 1:
            hist.loc[matched, "exposure"] = wc_row["exposure"]
            n_joined += 1

    return hist, n_joined
