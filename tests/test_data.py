"""Section-8 test 5: the section-2.1 and 2.2 load-time validations.

Also covers the Phase-2 additions the exposure join and coverage assertion
need: the team-name alias map, ``validate_team_coverage``, and
``join_exposure``.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from wc2026.data import (
    TEAM_ALIASES,
    DataValidationError,
    join_exposure,
    load_confederations,
    load_fifa_player_stats,
    load_historical_results,
    load_semifinal_goal_events,
    load_wc2026_matches,
    to_historical_name,
    validate_confederation_coverage,
    validate_team_coverage,
)

# --- section 2.1: wc2026_matches.csv --------------------------------------


def test_wc2026_real_file_loads(data_dir: Path) -> None:
    df = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    assert len(df) == 104
    assert (df["status"] == "Played").sum() == 102
    assert (df["status"] == "Scheduled").sum() == 2
    played = df[df["status"] == "Played"]
    # AET matches carry exposure 4/3, regular matches exactly 1.
    assert set(played["exposure"].round(6)) == {1.0, round(120 / 90, 6)}


def _tamper_wc2026(data_dir: Path, tmp_path: Path, mutate) -> Path:
    df = pd.read_csv(data_dir / "wc2026_matches.csv")
    mutate(df)
    out = tmp_path / "wc2026_matches.csv"
    df.to_csv(out, index=False)
    return out


def test_wc2026_rejects_wrong_status_counts(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> None:
        df.loc[df["match_id"] == 100, "status"] = "Scheduled"

    with pytest.raises(DataValidationError, match="102 Played"):
        load_wc2026_matches(_tamper_wc2026(data_dir, tmp_path, mutate))


def test_wc2026_rejects_played_row_without_xg(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> None:
        df.loc[df["match_id"] == 50, "home_xg"] = None

    with pytest.raises(DataValidationError, match="missing xG"):
        load_wc2026_matches(_tamper_wc2026(data_dir, tmp_path, mutate))


def test_wc2026_rejects_bad_nominal_minutes(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> None:
        df.loc[df["match_id"] == 50, "nominal_minutes"] = 45

    with pytest.raises(DataValidationError, match="nominal_minutes"):
        load_wc2026_matches(_tamper_wc2026(data_dir, tmp_path, mutate))


def test_wc2026_rejects_missing_column(data_dir: Path, tmp_path: Path) -> None:
    df = pd.read_csv(data_dir / "wc2026_matches.csv").drop(columns=["nominal_minutes"])
    out = tmp_path / "wc2026_matches.csv"
    df.to_csv(out, index=False)
    with pytest.raises(DataValidationError, match="missing column"):
        load_wc2026_matches(out)


# --- section 2.2: historical_results_2010plus.csv --------------------------


def test_historical_real_file_loads(data_dir: Path) -> None:
    df = load_historical_results(data_dir / "historical_results_2010plus.csv")
    assert len(df) == 15_919
    assert df["neutral"].dtype == bool
    wc2026 = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)]
    assert len(wc2026) == 102


def _tamper_historical(data_dir: Path, tmp_path: Path, mutate) -> Path:
    df = pd.read_csv(data_dir / "historical_results_2010plus.csv")
    df = mutate(df)
    out = tmp_path / "historical.csv"
    df.to_csv(out, index=False)
    return out


def test_historical_rejects_missing_column(data_dir: Path, tmp_path: Path) -> None:
    path = _tamper_historical(
        data_dir, tmp_path, lambda df: df.drop(columns=["neutral"])
    )
    with pytest.raises(DataValidationError, match="missing column"):
        load_historical_results(path)


def test_historical_rejects_missing_scores(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[0, "home_score"] = None
        return df

    with pytest.raises(DataValidationError, match="missing score"):
        load_historical_results(_tamper_historical(data_dir, tmp_path, mutate))


def test_historical_rejects_dropped_wc2026_row(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        drop = df[
            (df["tournament"] == "FIFA World Cup")
            & (df["date"] >= "2026-01-01")
            & ((df["home_team"] == "France") | (df["away_team"] == "France"))
        ].index[:1]
        return df.drop(index=drop)

    with pytest.raises(DataValidationError, match="102 WC2026"):
        load_historical_results(_tamper_historical(data_dir, tmp_path, mutate))


def test_historical_rejects_wrong_semifinalist_count(
    data_dir: Path, tmp_path: Path
) -> None:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        # Keep the WC2026 row count at 100 but rename one France appearance,
        # so only the per-semifinalist check can catch it.
        idx = df[
            (df["tournament"] == "FIFA World Cup")
            & (df["date"] >= "2026-01-01")
            & (df["home_team"] == "France")
        ].index[:1]
        df.loc[idx, "home_team"] = "Atlantis"
        return df

    with pytest.raises(DataValidationError, match="France appears in"):
        load_historical_results(_tamper_historical(data_dir, tmp_path, mutate))


def test_historical_rejects_bad_neutral_value(data_dir: Path, tmp_path: Path) -> None:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        # astype(object) first: pandas' CSV parser already infers this column
        # as bool, which rejects a string assignment via .loc outright.
        df["neutral"] = df["neutral"].astype(object)
        df.loc[0, "neutral"] = "yes"
        return df

    with pytest.raises(DataValidationError, match="neutral"):
        load_historical_results(_tamper_historical(data_dir, tmp_path, mutate))


# --- team-name aliasing (wc2026<->historical boundary) ---------------------


@pytest.mark.parametrize(
    ("wc2026_name", "historical_name"),
    [
        ("Cabo Verde", "Cape Verde"),
        ("Czechia", "Czech Republic"),
        ("Congo DR", "DR Congo"),
        ("IR Iran", "Iran"),
        ("Côte d'Ivoire", "Ivory Coast"),
        ("Türkiye", "Turkey"),
        ("USA", "United States"),
    ],
)
def test_to_historical_name_resolves_known_aliases(
    wc2026_name: str, historical_name: str
) -> None:
    assert to_historical_name(wc2026_name) == historical_name
    assert TEAM_ALIASES[wc2026_name] == historical_name


@pytest.mark.parametrize("team", ["France", "Spain", "England", "Argentina", "Brazil"])
def test_to_historical_name_is_identity_when_unaliased(team: str) -> None:
    assert to_historical_name(team) == team


# --- validate_team_coverage -------------------------------------------------


def test_validate_team_coverage_passes_on_real_data(data_dir: Path) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")
    validate_team_coverage(wc2026, historical)  # must not raise


def test_validate_team_coverage_rejects_sparse_team(
    data_dir: Path, tmp_path: Path
) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")
    # Drop all but 5 of France's historical rows.
    france_rows = historical.index[
        (historical["home_team"] == "France") | (historical["away_team"] == "France")
    ]
    sparse = historical.drop(index=france_rows[5:])

    with pytest.raises(DataValidationError, match="France"):
        validate_team_coverage(wc2026, sparse)


# --- join_exposure -----------------------------------------------------------


def test_join_exposure_joins_all_102_wc2026_rows(data_dir: Path) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")

    joined, n_joined = join_exposure(historical, wc2026)
    assert n_joined == 102

    # match_id 100 (Argentina vs Switzerland, AET, 120') must carry exposure 4/3.
    # (Argentina also played Switzerland at WC2014 -- also AET -- so scope to 2026.)
    aet_row = joined[
        (joined["home_team"] == "Argentina")
        & (joined["away_team"] == "Switzerland")
        & (joined["date"] >= "2026-01-01")
    ]
    assert len(aet_row) == 1
    assert aet_row["exposure"].iloc[0] == pytest.approx(120 / 90)

    # A pre-tournament historical row keeps the default 90' exposure.
    pre_tournament = joined[joined["date"] == pd.Timestamp("2010-01-02")]
    assert (pre_tournament["exposure"] == 1.0).all()


def test_join_exposure_joins_host_nation_swapped_order_rows(data_dir: Path) -> None:
    # The 3 host-nation group games (Mexico City, Vancouver, Inglewood) list
    # the host as home in the historical (martj42) file but as away in
    # wc2026_matches.csv -- neutral=False, host-as-home is the martj42
    # convention, not data corruption (NOTES.md Phase 2). The order-agnostic
    # join must still match them, and their historical rows must carry
    # neutral=False (home_adv=1 in the Model A fit).
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")

    joined, n_joined = join_exposure(historical, wc2026)
    assert n_joined == 102

    host_games = [
        ("Mexico", "Czech Republic", "2026-06-24"),
        ("Canada", "Switzerland", "2026-06-24"),
        ("United States", "Turkey", "2026-06-25"),
    ]
    for home, away, date in host_games:
        row = joined[
            (joined["home_team"] == home)
            & (joined["away_team"] == away)
            & (joined["date"] == pd.Timestamp(date))
        ]
        assert len(row) == 1, f"{home} vs {away} on {date} not found"
        assert row["exposure"].iloc[0] == pytest.approx(1.0)
        assert row["neutral"].iloc[0] == False  # noqa: E712 -- home_adv = 1


# --- confederations.json (DOCS_C2.md section 1.1) --------------------------


def test_load_confederations_real_file(data_dir: Path) -> None:
    confederations = load_confederations(data_dir / "confederations.json")
    assert len(confederations) == 48
    assert confederations["France"] == "UEFA"
    assert confederations["Argentina"] == "CONMEBOL"
    assert "_meta" not in confederations


def test_validate_confederation_coverage_passes_on_real_data(data_dir: Path) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")
    validate_confederation_coverage(wc2026, confederations)  # must not raise


def test_validate_confederation_coverage_rejects_missing_team(data_dir: Path) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")
    del confederations["France"]
    with pytest.raises(DataValidationError, match="France"):
        validate_confederation_coverage(wc2026, confederations)


def test_validate_confederation_coverage_rejects_unrecognized_value(
    data_dir: Path,
) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    confederations = load_confederations(data_dir / "confederations.json")
    confederations["France"] = "EUFA"  # typo'd confederation
    with pytest.raises(DataValidationError, match="France"):
        validate_confederation_coverage(wc2026, confederations)


# --- join_exposure -----------------------------------------------------------


def test_join_exposure_rejects_ambiguous_match(data_dir: Path, tmp_path: Path) -> None:
    wc2026 = load_wc2026_matches(data_dir / "wc2026_matches.csv")
    historical = load_historical_results(data_dir / "historical_results_2010plus.csv")

    # Duplicate the backfilled Mexico vs South Africa row (WC2026 match_id 1)
    # so two historical rows match the same WC2026 fixture's join criteria.
    opener = historical[
        (historical["home_team"] == "Mexico")
        & (historical["away_team"] == "South Africa")
        & (historical["date"] == pd.Timestamp("2026-06-11"))
    ]
    assert len(opener) == 1
    duplicate = pd.concat([historical, opener], ignore_index=True)

    with pytest.raises(DataValidationError, match="ambiguous"):
        join_exposure(duplicate, wc2026)


# --- load_semifinal_goal_events ---------------------------------------------


def test_semifinal_goal_events_real_file(data_dir: Path) -> None:
    players = load_fifa_player_stats(data_dir / "fifa_player_stats_semifinalists.json")
    counts = load_semifinal_goal_events(
        data_dir.parent / "semifinal_data" / "semifinal_player_stats_update.json", players
    )
    assert counts == {
        "Spain:Mikel Oyarzabal": 1,
        "Spain:Pedro Porro": 1,
        "England:Anthony Gordon": 1,
        "Argentina:Enzo Fernandez": 1,
        "Argentina:Lautaro Martinez": 1,
    }


def _write_events(tmp_path: Path, events: list[dict]) -> Path:
    path = tmp_path / "events.json"
    path.write_text(
        json.dumps({"_metadata": {}, "X-Y_2026-07-14": {"goals": events}}),
        encoding="utf-8",
    )
    return path


def test_semifinal_goal_events_rejects_unknown_scorer(tmp_path: Path) -> None:
    players = {"Spain:Pedro Porro": {"team": "Spain", "name": "Pedro Porro", "stats": {}}}
    path = _write_events(tmp_path, [{"player": "Pedro Poro", "team": "Spain"}])
    with pytest.raises(DataValidationError, match="Pedro Poro"):
        load_semifinal_goal_events(path, players)


def test_semifinal_goal_events_rejects_unhandled_goal_type(tmp_path: Path) -> None:
    players = {"Spain:Pedro Porro": {"team": "Spain", "name": "Pedro Porro", "stats": {}}}
    path = _write_events(
        tmp_path, [{"player": "Pedro Porro", "team": "Spain", "type": "own_goal"}]
    )
    with pytest.raises(DataValidationError, match="own_goal"):
        load_semifinal_goal_events(path, players)


def test_semifinal_goal_events_credits_penalties_and_accumulates(tmp_path: Path) -> None:
    players = {"Spain:Pedro Porro": {"team": "Spain", "name": "Pedro Porro", "stats": {}}}
    path = _write_events(
        tmp_path,
        [
            {"player": "Pedro Porro", "team": "Spain", "type": "penalty"},
            {"player": "Pedro Porro", "team": "Spain"},
        ],
    )
    assert load_semifinal_goal_events(path, players) == {"Spain:Pedro Porro": 2}
