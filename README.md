# wc2026-prediction

Five side-by-side models predicting the knockout matches between the 2026 World Cup
semifinalists (France, Spain, England, Argentina): 90-minute win/draw/lose
probabilities, full scoreline grids, goalscorer probabilities per
player, and advance-to-next-round probabilities (extra time + penalties).
Predictions are pre-registered, dumped to JSON before kickoff, then graded
against the realized result.

## Fixtures

| Code      | Match                           | Kickoff (UTC)    | Result |
| --------- | ------------------------------- | ---------------- | ------ |
| `FRA-ESP` | Semifinal, France vs Spain      | 2026-07-14 19:00 | 0–2    |
| `ENG-ARG` | Semifinal, England vs Argentina | 2026-07-15 19:00 | 1–2    |
| `ESP-ARG` | Final, Spain vs Argentina       | 2026-07-19 19:00 | —      |

## Models

| Key  | Label            | Training data                            | Estimator                                                             |
| ---- | ---------------- | ---------------------------------------- | --------------------------------------------------------------------- |
| `b`  | B/pure-xg        | WC2026 played matches only, xG target    | Ridge Poisson                                                         |
| `c`  | C/pure-goals     | WC2026 played matches only, goals target | Ridge Poisson                                                         |
| `b2` | B2/pure-xg-v2    | WC2026 only, xG target                   | Hierarchical (confederation-pooled) Poisson + uncertainty propagation |
| `c2` | C2/pure-goals-v2 | WC2026 only, goals target                | Same as B2                                                            |

## Outcome layer

From (λ_home, λ_away): score grid to 10 goals with the Dixon-Coles τ correction
(ρ=0 for pure models), renormalized after a ≥0.999 mass assertion → W/D/W +
top-8 scorelines. Advance probability replays the grid at extra-time rates
(λ×⅓) and settles remaining draws with a penalty shootout tilted by all-time
shootout records, capped at ±0.07 around 50/50.

## Scorer layer

Each team's grid-marginal goal
count is thinned into players by production share
`s_p = (ν·xG_p + (1−ν)·goals_p) / Σ_team` (ν=0.65, leaning xG since goals are
the noisier small-sample signal), giving `P(p scores) = 1 − Σ_k P_T(k)·(1−s_p)^k`
and `E[goals_p] = s_p·E[goals_T]`. Suspended players are
excluded and shares renormalized. Top-5/team renders beside the scorelines;
full lists and settings used land in the JSON dumps under `"scorers"`.

## Layout

```
data/                          # read-only inputs (validated, fail-loud loaders)
  wc2026_matches.csv           #   all WC2026 matches: goals, xG, minutes, status
  historical_results_2010plus.csv  # internationals 2010+
  fifa_team_stats_semifinalists.*  # FIFA tournament team stats (form cross-check, availability sizing)
  fifa_player_stats_semifinalists.*# FIFA per-player stats (availability impact)
  availability.json            #   suspensions / card watch
  confederations.json          #   team → confederation (B2/C2 pooling)
  model_config.json            #   every knob + market reference probabilities
semifinal_data/                # post-semifinal data
src/wc2026/                    # the package (CLI: `wc2026`)
outputs/                       # params cache, CV caches, pre-registered prediction dumps, score reports
tests/                         # pytest suite incl. golden stdout regression
```

## Usage

Requires Python ≥3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

uv run wc2026 fit --model all            # fit + diagnostics (A caches params; --refit to ignore)
uv run wc2026 cv --model both            # 10-fold CV for b2/c2 — REQUIRED once before predicting them
uv run wc2026 predict --match ESP-ARG --model all   # blocks + comparison table; dumps JSON per model
uv run wc2026 sweep                      # Model A W/D/W across form weights w ∈ {0, 0.3, 0.5}
uv run wc2026 ablate                     # Model A refit on 2016+ vs full history, param deltas
uv run wc2026 score --match ENG-ARG --result 1-2    # grade the pre-registered dumps (90' score)

uv run pytest
```
