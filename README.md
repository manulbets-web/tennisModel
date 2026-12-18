# tennisModel

Tennis markets on Kalshi and Novig: where are they mispriced, and can a
point-level Markov model (serve hold → games → sets → match, reusing the
DartsModel engine) price match winners, game handicaps and total games better
than the exchanges do?

## Status: parked on 18 December 2026

The question was whether a point-level model can price tennis set and game markets better than
Kalshi and Novig do. The answer, on 2026 data, is no, and the project stops here rather than
being tuned further. Nothing runs on a schedule.

What was found (details in [docs/MODEL.md](docs/MODEL.md), sections 7 to 9):

* **Against results** (78,000 matches priced off the Pinnacle close): the model is calibrated
  to within a point or two in most markets.
* **Against Kalshi** (4,180 tour-level matches, 17,756 quoted markets): Kalshi's prices are
  slightly better than the model's, and taking quotes on the model's disagreements lost about 5%.
* **Against Novig** (2,943 matches, 88,942 pre-match trades, $6.9 million staked): takers
  returned +0.1% (95% CI -2.7 to +2.6), so the prices are fair to both sides, makers included,
  and following the model's disagreements did not pay.
* The model's one consistent disagreement with both markets (too few games at tour level) is
  its own error. Fixing it would move the model toward the market price, not past it.

Why stop: set and game prices are close to a formula applied to one sharp, liquid moneyline,
and the exchanges already price them that way. There is little information left to bring.

What would reopen it:

* Challenger and ITF set and game markets growing into real volume. Kalshi listed Challenger
  set winners only from 24 November 2026; on Novig, Challenger makers were at +3.2% on $776,000
  staked, which is not distinguishable from zero.
* In-play trading, which nothing here tests.
* A source of information the moneyline does not carry (injury and fatigue, conditions).

State of the data (all in `data/raw/`, complete to the dates shown):

| What | Through | Size |
|---|---|---:|
| Kalshi trades as one-minute bars, 201,596 markets | 17 Dec 2026 | 293 MB |
| Kalshi winner-market candles, hourly and last six hours | 17 Dec 2026 | 130 MB |
| Kalshi quotes around the start for set and game markets | 16 Dec 2026 | 67 MB |
| Novig trades, 136 days | 16 Dec 2026 | 58 MB |
| Novig market names, lines and results, 48,659 markets | 16 Dec 2026 | 12 MB |
| Valuebetennis results with Pinnacle odds | 17 Dec 2026 | 19 MB |

To pick it up again: run the `collect` workflow by hand for the sources wanted (each job
carries on from where it stopped), then `scripts/validate_derivs.py`, `scripts/compare_kalshi.py`
and `scripts/compare_novig.py`. Open ends: the Novig name lookups need the read-only key as
this repository's secrets `NOVIG_KEY_ID` and `NOVIG_PRIVATE_KEY` (the December 2026 lookups ran
from manulbets-web/goalie_saves, which has them); best of five, retirements and settlement
rules for unfinished matches are not modelled.

## Step 1: data

All collection runs on GitHub Actions (`.github/workflows/collect.yml`) and
commits to `data/raw/`. No API keys except for the Novig name lookups. Details and caveats:
`docs/DATA_SOURCES.md`.

| Source | What | Where |
|---|---|---|
| Kalshi | 234,611 tennis markets in 151 series (ATP, WTA, Challenger, ITF, doubles, set winners, game spreads/totals) with results | `data/raw/kalshi/markets.csv.gz` |
| Kalshi | 108,843 events with their competition (tournament and draw); series rules (retirement, no-start) and fee types | `events.csv.gz`, `series_detail.json` |
| Kalshi | every trade on settled markets as one-minute bars: count, contracts, VWAP, OHLC, contracts bought by yes-takers, largest trade (backfill running: tour and Challenger winners first, then ITF, then set/game markets) | `bars_1m/*.parquet`, `trades_done.csv` |
| Kalshi | quotes: hourly yes bid/ask over each market's life, one-minute bid/ask for its last 6 hours (tour and Challenger winners; backfill running) | `candles_1h/`, `candles_1m_last/` |
| Kalshi | one-minute quotes for the 6.5 hours up to the end of each match, for tour-level set, game and set-score markets and their match-winner market (44,322 markets, 6,296 matches, 2026) | `data/raw/kalshi/prematch/` |
| Novig history API (signed) | names, lines and results of 48,659 past tennis markets and their 6,291 matches | `data/raw/novig/history/` |
| Novig | every tennis trade since 3 Aug 2026 (taker and maker rows) | `data/raw/novig/trades/<day>.csv.gz` |
| Novig | catalog snapshots: names, start times, lines, outcome ids and Sportradar ids of the markets open at each run | `data/raw/novig/catalog/*_seen.csv.gz`, `coverage.json` |
| Jeff Sackmann's data (public mirror) | player bios, rankings, matches with serve/return stats to June 2026 (tour, Challenger, ITF); CC BY-NC-SA 4.0 | `data/raw/players/` |
| ESPN public scoreboard | ATP/WTA tour matches 2025– with start times, rounds, venues and set scores | `data/raw/espn/` |
| [Valuebetennis](https://www.valuebetennis.com/donnees.htm) (CC BY 4.0) | about 487k ATP/WTA singles matches since 2021 at every level (ITF and Challenger included): surface, round, set scores, duration, Pinnacle opening and closing odds; current to the day of the run | `data/raw/valuebetennis/` |
| Match Charting Project (CC BY-NC-SA 4.0) | 12,439 shot-by-shot charted matches with serve/return/rally tables, through Nov 2026 (mostly tour level) | `data/raw/charting/` |
| Wikidata (CC0) | 12,382 players with ATP/WTA/ITF IDs: birth date, country, height, hand | `data/raw/wikidata/` |

### Updating (manual, picks up where the last run stopped)

Actions → `collect` → Run workflow, with `jobs` set to what to update:

* `novig`: downloads the trade days since the last run, then snapshots the catalog.
  Novig drops markets from its catalog once they finish, so a market's names and
  line are only kept if a run happened while it was open. Matches are listed about
  a day ahead, so running once a day (before the day's matches) catches most of
  them; `catalog/coverage.json` shows the share of traded markets that got named.
  Past moneylines can be named by matching them to Kalshi matches instead.
* `kalshi`: relists the markets (about 20 minutes), then fetches trades for every
  settled market not fetched yet. `kalshi_candles`: quotes for the same.
  `kalshi_events`: events, competitions and series rules.
* `players`: the Sackmann mirror and ESPN days since the last run.
* `results`: Valuebetennis (this year and last again), the Match Charting Project and
  Wikidata, all refreshed in a few minutes.

`chain: true` makes a long backfill start another run when its 5.5-hour budget
runs out. Nothing runs on a schedule.

## Step 2: model

Design, equations, identifiability and first results: [docs/MODEL.md](docs/MODEL.md).

* `tennis/markov.py`: exact scoring from two serve-point probabilities.
* `tennis/filter.py`: sequential filter for each player's strength and style.
* `tennis/pinning.py`: solves strength from a moneyline and prices first set, set score,
  total games and game handicap.

```
python scripts/tune_filter.py atp        # filter hyperparameters -> models/filter_atp.json
python scripts/validate_derivs.py atp    # pinning fit and out-of-sample check -> reports/derivs_atp.md
python -m pytest tests
```

```
python scripts/fit_indoor.py atp         # indoor-hard term -> models/pin_atp.json (v4)
python scripts/compare_kalshi.py         # model against Kalshi's pre-match quotes -> reports/kalshi_derivs.md
python scripts/compare_novig.py          # model against Novig's pre-match trades -> reports/novig_derivs.md
```

Where it stands (17 Dec 2026):

* Against results (2025 on, 78k matches priced off the Pinnacle close): after two fixes
  (set-to-set carry-over, and a calibration of the price itself) the model's set and game
  probabilities are calibrated to within a point or two in most markets.
* Against Kalshi (4,180 tour-level matches, 17,756 quoted set and game markets, 2026): the
  model reproduces Kalshi's prices to within the bid-ask spread, Kalshi's are slightly better,
  and taking quotes on the model's disagreements lost about 5%. No edge to bet yet.
* Against Novig (2,943 matches, 88,942 pre-match trades on set and game markets, $6.9 million
  staked, Aug to Dec 2026): takers returned +0.1% (95% CI -2.7 to +2.6), so neither takers
  nor makers are making money off the other; the model is level with the traded price and
  following its disagreements did not pay.

## Next steps

1. The maker side on Kalshi (posting is free on these markets), from the trade data.
2. The model's own tour-level bias on totals (too few games), which is where it disagrees
   with both Kalshi and Novig and is wrong.
3. Challenger and ITF derivative markets as they build up (Kalshi listed them from 24 Nov).
4. Retirement rules, best of five, tournament speed.
