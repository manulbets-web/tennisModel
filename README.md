# tennisModel

Tennis markets on Kalshi and Novig: where are they mispriced, and can a
point-level Markov model (serve hold → games → sets → match, reusing the
DartsModel engine) price match winners, game handicaps and total games better
than the exchanges do?

## Step 1: data

All collection runs on GitHub Actions (`.github/workflows/collect.yml`) and
commits to `data/raw/`. No API keys. Details and caveats: `docs/DATA_SOURCES.md`.

| Source | What | Where |
|---|---|---|
| Kalshi | 234,611 tennis markets in 151 series (ATP, WTA, Challenger, ITF, doubles, set winners, game spreads/totals) with results | `data/raw/kalshi/markets.csv.gz` |
| Kalshi | 108,843 events with their competition (tournament and draw); series rules (retirement, no-start) and fee types | `events.csv.gz`, `series_detail.json` |
| Kalshi | every trade on settled markets as one-minute bars: count, contracts, VWAP, OHLC, contracts bought by yes-takers, largest trade (backfill running: tour and Challenger winners first, then ITF, then set/game markets) | `bars_1m/*.parquet`, `trades_done.csv` |
| Kalshi | quotes: hourly yes bid/ask over each market's life, one-minute bid/ask for its last 6 hours (tour and Challenger winners; backfill running) | `candles_1h/`, `candles_1m_last/` |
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

## Next steps

1. Join Kalshi and Novig markets to matches (players, start time, tier) and results.
2. Closing price per market from trades; calibration and bias by tier, price
   range, favourite/underdog, time before start; Kalshi vs Novig vs Pinnacle
   (Valuebetennis closing odds, every level).
3. Market dynamics: when volume arrives, how far prices move, spreads and
   taker/maker flow.
4. Then the model.
