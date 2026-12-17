# tennisModel

Tennis markets on Kalshi and Novig: where are they mispriced, and can a
point-level Markov model (serve hold → games → sets → match, reusing the
DartsModel engine) price match winners, game handicaps and total games better
than the exchanges do?

## Step 1: data (in progress)

All collection runs on GitHub Actions (`.github/workflows/collect.yml`) and
commits to `data/raw/`. No API keys.

| Source | What | Where |
|---|---|---|
| Kalshi public API | every tennis series and market (ATP, WTA, Challenger, ITF, doubles), live and historical tiers, with results | `data/raw/kalshi/markets.csv.gz` |
| Kalshi public API | every trade on every settled match market (price, size, taker side, time) | `data/raw/kalshi/trades/*.parquet` |
| Novig daily trade files (`data.novig.com`) | every Novig tennis trade, all columns | `data/raw/novig/trades/<day>.csv.gz` |
| Novig public catalog | tennis events, markets, outcomes, start times | `data/raw/novig/catalog/` |
| Jeff Sackmann's `tennis_atp` / `tennis_wta` | player bios, rankings, match results with serve/return stats (tour, Challenger, ITF) | `data/raw/sackmann/` |
| tennis-data.co.uk | ATP/WTA tour results 2018– with closing odds from several books, Pinnacle included | `data/raw/tennis_data/` |

Run: Actions → `collect` → Run workflow, or edit `jobs/collect.trigger` and
push. Backfills that run out of time start another run of themselves until
nothing is left (`chain`).

## Next steps

1. Join Kalshi and Novig markets to matches (players, start time, tier) and results.
2. Closing price per market from trades; calibration and bias by tier, price
   range, favourite/underdog, time before start; Kalshi vs Novig vs Pinnacle
   (tour level).
3. Market dynamics: when volume arrives, how far prices move, spreads and
   taker/maker flow.
4. Then the model.
