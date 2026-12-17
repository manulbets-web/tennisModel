# Data sources (checked 16–17 Dec 2026)

## Kalshi (public API, no key)

* 151 tennis series, 234,611 markets (Aug 2025 – Dec 2026). By traded contracts:
  ATP Challenger winners (KXATPCHALLENGERMATCH), ATP and WTA tour winners, then ITF
  men's and women's winners (from Apr 2026), WTA 125, set winners, doubles. Game
  spreads (KXATPGSPREAD), game totals (KXATPGTOTAL / KXWTAGTOTAL), total sets and
  exact-score markets exist for tour matches.
* Match-winner events have two markets, one per player ("Martin Landaluce wins").
  `custom_strike` carries Kalshi's own player id (`tennis_competitor`).
* Times: `open_time` is the listing time; `close_time` is when the match ended (the
  market closes at the result); `occurrence_datetime` / `expected_expiration_time` are
  placeholders. The match start is not given and has to come from the trades (in-play
  volume) or another source.
* Live/historical split: markets settled and trades made before the cutoff in
  `data/raw/kalshi/cutoff.json` (17 Oct 2026 at collection time) are only served by the
  `/historical/...` endpoints. Both tiers are read.
* Size: the 204 newest markets alone had 440,530 trades (≈2,000 per market), so trades
  are kept as one-minute bars (`bars_1m`): count, contracts, VWAP, OHLC of the yes price,
  contracts bought by yes-takers (`taker_yes`), largest trade.

## Novig

* Trade files: `data.novig.com/reporting/trade-data/<day>/trades.csv`, from 3 Aug 2026.
  Columns: timestamp, outcomeId, marketId, contractSeries, league, marketType,
  tradeType, legs, cost, qty, side (TAKER / MAKER rows for each fill). Price = cost / qty
  for the outcome bought. Tennis leagues: ATP and WTA. 4.57 M tennis rows to 15 Dec;
  48,501 markets: moneyline 6,262, total games 19,874, game spread 17,096, set spread,
  total sets, first-set winner, player games won.
* The trade files carry no player names, event or line. The public catalog
  (`api.novig.com/v3/public/catalog`) lists only open markets: `status` filters on
  markets are ignored, events with status FINAL/SETTLED come back empty, and finished
  markets answer MARKET_NOT_FOUND. `/catalog/events/{id}` works for events still listed.
  The signed (trading-key) API may hold finished markets; not tried.
* So past Novig markets need matching to Kalshi matches (end time and price path), and
  future ones can be named by snapshotting the catalog while they are open.

## Players and results

* Jeff Sackmann's `tennis_atp` / `tennis_wta` refuse anonymous clones now; the public
  mirror `Aneeshers/tennis-sackmann-archive` has them to June 2026 (players, rankings,
  tour / Challenger / ITF matches with serve and return stats). Licence CC BY-NC-SA 4.0
  (non-commercial, share-alike).
* `Tennismylife/TML-Database` is not used: its licence now prohibits prediction-model use.
* ESPN's public tennis scoreboard: ATP/WTA tour events 2025–2026 with matches and scores
  (`data/raw/espn`).
* tennis-data.co.uk answers 403 to GitHub's runners.
