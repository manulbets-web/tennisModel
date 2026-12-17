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
* Size: the first backfill run read 106.8 M trades on 28,808 tour and Challenger winner
  markets (≈3,700 per market), so trades are kept as one-minute bars (`bars_1m`): count,
  contracts, VWAP, OHLC of the yes price, contracts bought by yes-takers (`taker_yes`),
  largest trade. ITF winners (≈93 k markets) follow.
* Quotes: candlesticks (`/series/{s}/markets/{t}/candlesticks`, `/historical/markets/{t}/
  candlesticks`; ≤5,000 periods per call) give yes bid/ask OHLC, price, volume and open
  interest. In the last 6 hours before close, Challenger winners almost always quote a
  1¢ spread.
* Events: `/events` serves every event; `product_metadata.competition` names the
  tournament and draw for 99% of them (ITF events mostly just say "ITF").
* Rules (series record, `product_metadata.important_info`): a match that never starts
  settles both markets at a fair price; a player who retires after the start resolves No.
* Fees: tour-level ATP/WTA winners are `quadratic_with_maker_fees`; Challenger, ITF and
  game totals are `quadratic` (takers only, so resting orders are free).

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
  future ones are named by snapshotting the catalog while they are open (`snapshot`).
* Catalog records carry the fee schedule: tennis markets list a pre-game coefficient of
  0.03 and a live one of 0.06 but say `charged: WHEN_LIVE`, so pre-game taking is
  fee-free. Events carry Sportradar match ids (`ids.sr`).

## Players and results

* Jeff Sackmann's `tennis_atp` / `tennis_wta` refuse anonymous clones now; the public
  mirror `Aneeshers/tennis-sackmann-archive` has them to June 2026 (players, rankings,
  tour / Challenger / ITF matches with serve and return stats). Licence CC BY-NC-SA 4.0
  (non-commercial, share-alike).
* `Tennismylife/TML-Database` is not used: its licence now prohibits prediction-model use.
* ESPN's public tennis scoreboard: ATP/WTA tour events 2025–2026 with matches and scores
  (`data/raw/espn`).
* Not reachable from GitHub's runners (Dec 2026): tennis-data.co.uk (403), Sofascore
  (403), atptour.com (403), the WTA API (401), itftennis.com (bot check). Tennis
  Explorer now redirects to Flashscore. OddsPortal answers, but its tennis results
  index builds the tournament list in JavaScript, so tournaments would have to be
  found by guessing their addresses; not done.
* No open source of serve/return statistics after June 2026 was found, at any level.
  The model will lean on Sackmann's statistics to June, set scores (ESPN, tour level),
  results (Kalshi settlements, all levels) and the markets' own prices.
