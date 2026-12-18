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

### Quotes around the start (`scrapers/kalshi_prematch.py`)

One-minute candles for the 6.5 hours before each match-winner market closed, for 44,322
markets of 6,296 tour-level matches (and Challenger set winners): set winner, set score, total
games, game spread, total sets, set spread and one side of the winner market.
`data/raw/kalshi/prematch/` (67 MB). Two things found on the way:

* The historical tier (markets settled before the cutoff) names candle fields `close`, `volume`,
  `open_interest`; live markets use `close_dollars`, `volume_fp`, `open_interest_fp`. Candles
  of historical-tier markets fetched before 15:01 UTC on 17 Dec 2026 were read with the live
  names and saved empty; `kalshi_candles` now fetches those again.
* A market's `close_time` is when Kalshi closed it, not when the set or match ended (a set-1
  market can close minutes before the match does), and `occurrence_datetime` is missing or
  wrong for many markets. Neither is used for timing.
* Set-winner markets were fetched one side per set, the side with more volume. Volume follows
  the eventual winner, so averages over those rows are biased until they are turned to a
  result-independent side (the comparison does this).

## Novig

### Past markets by name (`scrapers/novig_history.py`)

`GET /v3/history/markets/{marketId}` and `/v3/history/events/{eventId}` on api.novig.com give the
description, type, line, start, status and each outcome's name and result for any market, open
or settled. Requests are signed with a Novig API key (NOVIG-V3 scheme). The job reads a
read-only key from the repository secrets `NOVIG_KEY_ID` and `NOVIG_PRIVATE_KEY`, looks up every
marketId in the trade files (most recently traded first), then their events, and keeps the
answers as given plus tidy tables in `data/raw/novig/history/`. Done on 18 Dec 2026 for all 48,741
markets traded to 16 Dec (48,659 answered) and their 6,291 matches, run from a temporary
branch of manulbets-web/goalie_saves because the key is in that repository's secrets, not this
one's. To keep it current from here, the two secrets have to be added to this repository.
Outcome status is WIN, LOSS, TBD, or a number between 0 and 1 when the market was voided and
paid at fair value (3,540 outcomes). Novig sometimes refuses a
runner's network region (HTTP 451); the job then stops and the next run carries on.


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
* **Valuebetennis, "Résultats et cotes de tennis depuis 2021"**
  (https://www.valuebetennis.com/donnees.htm), CC BY 4.0, which allows commercial use
  with attribution. One CSV per season of every ATP/WTA singles match the site
  captured and settled from 2021, ITF and Challenger included (about 487k matches
  through 17 Dec 2026). Each row has the tournament, its category, the surface, the
  round, both players (with site IDs), the set score, the winner and the duration, plus
  Pinnacle's opening and last pre-match odds. No quote timestamps.
  **Score orientation changes inside the file**: until the end of 2025 the score is written
  from joueur1's side; from January 2026 it is written winner-first (completed matches agree
  with `vainqueur_id` 99.9% of the time under that rule, 60-69% without it). `tennis/data.py`
  orients completed matches by who won and unfinished ones by the month's convention. From
  2026 joueur1 is also the winner more often than not (60-69%), so player order is not random.
  **Times are UTC+3 all year** (no daylight saving): Kalshi's match-winner markets close a
  median 115 minutes after the Valuebetennis time minus three hours, and their quotes start
  moving at that minute. `scripts/compare_kalshi.py` uses start = time - 180 minutes.
  Coverage from 2 June to 15 Dec 2026, by category:

  | Category | Matches | Has score | Has Pinnacle close |
  |---|---:|---:|---:|
  | ITF | 34,155 | 63% | 37% |
  | Challenger | 16,667 | 86% | 70% |
  | Main tour | 1,955 | 95% | 95% |
  | Masters | 908 | 99% | 99% |
  | Grand Slam | 970 | 95% | 100% |

  Joining on surname pair and date (within 2 days) already links 82% of 2026 Kalshi
  match-winner events: Challenger 90%, tour 84%, ITF 79–80%. A proper name match
  should do better. `data/raw/valuebetennis/`
* **Tennis Abstract Match Charting Project** (`JeffSackmann/tennis_MatchChartingProject`,
  CC BY-NC-SA 4.0, non-commercial): crowd-charted, shot-by-shot matches with serve,
  return, rally and key-point tables. 12,439 matches, through 29 Nov 2026 (439 since
  June 2026), mostly tour level. `data/raw/charting/`
* **Wikidata** (CC0): 12,382 people with an ATP, WTA or ITF player ID, with birth date
  (12,134), sporting country (5,329), height (3,286) and playing hand (2,345).
  `data/raw/wikidata/`
* Checked and not usable (Dec 2026):
  * Refuse GitHub's runners: tennis-data.co.uk (403; it also keeps copyright in its
    files), Sofascore (403), atptour.com (403), the WTA API (401), itftennis.com (bot
    check), Tennis Temple (403), TennisLive (403), tennisabstract.com (403).
  * Tennis Explorer now redirects to Flashscore.
  * OddsPortal answers, but its tennis results index builds the tournament list in
    JavaScript.
  * ESPN has no match statistics or plays for tennis.
  * CoreTennis (coretennis.net) answers and its robots.txt allows it. It has results at
    every level (4.5M matches) on player and tournament pages, but no serve statistics,
    and Valuebetennis already covers the same results.
  * `Aneeshers/tennis-sackmann-archive` on Hugging Face holds the same files as the
    GitHub mirror and still ends in June 2026.
  * Live Tennis API's point-by-point dataset (ATP to ITF, 2023 on) is only for
    non-commercial academic research.
* Serve and return statistics after June 2026 are still the gap. For matches that were
  charted, the Match Charting Project has them. Otherwise only paid feeds have them, at
  every level:
  * Apify actors in Sackmann's format, from about $1 per 1,000 matches
  * Sportradar (Novig events carry its match IDs; it offers a trial key)
  * Matchstat on RapidAPI

  Any of these would need an account and a key, stored as a repo secret.
  Without them, the model can estimate each player's hold and break rates from
  Valuebetennis's set scores at every level.
