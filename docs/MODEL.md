# Model

Target: derivative markets (first set, set score, total games, game handicap) on Kalshi and
Novig, priced from the match-winner price plus what the model knows about how the two players
win points. The winner price is an input, not something the model tries to beat.

Code: `tennis/markov.py` (scoring), `tennis/filter.py` (player states), `tennis/pinning.py`
(market layer), `scripts/tune_filter.py`, `scripts/validate_derivs.py`. Results:
`reports/derivs_<tour>.md`.

## 1. Scoring: two numbers per match

`pA` = P(A wins a point on A's serve), `pB` likewise. Points are independent given
`(pA, pB)`. Then, exactly and with no simulation:

* game: `hold(p) = p^4 (1 + 4q + 10q^2) + 20 p^3 q^3 * p^2 / (1 - 2pq)`, `q = 1 - p`
* tiebreak (to 7 or 10) and set score (14 outcomes): recursion over the score, tracking the server
* match: recursion over sets, tracking who serves first in each set (it changes the set-score
  distribution, though not the set winner), averaged over who serves first in the match
* outputs: joint distribution of set score, total games and game margin; first-set score

Deciding-set formats: tiebreak to 7 (default), tiebreak to 10 at 6-6 (Slams since 2022), match
tiebreak to 10 instead of a set (ITF qualifying, every time in the data; counted as one game).

On the logit scale, with `x = logit pA`, `y = logit pB`:

    delta = x - y      who wins
    sigma = x + y      how serve-dominated the match is: total games, tiebreaks

## 2. Players: strength and style

    logit pA = mu + s_A - r_B          s = serve skill, r = return skill
    a = s + r   (strength)             delta = a_A - a_B
    d = s - r   (style)                sigma = 2 mu + d_A + d_B

State per player: `[a, o_hard, o_clay, o_grass, d]` with a full 5x5 covariance. `o` are surface
offsets of strength, shrunk to zero. For a match on surface `s` at level `l`:

    delta = (a_A + o_A,s) - (a_B + o_B,s) + e_delta      e_delta ~ N(0, q_delta^2)
    sigma = c_s + g_l + d_A + d_B        + e_sigma      e_sigma ~ N(0, q_sigma^2)

`e_delta` is the day's form; `e_sigma` the day's conditions. `c_s` (surface) and `g_l` (level:
ITF, Challenger, tour) are learned online as slow running means of the sigma surprise.

Dynamics: `a` is a random walk (`sd_a_day` per square-root day), `d` a much slower one
(`sd_d_day`). New players start at `alpha + beta * log(rank)` for both `a` and `d`, using their
ranking if known and a default by level if not.

## 3. Evidence, by what a match has

| Match has | Likelihood | Informs |
|---|---|---|
| Serve statistics | logit of each serve-point share, Gaussian, variance `kappa / (n p q)` | `a` and `d` |
| Set scores only | exact probability of the scores (section 1), averaged over first server | `a` strongly, `d` weakly |
| Nothing usable (walkover, first-set retirement) | none | nothing |

Serve statistics exist at tour level throughout, men's Challengers throughout, women's
mid-level and all ITF only from 2025, and nowhere after June 2026. Everything else updates
from scores.

Both kinds of evidence are turned into a Gaussian belief `N(theta*, C)` about this match's
`(delta, sigma)`: closed form for statistics, a Laplace step (Newton on the exact score
likelihood) for scores. The two players' states are then updated by Gaussian conditioning:

    K_i = P_i H_i' S^-1          S = H P H' + diag(q_delta^2, q_sigma^2)
    m_i <- m_i + K_i (theta* - theta0)
    P_i <- P_i - K_i H_i P_i + K_i C K_i'

For statistics this is the ordinary Kalman update. Every prediction is made before the match
is used, so the whole history is out of sample.

Hyperparameters (12 per tour) maximise the one-step-ahead log evidence on 2020-2024, with
2018-19 as burn-in and 2025 on as holdout: `models/filter_<tour>.json`.

## 4. Market layer: pin to the moneyline

    m'      = expit(beta[level] * logit m)                         calibrated price
    sigma_i = base[surface, level] + lam (sigma_filter_i - base[surface, level]) + shift[level]
    delta_i : solved so that E[match win] = m'
    delta ~ N(delta_i, sd_pin[level]^2),   sigma ~ N(sigma_i, sd_sig^2)
    after each set, the set's winner gets +carry on delta for the next set

* `beta` corrects the price itself. Favourites win more often than a proportionally de-vigged
  price says (Pinnacle, 2025 on: priced 0.93, won 0.96), so `beta > 1`. It is fitted on match
  winners alone, per source of the price: Pinnacle here, Kalshi's mid separately.
* `sd_pin` is what the price does not know about the match: the day's form plus the market's own
  uncertainty about the players.
* `carry` is state dependence: the player who won the last set is a little stronger in the next.
* The derivative distribution is the scoring model averaged over both spreads (9 x 5
  Gauss-Hermite nodes).

`beta` (3 values) by logistic regression on 2021-2024 match winners; the other 9 parameters by
maximum likelihood of the observed set scores on 12,000 matches from 2021-2024; then frozen:
`models/pin_<tour>.json` (`v3`; `v1` and `v2` are the earlier versions, kept for comparison).

## 5. Identifiability

* **Location.** `s + k`, `r + k` leave every probability unchanged. Fixed by the priors
  (`alpha`, `beta`) and by `c_s`.
* **Winner markets see only `a`; totals see only `d`.** A moneyline cannot tell two big servers
  from two returners; a total can. This is why the moneyline is a sufficient input for `delta`
  and the model's job is `sigma` and the spreads.
* **Level versus population.** `g_l` cannot be separated from the average style of the players
  at that level except through players who move between levels. It is kept only because it
  predicts; it is not read as "conditions at Challengers".
* **`d` from scores alone.** Identified only through the shape of set scores (7-6 against 6-2),
  so it is weak per match. `sd_d_day` is small, so statistics up to June 2026 still anchor it.
* **`sd_pin` versus `carry`.** Both produce more straight-set results than independent points,
  but they are separable: a wider `sd_pin` makes every set more lopsided, the first included;
  `carry` leaves the first set alone and only makes the next set go the same way. The first
  version had `sd_pin` alone and made first sets too lopsided (6-0 to 6-2 either way: 31.2%
  modelled, 29.5% played) while still producing too few straight-set matches. That pattern is
  what identifies `carry`.
* **`beta` versus `sd_pin`.** A favourite who wins more often than the price says looks, in set
  scores, like extra lopsidedness for heavy favourites only. `beta` is fitted first, on match
  winners, so the set scores cannot push it around.
* **`lam`.** If the filter's styles were noise, `lam` would fit to 0. Its fitted value and the
  out-of-sample gain of "style" over "flat" are the test of whether `d` is real.

## 6. Assumptions that are known to be wrong, and where the error goes

* Points are not independent within a set (server pressure, big points). Absorbed by `sd_pin`;
  dependence between sets is `carry`.
* No matchup effects beyond serve against return (handedness, height). Not modelled.
* One `sd_pin` per level, the same for a 1.05 favourite and a coin flip. After the price
  calibration the fit by price is close (section 7), so this is left alone.
* Retirements: completed matches only. Kalshi and Novig settle retirements by their own rules,
  so a retirement hazard has to be added before live use.
* Men's best-of-five (Slam main draws) is supported by the scoring code but left out of the
  pinning fit and the validation so far.
* The Pinnacle close in the Valuebetennis file has no timestamp; it is treated as the last
  pre-match price.

## 7. Results against match results (17 Dec 2026)

Fitted values: `models/filter_<tour>.json`, `models/pin_<tour>.json`. Full tables:
`reports/derivs_atp.md`, `reports/derivs_wta.md`. Everything below is on matches the pinning
layer never saw (2025 on), best of three, with a Pinnacle close and a completed score: 46,090
men's and 32,285 women's matches. "Lagged" is 2025 to June 2026 with each player's state 16 days
old; "live" is after June 2026 with the state just before the match and scores-only updates.

**Filter.** Tuned values, men / women: `sd_a_day` 0.0085 / 0.0113, `sd_d_day` 0.0036 / 0.0015,
`q_delta` 0.23 / 0.28, `q_sigma` 0.05 / 0.06, `kappa` 1.30 / 1.20. Nelder-Mead was stopped
after 176 (men) and 131 (women) evaluations; the last improvements were in the fourth decimal.

**Pinning layer, three versions.** Log likelihood of the full set scores per match, gain over
the previous version (standard error):

| | Men lagged | Men live | Women lagged | Women live |
|---|---:|---:|---:|---:|
| v1 over independent points: spread around the price, level shifts, player styles | +0.091 | +0.098 | +0.110 | +0.120 |
| v2 over v1: set-to-set carry-over | +0.0027 (0.0006) | +0.0027 (0.0008) | +0.0024 (0.0005) | +0.0034 (0.0007) |
| v3 over v2: calibrated price | +0.0022 (0.0004) | +0.0020 (0.0006) | +0.0015 (0.0005) | +0.0004 (0.0008) |

v3 parameters, men / women: `beta` 1.19, 1.12, 1.06 / 1.23, 1.14, 1.11 (ITF, Challenger, tour);
`sd_pin` 0.28, 0.23, 0.25 / 0.32, 0.29, 0.28; `carry` 0.062 / 0.046; `lam` 1.00 / 1.06;
`sd_sig` 0.26 / 0.01.

**What the first version got wrong, and where it stands now** (2025 on, by the favourite's
de-vigged price; actual / v1 / v3):

| Favourite | Men: straight sets | Men: games | Women: straight sets | Women: games |
|---|---:|---:|---:|---:|
| 0.5-0.6 | 0.622 / 0.600 / 0.618 | 23.12 / 23.44 / 23.32 | 0.636 / 0.621 / 0.634 | 22.16 / 22.37 / 22.34 |
| 0.6-0.7 | 0.637 / 0.618 / 0.639 | 22.85 / 23.14 / 22.96 | 0.655 / 0.639 / 0.656 | 21.79 / 22.06 / 21.95 |
| 0.7-0.8 | 0.690 / 0.659 / 0.687 | 21.98 / 22.41 / 22.11 | 0.691 / 0.678 / 0.703 | 21.14 / 21.36 / 21.10 |
| 0.8-0.9 | 0.763 / 0.723 / 0.756 | 20.60 / 21.25 / 20.80 | 0.766 / 0.740 / 0.773 | 19.89 / 20.26 / 19.82 |
| 0.9-1.0 | 0.874 / 0.824 / 0.858 | 18.32 / 19.27 / 18.71 | 0.874 / 0.842 / 0.876 | 17.56 / 18.27 / 17.69 |

Two separate faults were behind the first version's bias. Within a match, sets go the same way
more often than a spread of strength alone allows (fixed by `carry`). And heavy favourites
simply win more often than the de-vigged price says, which the model had been reading as a
scoring problem (fixed by `beta`).

**Calibration by market, live period, v3** (happened / model, calibration slope):

| Market | Men | Women |
|---|---:|---:|
| Straight sets | 0.678 / 0.684, 1.11 | 0.702 / 0.707, 0.91 |
| Favourite 2-0 | 0.515 / 0.523, 1.03 | 0.539 / 0.554, 0.95 |
| Over 20.5 games | 0.499 / 0.491, 1.09 | 0.422 / 0.423, 0.96 |
| Over 22.5 games | 0.383 / 0.378, 1.11 | 0.330 / 0.328, 0.93 |
| Favourite -3.5 games | 0.573 / 0.575, 1.03 | 0.612 / 0.623, 0.98 |
| Total games (mean) | 22.04 / 22.01 | 20.94 / 20.97 |

Slopes were 1.1 to 1.4 in v1. What is left: men's totals are still slightly under-dispersed
(slopes 1.08-1.16), women's favourites cover handicaps about 1 point less often than modelled,
and in the lagged period men's ITF matches come out 0.5 games shorter than modelled (21.60
against 22.14), which is the period when ITF serve statistics first appear in the data.

**Player style is real for men, small for women** (tested on v1: gain in log likelihood per
match from adding styles, out of sample): men +0.011 lagged and +0.015 live (se 0.001), most at
tour level (+0.027, +0.029) and Challengers (+0.016, +0.015); women +0.003 and +0.001. `lam`
stays at 1.00 / 1.06 in v3, so the filter's styles are used at face value. Nearly all of the
gain is in game totals and large handicaps.

**Updating from scores only has not hurt yet.** Every gain above is as large in the live period,
when no match has statistics, as before it.

**The filter's own match-winner price loses to Pinnacle**, as expected: log loss 0.575 against
0.549 (men) and 0.553 against 0.533 (women) in the live period.

**v4: indoor hard courts.** One more term on `sigma` for matches Valuebetennis marks as indoor
hard, fitted on 2021-2024 with everything else held: +0.076 (men), +0.147 (women). On
2025-on indoor matches the log likelihood per match improves by +0.0024 (se 0.0008) for
men and +0.0007 (se 0.0010) for women (`scripts/fit_indoor.py`).

## 8. Against Kalshi's pre-match quotes (17 Dec 2026)

`scripts/compare_kalshi.py`, full tables in `reports/kalshi_derivs.md`, rows in
`data/derived/kalshi_derivs.csv.gz`.

Setup. For every tour-level match (plus Challenger set winners, which Kalshi started listing on
24 November) the standing yes bid and ask of each derivative market and of the match-winner
market are read 20 minutes before the start. The winner mid, with one calibration slope
(1.024), is the model's input; the derivatives are priced with v4, which was fitted on
Pinnacle data from 2021-2024 and has seen nothing from Kalshi. Results are Kalshi's own
settlements. 4,593 matches had a two-sided winner quote that had not moved more than 3 cents in
the previous 20 minutes; 17,756 of their derivative markets had a two-sided quote no wider than
10 cents (2026-02-19 to 2026-12-16, 96% of them from June on). Best of three only.

| Markets | Count | Yes happened | Kalshi mid | Model | Log loss Kalshi | Log loss model | Disagreement slope (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 17,756 | 0.427 | 0.423 | 0.422 | 0.5876 | 0.5888 | 0.18 (-0.13 to 0.47) |
| Set winner (sets 1 and 2) | 6,467 | 0.518 | 0.513 | 0.514 | 0.6301 | 0.6300 | 0.62 (-0.05 to 1.19) |
| Set score | 5,262 | 0.252 | 0.249 | 0.251 | 0.5144 | 0.5152 | 0.15 (-0.43 to 0.82) |
| Total games | 3,714 | 0.528 | 0.523 | 0.504 | 0.5964 | 0.5997 | 0.30 (-0.18 to 0.75) |
| Game spread | 2,313 | 0.412 | 0.408 | 0.423 | 0.6210 | 0.6238 | -0.13 (-0.78 to 0.60) |
| Men | 12,774 | 0.404 | 0.399 | 0.399 | 0.5847 | 0.5863 | 0.12 (-0.29 to 0.54) |
| Women | 4,982 | 0.486 | 0.486 | 0.482 | 0.5950 | 0.5953 | 0.37 (-0.26 to 0.97) |
| Challenger set winner | 616 | 0.502 | 0.495 | 0.495 | 0.6105 | 0.6092 | 1.29 (-0.99 to 3.77) |

Disagreement slope: in a logistic regression of the result on the Kalshi mid and on (model minus
mid), in logits, the weight on the model's disagreement. 0: the model adds nothing to Kalshi's
price. 1: the model's price should replace it.

Taking the quote whenever the model saw an edge after the taker fee (one contract a market;
buy yes at the ask or no at one minus the bid; fee 0.07 p (1 - p) rounded up to the cent):

| Markets | Edge needed | Bets | Return on cost (95% CI, matches resampled) |
|---|---:|---:|---:|
| All | 0.00 | 2,766 | -4.8% (-9.1 to -0.8) |
| All | 0.02 | 938 | -5.9% (-13.0 to +1.8) |
| All | 0.05 | 245 | -7.2% (-21.0 to +6.6) |
| Set winner | 0.00 | 351 | +1.9% (-5.2 to +7.8) |
| Set score | 0.00 | 560 | +0.5% (-5.6 to +6.9) |
| Total games | 0.00 | 1,314 | -6.0% (-11.9 to +0.0) |
| Game spread | 0.00 | 541 | -15.0% (-23.2 to -6.5) |
| Men | 0.00 | 2,132 | -6.8% (-12.3 to -1.9) |
| Women | 0.00 | 634 | +1.1% (-6.7 to +8.9) |

What this says:

* **Kalshi's tour-level derivative prices are well calibrated** and slightly better than the
  model's (log loss 0.5876 against 0.5888; difference 0.0013, 95% CI 0.0001 to 0.0024).
* **The model's disagreement with Kalshi carries little information** (slope 0.18), and acting
  on it as a taker lost about the fee plus half the spread. There is no edge here to bet.
* **The model and the market are close**: mean absolute gap 1.3 to 2.9 cents by market type,
  correlation 0.98 to 0.995. A model fitted only on Pinnacle prices and scores reproduces
  Kalshi's set and game prices to within the bid-ask spread (mean 3.3 cents).
* **Where they differ, the model is the one that is off.** On these matches it has too few
  games (0.504 against 0.528 happened on total-games markets, Kalshi 0.523) and margins
  slightly too wide (0.423 against 0.412 on game spreads, Kalshi 0.408). That is the same
  tour-level residual as in section 7 (live period: 23.88 games played, 23.60 modelled).

Limits of this test: quote sizes are not in the data; only the taker side is tested (posting is
free on these series, and a maker's result depends on who fills the order, which needs the
trade data); Challenger and ITF derivative markets are too new to say anything; Novig cannot
is tested separately (section 9).

## 9. Against what traded on Novig (18 Dec 2026)

`scripts/compare_novig.py`, full tables in `reports/novig_derivs.md`, rows in
`data/derived/novig_deriv_trades.csv.gz`.

Data. Novig's trade files carry no names, and its public catalog lists only open markets, but its
signed history API names any past market and gives each outcome's result
(`scrapers/novig_history.py`). All 48,741 tennis markets in the trade files were looked up
(48,659 answered) with the read-only key held by manulbets-web/goalie_saves, from a temporary
branch there that has since been deleted: 19,937 totals, 17,149 game spreads, 6,279 moneylines,
1,974 set spreads, 1,651 first-set winners, 1,467 total sets, and 6,291 matches.

Setup. Novig has no quote history, so the test uses trades. Every pre-match trade is a taker
buying one outcome at the traded price from a maker; pre-match taking is fee-free on tennis.
5,135 of the 6,291 matches link to a Valuebetennis match the model can price (completed,
best of three, Pinnacle close present; retirements are therefore not in the test); 3,075 had at
least $200 of moneyline trades in the last four hours before the start. Their stake-weighted
moneyline price, with one calibration slope (1.066), is the model's input. That leaves 88,942
pre-match straight trades on 15,114 set and game markets of 2,943 matches, 2026-08-04 to
2026-12-16, tour level and Challengers.

**What takers made** (the maker's return on the same stakes is the opposite sign; 95% CI with
matches resampled):

| Trades | Count | Staked by takers | Takers' return on stake |
|---|---:|---:|---:|
| All | 88,942 | $6,909,072 | +0.1% (-2.7 to +2.6) |
| Game spread | 37,282 | $3,464,495 | -2.9% (-7.0 to +1.1) |
| Total games | 38,612 | $2,479,511 | +4.1% (-0.6 to +9.4) |
| Set spread | 7,178 | $599,549 | -0.1% (-7.1 to +7.1) |
| First set | 3,258 | $233,031 | -0.7% (-9.1 to +7.8) |
| Total sets | 2,612 | $132,486 | +5.9% (-9.3 to +19.8) |
| Tour level | 72,606 | $6,133,337 | +0.5% (-2.9 to +3.3) |
| Challenger | 16,336 | $775,736 | -3.2% (-8.6 to +2.2) |
| Men | 55,029 | $4,122,865 | +1.8% (-1.6 to +5.3) |
| Women | 33,913 | $2,786,207 | -2.3% (-7.2 to +1.8) |
| Last hour before the start | 24,365 | $2,491,117 | -2.7% (-7.1 to +1.8) |
| Earlier | 64,577 | $4,417,955 | +1.7% (-1.1 to +5.0) |
| Stake under $25 | 55,794 | $523,503 | -0.4% (-2.6 to +1.8) |
| Stake $25 to $250 | 27,436 | $2,427,660 | -0.5% (-2.5 to +1.7) |
| Stake $250 or more | 5,712 | $3,957,910 | +0.6% (-3.8 to +4.7) |

**The traded price against the model, per market** (stake-weighted traded price; disagreement
slope as in section 8):

| Markets | Count | Log loss traded price | Log loss model | Disagreement slope (95% CI) |
|---|---:|---:|---:|---:|
| All | 15,105 | 0.6758 | 0.6776 | 0.27 (-0.03 to 0.57) |
| Game spread | 5,735 | 0.6808 | 0.6803 | 0.54 (0.16 to 0.99) |
| Total games | 6,251 | 0.6847 | 0.6888 | 0.12 (-0.20 to 0.40) |
| Set spread | 1,230 | 0.6400 | 0.6388 | 0.81 (-0.03 to 1.62) |
| First set | 992 | 0.6519 | 0.6569 | -0.36 (-1.42 to 0.74) |
| Total sets | 897 | 0.6575 | 0.6575 | 1.60 (0.48 to 2.73) |

**Trades where the model disagreed with the traded price by more than 2 cents** (return of the
side the model favoured):

| Trades | Count | Return on stake |
|---|---:|---:|
| Taker on the model's side, all | 22,385 | +0.8% (-9.7 to +11.3) |
| Taker on the model's side, game spread | 10,335 | -6.1% (-18.2 to +4.9) |
| Taker on the model's side, total games | 9,029 | +8.6% (-4.0 to +23.1) |
| Maker on the model's side, all | 44,400 | -2.0% (-9.5 to +5.3) |
| Maker on the model's side, game spread | 16,962 | -0.9% (-11.8 to +10.8) |
| Maker on the model's side, total games | 20,665 | -3.6% (-15.1 to +6.5) |

What this says:

* **Neither side of Novig's pre-match set and game markets is making money off the other.**
  Takers returned +0.1% on $6.9 million staked, and no cut by market, level, tour, timing or
  stake size is distinguishable from zero. Big stakes did no better than small ones.
* **The nearest thing to a pattern favours makers late**: in the last hour takers returned
  -2.7% overall, -3.6% on game spreads and -4.5% on totals, but every interval includes zero.
* **The model is level with the traded price** (log loss 0.6758 traded, 0.6776 model). It adds
  something on game spreads (slope 0.54, interval above zero) and total sets, and is worse on total
  games and first sets.
* **Following the model's disagreements did not pay on either side.** On totals this is the
  model's own bias again: its price for overs is 3.2 cents below what traded and for unders
  2.6 cents above, the same too-few-games residual as in sections 7 and 8.

## 10. What has not been done

* The maker side on Kalshi, from the trade data.
* The tour-level residual: too few games, margins too wide. Candidates: a carry-over and a
  spread per level rather than shared; a tournament-speed term.
* Best-of-five, retirements, and Kalshi/Novig settlement rules for unfinished matches.

## 11. Decision (18 December 2026): parked

Three independent tests give the same answer. Against results the model is calibrated; against
Kalshi's quotes and against Novig's trades it is level with the market or slightly behind, and
its disagreements carry little or no information. On Novig the pre-match set and game markets
are fair to both sides: takers +0.1% on $6.9 million, with no cut by market, level, timing or
stake size distinguishable from zero. So there is no evidence of an edge for a taker or for a
maker, and the remaining modelling work (the tour-level totals bias) would bring the model to
the market price rather than past it.

The structural reason: these prices are close to a deterministic function of one sharp, liquid
moneyline, computed by the same kind of point-level model built here. An edge needs information
the price does not already carry, and a derivative of a sharp line carries almost none.

What the tests cannot rule out: an edge smaller than about 2 to 3%; in-play; Challenger and ITF
markets once they have volume. The README lists what would reopen the project and how to rerun
everything.
