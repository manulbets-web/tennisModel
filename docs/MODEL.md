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

    sigma_i = base[surface, level] + lam (sigma_filter_i - base[surface, level]) + shift[level]
    delta_i : solved so that E[match win] = de-vigged moneyline
    delta ~ N(delta_i, sd_pin[level]^2),   sigma ~ N(sigma_i, sd_sig^2)

`sd_pin` is what the price does not know about the match: the day's form plus the market's own
uncertainty about the players. It is larger than the filter's `q_delta` for that reason. The
derivative distribution is the scoring model averaged over both spreads (9 x 5 Gauss-Hermite
nodes). The 8 parameters are fitted by maximum likelihood of the observed set scores on
2021-2024 and then frozen: `models/pin_<tour>.json`.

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
* **`sd_pin` versus point dependence.** A wider spread of `delta` and momentum within a match
  both produce more straight-set results than independent points. The data cannot separate them
  and the model does not try: `sd_pin` absorbs both.
* **`lam`.** If the filter's styles were noise, `lam` would fit to 0. Its fitted value and the
  out-of-sample gain of "style" over "flat" are the test of whether `d` is real.

## 6. Assumptions that are known to be wrong, and where the error goes

* Points are not independent (server pressure, momentum). Absorbed by `sd_pin`.
* No matchup effects beyond serve against return (handedness, height). Not modelled.
* One `sd_pin` per level, the same for a 1.05 favourite and a coin flip. Not checked yet.
* Retirements: completed matches only. Kalshi and Novig settle retirements by their own rules,
  so a retirement hazard has to be added before live use.
* Men's best-of-five (Slam main draws) is supported by the scoring code but left out of the
  pinning fit and the validation so far.
* The Pinnacle close in the Valuebetennis file has no timestamp; it is treated as the last
  pre-match price.

## 7. First results (17 Dec 2026)

Fitted values: `models/filter_<tour>.json`, `models/pin_<tour>.json`. Full tables:
`reports/derivs_atp.md`, `reports/derivs_wta.md`. All numbers below are on matches the
pinning layer never saw (2025 on), best of three, with a Pinnacle close and a completed score:
46,090 men's and 32,285 women's matches.

**Filter.** Tuned values, men / women: `sd_a_day` 0.0085 / 0.0113, `sd_d_day` 0.0036 / 0.0015,
`q_delta` 0.23 / 0.28, `q_sigma` 0.05 / 0.06, `kappa` 1.30 / 1.20. Nelder-Mead was stopped
after 176 (men) and 131 (women) evaluations; the last improvements were in the fourth decimal.

**Independent points at the price-implied strengths is badly wrong.** It predicts 24.2 games
a match for men where 22.3 were played (women 23.6 against 21.3), and too few straight-set
results. Spreading `delta` around the price fixes most of it: `sd_pin` fits to 0.29-0.35 (men)
and 0.32-0.38 (women), largest at ITF, and the log likelihood of the full set scores improves
by 0.08 (men) and 0.11-0.12 (women) per match out of sample (standard errors 0.003-0.005).

**Player style is real for men, small for women.** `lam` fits to 0.92 (men) and 1.08 (women),
so the filter's styles are used at close to face value. Out-of-sample gain in log likelihood
per match from adding them:

| | 2025 to June 2026 (state 16 days old) | After June 2026 (live, scores-only updates) |
|---|---:|---:|
| Men, all | +0.011 (se 0.001) | +0.015 (0.001) |
| Men, tour | +0.027 (0.003) | +0.029 (0.005) |
| Men, Challenger | +0.016 (0.002) | +0.015 (0.002) |
| Men, ITF | +0.000 (0.002) | +0.014 (0.002) |
| Women, all | +0.003 (0.0005) | +0.001 (0.0005) |
| Women, tour | +0.005 (0.002) | +0.005 (0.003) |

Nearly all of it lands in game totals and big handicaps (men, live period: log loss on
over 20.5 games 0.6664 to 0.6630; favourite -5.5 games 0.5979 to 0.5937). First set and set
score depend on the price almost alone.

**Updating from scores only has not hurt yet.** The gain after June 2026, when no match has
statistics, is as large as before it.

**Known misfit, not yet fixed.** The fitted model still makes matches slightly too long and
too close, and more so for heavy favourites (men and women, 2025 on, style variant):

| Favourite's price | Men: straight sets actual / model | Men: games actual / model | Women: straight sets actual / model | Women: games actual / model |
|---|---:|---:|---:|---:|
| 0.5-0.6 | 0.622 / 0.600 | 23.12 / 23.44 | 0.636 / 0.621 | 22.16 / 22.37 |
| 0.6-0.7 | 0.637 / 0.618 | 22.85 / 23.14 | 0.655 / 0.639 | 21.79 / 22.06 |
| 0.7-0.8 | 0.690 / 0.659 | 21.98 / 22.41 | 0.691 / 0.678 | 21.14 / 21.36 |
| 0.8-0.9 | 0.763 / 0.723 | 20.60 / 21.25 | 0.766 / 0.740 | 19.89 / 20.26 |
| 0.9-1.0 | 0.874 / 0.824 | 18.32 / 19.27 | 0.874 / 0.842 | 17.56 / 18.27 |

Over-21.5 probabilities are 1 to 6 points too high for the same reason, and calibration slopes
on totals are 1.1-1.4. One Gaussian `sd_pin` per level cannot produce both the straight-set
rate and the set scores. Candidates, in order of cost: a spread that widens with the price; a
heavier-tailed spread; a carry-over from one set to the next. Until one of them closes the gap
the totals are not fit to bet from.

**The filter's own match-winner price loses to Pinnacle**, as expected: log loss 0.575 against
0.549 (men) and 0.553 against 0.533 (women) after June 2026.

## 8. What has not been done

* No comparison with Kalshi or Novig derivative prices yet. Everything above is model against
  results, not model against a market.
* Best-of-five, retirements and Kalshi/Novig settlement rules (section 6).
* Tournament speed (a court-level term in `sigma`) and indoor/outdoor.
