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

