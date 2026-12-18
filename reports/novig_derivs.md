# Model against what traded on Novig before the match

6,291 Novig tennis events in the history tables; 5,135 linked to a Valuebetennis match the model can price (best of three, Pinnacle close present); 3,075 with at least $200 of pre-match moneyline trades in the last 4 hours. Trades from 2026-08-04 to 2026-12-16; straight bets only; markets voided at fair value left out (0 rows).

Pinning variant v4, fitted on 2021-2024 Pinnacle data. The Novig moneyline is calibrated with one slope fitted here (1.066; winner log loss 0.6035 raw, 0.6032 calibrated).

## What takers made

Every pre-match trade is a taker buying an outcome at the traded price; the maker holds the other side, so the maker's return on the same stakes is the opposite sign. Pre-match taking is fee-free on tennis.

| Trades | Count | Matches | Staked by takers | Return on stake (95% CI) | Mean result minus price (95% CI) |
|---|---:|---:|---:|---:|---:|
| all | 88,942 | 2,943 | $6,909,072 | +0.1% (-2.7 to +2.6) | -0.4 (-1.3 to +0.5) cents |
| FIRST_SET_MONEYLINE | 3,258 | 992 | $233,031 | -0.7% (-9.1 to +7.8) | +1.0 (-1.9 to +4.1) cents |
| SPREAD | 37,282 | 2,651 | $3,464,495 | -2.9% (-7.0 to +1.1) | -1.1 (-2.1 to -0.2) cents |
| TOTAL | 38,612 | 2,702 | $2,479,511 | +4.1% (-0.6 to +9.4) | -0.0 (-1.1 to +1.2) cents |
| SET_SPREAD | 7,178 | 1,168 | $599,549 | -0.1% (-7.1 to +7.1) | -0.5 (-3.8 to +3.1) cents |
| TOTAL_SETS | 2,612 | 897 | $132,486 | +5.9% (-9.3 to +19.8) | +2.1 (-1.9 to +6.9) cents |
| Challenger | 16,336 | 1,314 | $775,736 | -3.2% (-8.6 to +2.2) | -1.4 (-2.5 to +0.0) cents |
| tour | 72,606 | 1,629 | $6,133,337 | +0.5% (-2.9 to +3.3) | -0.2 (-1.2 to +0.9) cents |
| last hour | 24,365 | 2,436 | $2,491,117 | -2.7% (-7.1 to +1.8) | -1.0 (-2.3 to +0.3) cents |
| earlier | 64,577 | 2,837 | $4,417,955 | +1.7% (-1.1 to +5.0) | -0.2 (-1.1 to +0.7) cents |
| men | 55,029 | 1,774 | $4,122,865 | +1.8% (-1.6 to +5.3) | -0.4 (-1.5 to +0.8) cents |
| women | 33,913 | 1,169 | $2,786,207 | -2.3% (-7.2 to +1.8) | -0.5 (-1.9 to +0.8) cents |
| stake under $25 | 55,794 | 2,856 | $523,503 | -0.4% (-2.6 to +1.8) | -0.6 (-1.5 to +0.4) cents |
| stake $25 to $250 | 27,436 | 2,570 | $2,427,660 | -0.5% (-2.5 to +1.7) | -0.1 (-1.1 to +1.1) cents |
| stake $250 or more | 5,712 | 1,524 | $3,957,910 | +0.6% (-3.8 to +4.7) | -0.2 (-1.9 to +1.6) cents |
| price under 0.35 | 1,373 | 471 | $50,862 | -2.2% (-26.2 to +23.0) | -4.5 (-10.9 to +1.8) cents |
| price 0.35 to 0.65 | 85,695 | 2,937 | $6,664,432 | +0.1% (-3.1 to +3.0) | -0.4 (-1.2 to +0.5) cents |
| price over 0.65 | 1,874 | 742 | $193,779 | +1.8% (-8.5 to +11.9) | +0.6 (-3.3 to +4.3) cents |
| game spread, last hour | 9,976 | 1,822 | $1,249,791 | -3.6% (-10.2 to +2.8) | -1.5 (-2.8 to -0.1) cents |
| total games, last hour | 10,319 | 1,927 | $868,094 | -4.5% (-11.5 to +2.8) | -1.2 (-3.2 to +0.7) cents |

## Trades where the model disagreed with the traded price

Edge = model probability of the outcome minus the price paid for it. Return is for the side the model favoured.

| Trades | Count | Matches | Staked | Return on stake (95% CI) |
|---|---:|---:|---:|---:|
| taker had the model's edge, edge > 0.02, all | 22,385 | 1,868 | $1,590,564 | +0.8% (-9.7 to +11.3) |
| taker had the model's edge, edge > 0.02, SPREAD | 10,335 | 1,311 | $788,165 | -6.1% (-18.2 to +4.9) |
| taker had the model's edge, edge > 0.02, TOTAL | 9,029 | 1,298 | $576,776 | +8.6% (-4.0 to +23.1) |
| maker had the model's edge, edge > 0.02, all | 44,400 | 2,683 | $2,821,708 | -2.0% (-9.5 to +5.3) |
| maker had the model's edge, edge > 0.02, SPREAD | 16,962 | 2,036 | $1,286,688 | -0.9% (-11.8 to +10.8) |
| maker had the model's edge, edge > 0.02, TOTAL | 20,665 | 2,153 | $1,100,175 | -3.6% (-15.1 to +6.5) |
| taker had the model's edge, edge > 0.04, all | 11,687 | 1,042 | $814,395 | -2.1% (-15.0 to +10.8) |
| taker had the model's edge, edge > 0.04, SPREAD | 5,648 | 679 | $417,936 | -6.7% (-25.8 to +10.3) |
| taker had the model's edge, edge > 0.04, TOTAL | 4,957 | 680 | $327,452 | +3.8% (-13.3 to +20.5) |
| maker had the model's edge, edge > 0.04, all | 26,257 | 2,042 | $1,711,331 | -1.7% (-11.9 to +8.1) |
| maker had the model's edge, edge > 0.04, SPREAD | 9,582 | 1,314 | $775,651 | -2.6% (-19.5 to +14.1) |
| maker had the model's edge, edge > 0.04, TOTAL | 12,687 | 1,371 | $701,007 | -3.2% (-15.9 to +10.9) |
| taker had the model's edge, edge > 0.06, all | 5,684 | 478 | $428,437 | +3.0% (-15.8 to +21.4) |
| taker had the model's edge, edge > 0.06, SPREAD | 2,852 | 322 | $220,285 | -5.4% (-29.1 to +19.3) |
| taker had the model's edge, edge > 0.06, TOTAL | 2,560 | 296 | $182,488 | +15.8% (-8.2 to +36.1) |
| maker had the model's edge, edge > 0.06, all | 12,966 | 1,203 | $883,149 | -4.8% (-21.0 to +9.0) |
| maker had the model's edge, edge > 0.06, SPREAD | 4,683 | 691 | $409,999 | -10.1% (-32.6 to +18.9) |
| maker had the model's edge, edge > 0.06, TOTAL | 6,465 | 715 | $374,268 | -2.7% (-22.5 to +19.3) |

## Per market: stake-weighted traded price against the model

| Markets | Count | Matches | Log loss traded price | Log loss model | Model gain (95% CI) | Disagreement slope (95% CI) | Mean gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 15,105 | 2,942 | 0.6758 | 0.6776 | -0.0017 (-0.0041 to +0.0007) | 0.27 (-0.03 to 0.57) | 0.031 |
| FIRST_SET_MONEYLINE | 992 | 992 | 0.6519 | 0.6569 | -0.0050 (-0.0093 to -0.0010) | -0.36 (-1.42 to 0.74) | 0.026 |
| SPREAD | 5,735 | 2,650 | 0.6808 | 0.6803 | +0.0005 (-0.0021 to +0.0031) | 0.54 (0.16 to 0.99) | 0.029 |
| TOTAL | 6,251 | 2,701 | 0.6847 | 0.6888 | -0.0041 (-0.0071 to -0.0011) | 0.12 (-0.20 to 0.40) | 0.034 |
| SET_SPREAD | 1,230 | 1,168 | 0.6400 | 0.6388 | +0.0011 (-0.0028 to +0.0049) | 0.81 (-0.03 to 1.62) | 0.029 |
| TOTAL_SETS | 897 | 897 | 0.6575 | 0.6575 | +0.0000 (-0.0053 to +0.0064) | 1.60 (0.48 to 2.73) | 0.038 |
| Challenger | 4,717 | 1,313 | 0.6815 | 0.6830 | -0.0015 (-0.0048 to +0.0015) | 0.26 (-0.19 to 0.68) | 0.032 |
| tour | 10,388 | 1,629 | 0.6732 | 0.6751 | -0.0019 (-0.0051 to +0.0009) | 0.28 (-0.09 to 0.70) | 0.031 |
