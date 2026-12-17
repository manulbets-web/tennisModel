# Model against Kalshi's pre-match derivative quotes

21,834 Kalshi matches with a winner market; 16,302 linked to a Valuebetennis match the model can price (best of three, Pinnacle close present); 4,593 with a two-sided winner quote 20 minutes before the start that had not moved more than 3 cents in the previous 20 minutes. 17,756 derivative markets with a two-sided quote no wider than 0.10, 2026-02-19 to 2026-12-16.

Pinning variant v4, fitted on 2021-2024 Pinnacle data. The Kalshi winner mid is calibrated with one slope fitted here (1.024; winner log loss 0.5851 raw, 0.5850 calibrated).

Disagreement slope: in a logistic regression of the result on the Kalshi mid and on (model minus mid), both in logits, the weight on the model's disagreement. 0 means the model adds nothing to the Kalshi price; 1 means the model's price should replace it.

| Markets | Count | Matches | Mean spread | Yes happened | Kalshi mid | Model | Log loss Kalshi mid | Log loss model | Model gain (95% CI) | Disagreement slope (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 17,756 | 4,180 | 0.033 | 0.427 | 0.423 | 0.422 | 0.5876 | 0.5888 | -0.0013 (-0.0024 to -0.0001) | 0.18 (-0.13 to 0.47) |
| set_winner | 6,467 | 4,070 | 0.035 | 0.518 | 0.513 | 0.514 | 0.6301 | 0.6300 | +0.0001 (-0.0010 to +0.0010) | 0.62 (-0.05 to 1.19) |
| set_score | 5,262 | 1,445 | 0.033 | 0.252 | 0.249 | 0.251 | 0.5144 | 0.5152 | -0.0008 (-0.0025 to +0.0007) | 0.15 (-0.43 to 0.82) |
| total_games | 3,714 | 2,069 | 0.030 | 0.528 | 0.523 | 0.504 | 0.5964 | 0.5997 | -0.0033 (-0.0066 to +0.0003) | 0.30 (-0.18 to 0.75) |
| game_spread | 2,313 | 1,310 | 0.031 | 0.412 | 0.408 | 0.423 | 0.6210 | 0.6238 | -0.0028 (-0.0054 to +0.0007) | -0.13 (-0.78 to 0.60) |
| men | 12,774 | 2,451 | 0.033 | 0.404 | 0.399 | 0.399 | 0.5847 | 0.5863 | -0.0016 (-0.0034 to -0.0001) | 0.12 (-0.29 to 0.54) |
| women | 4,982 | 1,729 | 0.033 | 0.486 | 0.486 | 0.482 | 0.5950 | 0.5953 | -0.0003 (-0.0021 to +0.0015) | 0.37 (-0.26 to 0.97) |
| Challenger set winner | 616 | 597 | 0.024 | 0.502 | 0.495 | 0.495 | 0.6105 | 0.6092 | +0.0013 (-0.0016 to +0.0038) | 1.29 (-0.99 to 3.77) |
| spread <= 0.04 | 12,349 | 3,377 | 0.020 | 0.426 | 0.423 | 0.421 | 0.5936 | 0.5954 | -0.0018 (-0.0033 to -0.0004) | -0.04 (-0.48 to 0.37) |
| since October | 6,658 | 1,438 | 0.028 | 0.434 | 0.428 | 0.425 | 0.5833 | 0.5845 | -0.0011 (-0.0032 to +0.0008) | 0.15 (-0.54 to 0.79) |

## Taking the quote when the model sees an edge after the fee

One contract per market: buy yes at the ask, or no at one minus the bid, when the model's probability beats the price plus the taker fee (0.07 p (1 - p), rounded up to the cent) by more than the threshold. Quote sizes are not in the data, so this says nothing about how much could have been bought.

| Markets | Threshold | Bets | Matches | Mean cost | Won | Profit per contract | Return on cost (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 0.00 | 2,766 | 1,339 | 0.508 | 0.484 | -0.0242 | -0.048 (-0.091 to -0.008) |
| all | 0.02 | 938 | 560 | 0.452 | 0.425 | -0.0266 | -0.059 (-0.130 to +0.018) |
| all | 0.05 | 245 | 181 | 0.414 | 0.384 | -0.0299 | -0.072 (-0.210 to +0.066) |
| set_winner | 0.00 | 351 | 313 | 0.654 | 0.667 | +0.0123 | +0.019 (-0.052 to +0.078) |
| set_winner | 0.02 | 46 | 44 | 0.607 | 0.609 | +0.0013 | +0.002 (-0.201 to +0.187) |
| set_score | 0.00 | 560 | 411 | 0.562 | 0.564 | +0.0027 | +0.005 (-0.056 to +0.069) |
| set_score | 0.02 | 82 | 73 | 0.530 | 0.524 | -0.0052 | -0.010 (-0.220 to +0.200) |
| total_games | 0.00 | 1,314 | 973 | 0.477 | 0.448 | -0.0285 | -0.060 (-0.119 to +0.000) |
| total_games | 0.02 | 574 | 446 | 0.442 | 0.427 | -0.0153 | -0.035 (-0.117 to +0.060) |
| total_games | 0.05 | 153 | 132 | 0.392 | 0.379 | -0.0124 | -0.032 (-0.194 to +0.174) |
| game_spread | 0.00 | 541 | 459 | 0.435 | 0.370 | -0.0651 | -0.150 (-0.232 to -0.065) |
| game_spread | 0.02 | 236 | 212 | 0.419 | 0.352 | -0.0672 | -0.160 (-0.282 to -0.016) |
| game_spread | 0.05 | 65 | 64 | 0.422 | 0.354 | -0.0682 | -0.162 (-0.431 to +0.135) |
| men | 0.00 | 2,132 | 950 | 0.490 | 0.457 | -0.0332 | -0.068 (-0.123 to -0.019) |
| men | 0.02 | 795 | 462 | 0.442 | 0.404 | -0.0380 | -0.086 (-0.179 to +0.005) |
| men | 0.05 | 209 | 150 | 0.402 | 0.364 | -0.0380 | -0.095 (-0.275 to +0.083) |
| women | 0.00 | 634 | 389 | 0.568 | 0.574 | +0.0060 | +0.011 (-0.067 to +0.089) |
| women | 0.02 | 143 | 98 | 0.509 | 0.545 | +0.0365 | +0.072 (-0.139 to +0.257) |
| women | 0.05 | 36 | 31 | 0.483 | 0.500 | +0.0169 | +0.035 (-0.300 to +0.393) |
| spread <= 0.04 | 0.00 | 2,461 | 1,239 | 0.514 | 0.488 | -0.0259 | -0.050 (-0.096 to -0.007) |
| spread <= 0.04 | 0.02 | 840 | 513 | 0.461 | 0.438 | -0.0233 | -0.050 (-0.134 to +0.030) |
| spread <= 0.04 | 0.05 | 205 | 159 | 0.415 | 0.395 | -0.0198 | -0.048 (-0.221 to +0.129) |
| since October | 0.00 | 983 | 429 | 0.454 | 0.418 | -0.0360 | -0.079 (-0.165 to +0.005) |
| since October | 0.02 | 381 | 192 | 0.398 | 0.381 | -0.0169 | -0.043 (-0.167 to +0.108) |
| since October | 0.05 | 98 | 67 | 0.350 | 0.347 | -0.0031 | -0.009 (-0.244 to +0.267) |
