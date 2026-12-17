# Model against Kalshi's pre-match derivative quotes

21,834 Kalshi matches with a winner market; 16,302 linked to a Valuebetennis match the model can price (best of three, Pinnacle close present); 1,230 with a two-sided winner quote 20 minutes before the start that had not moved more than 3 cents in the previous 20 minutes. 4,506 derivative markets with a two-sided quote no wider than 0.10, 2026-10-17 to 2026-12-16.

Pinning variant v3, fitted on 2021-2024 Pinnacle data. The Kalshi winner mid is calibrated with one slope fitted here (1.091; winner log loss 0.5642 raw, 0.5636 calibrated).

Disagreement slope: in a logistic regression of the result on the Kalshi mid and on (model minus mid), both in logits, the weight on the model's disagreement. 0 means the model adds nothing to the Kalshi price; 1 means the model's price should replace it.

| Markets | Count | Matches | Mean spread | Log loss Kalshi mid | Log loss model | Model gain (95% CI) | Disagreement slope (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 4,506 | 1,147 | 0.029 | 0.5836 | 0.6022 | -0.0187 (-0.0264 to -0.0118) | 0.10 (-0.06 to 0.24) |
| set_winner | 1,663 | 1,142 | 0.028 | 0.6229 | 0.6214 | +0.0015 (-0.0003 to +0.0036) | 0.26 (-1.39 to 1.58) |
| set_score | 1,162 | 293 | 0.024 | 0.5247 | 0.5247 | -0.0000 (-0.0028 to +0.0029) | 1.24 (-0.75 to 3.03) |
| total_games | 1,093 | 425 | 0.031 | 0.5752 | 0.5770 | -0.0018 (-0.0106 to +0.0065) | 0.66 (-0.31 to 1.58) |
| game_spread | 588 | 238 | 0.034 | 0.6041 | 0.7479 | -0.1438 (-0.2186 to -0.0745) | -0.02 (-0.19 to 0.17) |
| men | 3,497 | 818 | 0.027 | 0.5821 | 0.6070 | -0.0249 (-0.0362 to -0.0141) | 0.07 (-0.09 to 0.25) |
| women | 1,009 | 329 | 0.032 | 0.5885 | 0.5855 | +0.0030 (-0.0009 to +0.0071) | 2.00 (0.74 to 3.17) |
| spread <= 0.04 | 3,462 | 1,052 | 0.020 | 0.5950 | 0.6079 | -0.0129 (-0.0200 to -0.0058) | 0.24 (0.09 to 0.42) |

## Taking the quote when the model sees an edge after the fee

One contract per market: buy yes at the ask, or no at one minus the bid, when the model's probability beats the price plus the taker fee (0.07 p (1 - p), rounded up to the cent) by more than the threshold. Quote sizes are not in the data, so this says nothing about how much could have been bought.

| Markets | Threshold | Bets | Matches | Mean cost | Won | Profit per contract | Return on cost (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 0.00 | 1,268 | 397 | 0.524 | 0.524 | +0.0009 | +0.002 (-0.055 to +0.060) |
| all | 0.02 | 683 | 248 | 0.477 | 0.464 | -0.0124 | -0.026 (-0.110 to +0.050) |
| all | 0.05 | 374 | 210 | 0.466 | 0.447 | -0.0198 | -0.042 (-0.150 to +0.058) |
| set_winner | 0.00 | 165 | 144 | 0.704 | 0.770 | +0.0655 | +0.093 (+0.016 to +0.173) |
| set_score | 0.00 | 167 | 128 | 0.576 | 0.599 | +0.0223 | +0.039 (-0.090 to +0.189) |
| set_score | 0.02 | 37 | 36 | 0.573 | 0.622 | +0.0489 | +0.085 (-0.193 to +0.326) |
| total_games | 0.00 | 549 | 279 | 0.457 | 0.446 | -0.0103 | -0.022 (-0.138 to +0.086) |
| total_games | 0.02 | 310 | 165 | 0.417 | 0.403 | -0.0135 | -0.032 (-0.200 to +0.134) |
| total_games | 0.05 | 109 | 69 | 0.372 | 0.349 | -0.0237 | -0.064 (-0.375 to +0.192) |
| game_spread | 0.00 | 387 | 220 | 0.519 | 0.499 | -0.0201 | -0.039 (-0.118 to +0.049) |
| game_spread | 0.02 | 323 | 209 | 0.514 | 0.495 | -0.0190 | -0.037 (-0.142 to +0.074) |
| game_spread | 0.05 | 261 | 196 | 0.505 | 0.487 | -0.0184 | -0.036 (-0.161 to +0.088) |
| men | 0.00 | 1,097 | 284 | 0.519 | 0.514 | -0.0051 | -0.010 (-0.077 to +0.064) |
| men | 0.02 | 650 | 227 | 0.479 | 0.458 | -0.0202 | -0.042 (-0.131 to +0.050) |
| men | 0.05 | 366 | 204 | 0.470 | 0.448 | -0.0214 | -0.046 (-0.149 to +0.074) |
| women | 0.00 | 171 | 113 | 0.551 | 0.591 | +0.0396 | +0.072 (-0.069 to +0.207) |
| women | 0.02 | 33 | 21 | 0.435 | 0.576 | +0.1409 | +0.324 (-0.169 to +0.749) |
| spread <= 0.04 | 0.00 | 1,087 | 384 | 0.532 | 0.539 | +0.0075 | +0.014 (-0.047 to +0.079) |
| spread <= 0.04 | 0.02 | 570 | 230 | 0.478 | 0.479 | +0.0009 | +0.002 (-0.085 to +0.091) |
| spread <= 0.04 | 0.05 | 304 | 180 | 0.468 | 0.470 | +0.0023 | +0.005 (-0.118 to +0.115) |
