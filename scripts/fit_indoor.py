"""Add an indoor-hard term to the pinning layer: one number, fitted on 2021-2024 with every
other v3 parameter held, checked on 2025 on. Writes it into models/pin_<tour>.json as v4.

    python scripts/fit_indoor.py atp
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import validate_derivs as V  # noqa: E402
from tennis import pinning as PN  # noqa: E402

tour = sys.argv[1]
par, _ = V.load_params(tour)
v, _ = V.build_validation(tour, par)
v = v[(v.final_fmt != 2) & (v.best_of == 3)].reset_index(drop=True)
pin_file = pathlib.Path(f"models/pin_{tour}.json")
pin = json.loads(pin_file.read_text())
bs = pin["base_sigma"]
base = np.array([bs.get(f"{s_}_{l_}", np.mean(list(bs.values()))) for s_, l_ in zip(v.surf.values, v.level.values)])
beta = np.array(pin["price_beta_pinnacle"])
lvl = v.level.values.astype(np.int64)
m = 1 / (1 + np.exp(-beta[lvl] * np.log(v.m.values / (1 - v.m.values))))
ga = v[[f"ga{j}" for j in range(5)]].values.astype(np.int64)
gb = v[[f"gb{j}" for j in range(5)]].values.astype(np.int64)
ind = v.indoor.values.astype(np.float64)
args = lambda ix: (m[ix], v.sigma0.values[ix], base[ix], lvl[ix], v.best_of.values[ix].astype(np.int64),  # noqa: E731
                   v.final_fmt.values[ix].astype(np.int64), ga[ix], gb[ix], v.nsets.values[ix].astype(np.int64), ind[ix])
yr = v.t.dt.year.values
tr = np.where((yr <= 2024) & v.indoor.values)[0]
ho = np.where((yr >= 2025) & v.indoor.values)[0]
v3 = PN.pad(pin["v3"])


def nll(x, ix):
    c = v3.copy()
    c[9] = x
    return -PN.loglik_many(c, *args(ix)).mean()


r = minimize_scalar(lambda x: nll(x, tr), bounds=(-0.3, 0.5), method="bounded", options={"xatol": 2e-3})
v4 = v3.copy()
v4[9] = r.x
d = PN.loglik_many(v4, *args(ho)) - PN.loglik_many(v3, *args(ho))
out = {"shift_indoor": float(r.x), "train_indoor_matches": int(len(tr)), "train_gain": float(nll(0.0, tr) - r.fun),
       "holdout_indoor_matches": int(len(ho)), "holdout_gain": float(d.mean()), "holdout_gain_se": float(d.std(ddof=1) / np.sqrt(len(d)))}
pin["v4"] = v4.tolist()
pin["names"] = PN.CAL_NAMES
pin["v4_indoor_fit"] = out
pin_file.write_text(json.dumps(pin, indent=1))
print(tour, out)
