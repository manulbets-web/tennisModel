"""Tune the filter's hyperparameters by one-step-ahead log evidence.

Train window 2020-2024 (2018-19 is burn-in), report 2025 to the Sackmann cutoff as holdout.
    python scripts/tune_filter.py atp --maxfev 220
Writes models/filter_<tour>.json.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis import data as D, filter as F  # noqa: E402

POS = [0, 1, 2, 3, 4, 5, 6, 11]      # positive parameters, tuned in logs
TUNE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tour")
    ap.add_argument("--maxfev", type=int, default=220)
    ap.add_argument("--stream", default="")
    a = ap.parse_args()
    d = pd.read_parquet(a.stream) if a.stream else D.build(a.tour)[0]
    arr = F.arrays(d)
    yr = d.t.dt.year.values
    train = (yr >= 2020) & (yr <= 2024) & (arr["kind"] > 0)
    hold = (yr >= 2025) & (d.src.values == 0) & (arr["kind"] > 0)

    def unpack(z):
        par = F.DEFAULT.copy()
        for k, i in enumerate(TUNE):
            par[i] = np.exp(z[k]) if i in POS else z[k]
        return par

    z0 = np.array([np.log(F.DEFAULT[i]) if i in POS else F.DEFAULT[i] for i in TUNE])
    best = {"f": np.inf}
    t0 = time.time()
    count = [0]

    def obj(z):
        par = unpack(z)
        pred = F.fit(par, d, arr)[0]
        f = -pred[train, 5].mean()
        if not np.isfinite(f):
            f = 1e6
        count[0] += 1
        if f < best["f"]:
            best.update(f=f, par=par.tolist(), hold=float(-pred[hold, 5].mean()))
            print(count[0], round(time.time() - t0), "s  train", round(f, 5), "holdout", round(best["hold"], 5),
                  np.round(par, 4).tolist(), flush=True)
        return f

    f_default = obj(z0)
    hold_default = best["hold"]
    step = np.array([0.35 if i in POS else 0.15 for i in TUNE])
    sim = np.vstack([z0] + [z0 + step * np.eye(len(z0))[k] for k in range(len(z0))])
    minimize(obj, z0, method="Nelder-Mead", options={"maxfev": a.maxfev, "initial_simplex": sim, "xatol": 1e-3, "fatol": 1e-6})
    out = {"tour": a.tour, "names": F.PARAM_NAMES, "par": best["par"], "train_nll": best["f"], "holdout_nll": best["hold"],
           "default_train_nll": f_default, "default_holdout_nll": hold_default, "evals": count[0],
           "train": "2020-2024", "holdout": "2025 to June 2026", "rows_train": int(train.sum()), "rows_holdout": int(hold.sum())}
    pathlib.Path("models").mkdir(exist_ok=True)
    pathlib.Path(f"models/filter_{a.tour}.json").write_text(json.dumps(out, indent=1))
    print("done", json.dumps(out)[:400], flush=True)


if __name__ == "__main__":
    main()
