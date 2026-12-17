"""Price derivatives from the Pinnacle closing moneyline and check them against results.

For every Valuebetennis singles match (best of three, standard deciding set) with a Pinnacle close
and a completed score:
  1. sigma (serve dominance) comes from the filter using only earlier matches
       before the Sackmann cutoff: each player's state as of 16 days before the match
         (Sackmann rows carry the tournament week, not the day, so a lag keeps the match's own
          statistics out of its prediction);
       after the cutoff: the state just before the match.
  2. the pinning layer (tennis.pinning) is fitted on 2021-2024 and frozen;
  3. delta is solved so the model's match-win probability equals the de-vigged close, and first
     set, set score, total games and game handicap follow.

Three variants are scored on the same matches:
  iid      independent points at the price-implied strengths, no player styles
  flat     fitted spread of delta around the price (sd_pin) and level shifts, no player styles
  style    flat plus each player's style from the filter (weight lam)

    python scripts/validate_derivs.py atp
Writes models/pin_<tour>.json, reports/derivs_<tour>.json and reports/derivs_<tour>.md.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis import data as D, filter as F, markov as mk, pinning as PN  # noqa: E402

LAG = 16.0
TOTAL_LINES = [19.5, 20.5, 21.5, 22.5, 23.5, 24.5]
HCAP_LINES = [2.5, 3.5, 4.5, 5.5]
LEVELS = ["ITF", "Challenger", "Tour"]


@njit(cache=True)
def win_many(delta, sigma, sd, best_of, fmt):
    out = np.zeros(delta.shape[0])
    for i in range(delta.shape[0]):
        out[i] = mk.match_win_mix(delta[i], sigma[i], sd[i], best_of[i], fmt[i])
    return out


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def load_params(tour):
    f = pathlib.Path(f"models/filter_{tour}.json")
    if f.exists():
        return np.array(json.loads(f.read_text())["par"]), "tuned"
    return F.DEFAULT.copy(), "default"


def build_validation(tour, par, stream=None, vbt=None):
    if stream is None:
        stream, vbt, _ = D.build(tour)
    arr = F.arrays(stream)
    pred, post, hA, hB, glob, mean, cov = F.fit(par, stream, arr)
    idx = {}
    for s_, i_ in zip(np.concatenate([stream.A.values, stream.B.values]), np.concatenate([stream.iA.values, stream.iB.values])):
        idx[s_] = int(i_)
    # player history, sorted by (player, day)
    pid = np.concatenate([stream.iA.values, stream.iB.values]).astype(np.int64)
    hist = np.vstack([hA, hB])
    upd = np.concatenate([arr["kind"] > 0, arr["kind"] > 0])
    pid, hist = pid[upd], hist[upd]
    order = np.lexsort((hist[:, 8], pid))
    pid, hist = pid[order], hist[order]
    start = np.searchsorted(pid, np.arange(pid.max() + 2))
    gday = stream.day.values

    cut = stream.day.values[stream.src.values == 1].min() if (stream.src.values == 1).any() else np.inf
    v = D.finish(vbt.assign(A=vbt.A.astype(str), B=vbt.B.astype(str)))
    ok = (v.complete.values & (v.nsets.values >= 2) & (v.winA.values >= 0) & np.isfinite(v.oA_close.values)
          & np.isfinite(v.oB_close.values) & (v.oA_close.values > 1.0) & (v.oB_close.values > 1.0))
    v = v[ok].reset_index(drop=True)
    over = 1 / v.oA_close.values + 1 / v.oB_close.values
    v = v[(over > 1.0) & (over < 1.12)].reset_index(drop=True)
    over = 1 / v.oA_close.values + 1 / v.oB_close.values
    n = len(v)
    m = (1 / v.oA_close.values) / over
    sig = np.zeros(n)
    var_sig = np.zeros(n)
    dlt = np.zeros(n)
    var_dlt = np.zeros(n)
    known = np.zeros(n, dtype=np.int64)
    live_row = {vid: i for i, vid in enumerate(stream.vbt_id.values) if vid}
    sd_a, sd_d, q_delta, q_sigma = par[0], par[1], par[2], par[3]
    for i in range(n):
        t, s, l = v.day.values[i], int(v.surf.values[i]), int(v.level.values[i])
        r = live_row.get(v.vbt_id.values[i])
        if r is not None and t >= cut:
            sig[i], var_sig[i] = pred[r, 1], pred[r, 3] - q_sigma ** 2
            sign = 1.0 if stream.A.values[r] == v.A.values[i] else -1.0
            dlt[i], var_dlt[i] = sign * pred[r, 0], pred[r, 2] - q_delta ** 2
            known[i] = 2
            continue
        tq = t - LAG
        g = min(max(np.searchsorted(gday, tq, side="right") - 1, 0), len(gday) - 1)
        sg = glob[g, s] + glob[g, 3 + l]
        vs = 0.0
        dl = 0.0
        vd = 0.0
        for side, key in ((1.0, v.A.values[i]), (-1.0, v.B.values[i])):
            p = idx.get(key)
            row = -1
            if p is not None:
                lo, hi = start[p], start[p + 1]
                j = lo + np.searchsorted(hist[lo:hi, 8], tq, side="right") - 1
                if j >= lo:
                    row = j
            if row >= 0:
                gap = min(t - hist[row, 8], F.MAX_GAP)
                sg += hist[row, 0]
                vs += hist[row, 1] + sd_d ** 2 * gap
                dl += side * hist[row, 2 + s]
                vd += hist[row, 5 + s] + sd_a ** 2 * gap
                known[i] += 1
            else:
                lr = np.log(F.DEFAULT_RANK[l])
                sg += par[9] + par[10] * lr
                vs += par[5]
                dl += side * (par[7] + par[8] * lr)
                vd += par[4] + par[6]
        sig[i], var_sig[i], dlt[i], var_dlt[i] = sg, vs, dl, vd
    v["m"], v["sigma0"], v["var_sigma"], v["delta0"], v["var_delta"], v["known"] = m, sig, var_sig, dlt, var_dlt, known
    v["live"] = v.day.values >= cut
    return v, par


def outcomes(v):
    ga = v[[f"ga{j}" for j in range(5)]].values
    gb = v[[f"gb{j}" for j in range(5)]].values
    tot = (ga + gb).sum(1)
    mar = (ga - gb).sum(1)
    fav = np.where(v.m.values >= 0.5, 1, 0)
    need = v.best_of.values // 2 + 1
    y = {"first_set": (ga[:, 0] > gb[:, 0]).astype(float),
         "straight_sets": (v.nsets.values == need).astype(float),
         "A_2_0": ((v.nsets.values == need) & (v.winA.values == 1)).astype(float)}
    for L in TOTAL_LINES:
        y[f"over_{L}"] = (tot > L).astype(float)
    fm = np.where(fav == 1, mar, -mar)
    for h in HCAP_LINES:
        y[f"fav_-{h}"] = (fm > h).astype(float)
    return y, tot, fav, ((ga[:, 0] + gb[:, 0]) == 13).astype(float)


def market_probs(cal, v, base, fav, chunk=15000):
    """[P(A wins set 1), P(straight sets), P(A 2-0), P(over L)..., P(fav covers -h)..., E total, P(set 1 tiebreak)]."""
    n = len(v)
    k = 3 + len(TOTAL_LINES) + len(HCAP_LINES) + 2
    out = np.zeros((n, k))
    tg = np.arange(mk.TMAX + 1)
    mg = np.arange(2 * mk.GMAX + 1) - mk.MOFF
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        par, sets, total, margin, first = PN.price_many(
            cal, v.m.values[sl], v.sigma0.values[sl], base[sl], v.level.values[sl].astype(np.int64),
            v.best_of.values[sl].astype(np.int64), v.final_fmt.values[sl].astype(np.int64))
        out[sl, 0] = first[:, :7].sum(1)
        out[sl, 1] = sets[:, 2 * 4 + 0] + sets[:, 0 * 4 + 2]
        out[sl, 2] = sets[:, 2 * 4 + 0]
        c = 3
        for L in TOTAL_LINES:
            out[sl, c] = total[:, tg > L].sum(1)
            c += 1
        f = fav[sl]
        for h in HCAP_LINES:
            out[sl, c] = np.where(f == 1, margin[:, mg > h].sum(1), margin[:, mg < -h].sum(1))
            c += 1
        out[sl, c] = (total * tg).sum(1)
        out[sl, c + 1] = first[:, 6] + first[:, 13]
    return out


def cal_slope(p, y):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    b = np.array([0.0, 1.0])
    X = np.column_stack([np.ones_like(z), z])
    for _ in range(25):
        mu = 1 / (1 + np.exp(-(X @ b)))
        b = b + np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(2), X.T @ (y - mu))
    return float(b[1])


def section(label, mask, jl, P, y, names, tot, tb1):
    out = {"label": label, "n": int(mask.sum()), "joint": {}, "markets": {}}
    for a in jl:
        out["joint"][a] = float(jl[a][mask].mean())
    for a, b in (("iid", "flat"), ("flat", "style")):
        d = jl[b][mask] - jl[a][mask]
        out["joint"][f"{b}_minus_{a}"] = float(d.mean())
        out["joint"][f"{b}_minus_{a}_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    for j, k in enumerate(names):
        yy = y[k][mask]
        ll = {a: logloss(P[a][mask, j], yy) for a in P}
        d = ll["flat"] - ll["style"]
        out["markets"][k] = {"happened": float(yy.mean()), "model": float(P["style"][mask, j].mean()),
                             "ll_iid": float(ll["iid"].mean()), "ll_flat": float(ll["flat"].mean()),
                             "ll_style": float(ll["style"].mean()), "style_gain": float(d.mean()),
                             "style_gain_se": float(d.std(ddof=1) / np.sqrt(len(d))),
                             "slope": cal_slope(P["style"][mask, j], yy)}
    k = len(names)
    out["total_games"] = {"actual": float(tot[mask].mean()), **{a: float(P[a][mask, k].mean()) for a in P},
                          **{f"rmse_{a}": float(np.sqrt(((tot[mask] - P[a][mask, k]) ** 2).mean())) for a in P}}
    out["set1_tiebreak"] = {"actual": float(tb1[mask].mean()), **{a: float(P[a][mask, k + 1].mean()) for a in P}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tour")
    ap.add_argument("--stream", default="")
    ap.add_argument("--vbt", default="")
    ap.add_argument("--train-n", type=int, default=14000)
    ap.add_argument("--reuse-pin", action="store_true", help="use models/pin_<tour>.json instead of refitting")
    a = ap.parse_args()
    par, which = load_params(a.tour)
    t0 = time.time()
    stream = pd.read_parquet(a.stream) if a.stream else None
    vbt = pd.read_parquet(a.vbt) if a.vbt else None
    v, par = build_validation(a.tour, par, stream, vbt)
    v = v[(v.final_fmt != 2) & (v.best_of == 3)].reset_index(drop=True)
    yr = v.t.dt.year.values
    train = (yr <= 2024) & ~v.live.values
    hold_lag = (yr >= 2025) & ~v.live.values
    live = v.live.values
    print(len(v), "matches;", which, "filter parameters; train", train.sum(), "holdout", hold_lag.sum(), "live", live.sum(), flush=True)
    bt = v[train].groupby(["surf", "level"]).sigma0.mean()
    base = np.array([bt.get((s_, l_), v.sigma0[train].mean()) for s_, l_ in zip(v.surf.values, v.level.values)])
    lvl = v.level.values.astype(np.int64)
    bo = v.best_of.values.astype(np.int64)
    fmt = v.final_fmt.values.astype(np.int64)
    ga = v[[f"ga{j}" for j in range(5)]].values.astype(np.int64)
    gb = v[[f"gb{j}" for j in range(5)]].values.astype(np.int64)
    ns = v.nsets.values.astype(np.int64)
    rng = np.random.default_rng(1)
    sub = rng.choice(np.where(train)[0], size=min(a.train_n, int(train.sum())), replace=False)
    args = lambda ix: (v.m.values[ix], v.sigma0.values[ix], base[ix], lvl[ix], bo[ix], fmt[ix], ga[ix], gb[ix], ns[ix])  # noqa: E731
    pin_file = pathlib.Path(f"models/pin_{a.tour}.json")
    if a.reuse_pin and pin_file.exists():
        saved = json.loads(pin_file.read_text())
        cal_flat, cal_style = np.array(saved["flat"]), np.array(saved["style"])
    else:
        cal_flat, f_flat = PN.fit(*args(sub), free_lam=False)
        print("flat  ", np.round(cal_flat, 3).tolist(), round(f_flat, 5), round(time.time() - t0), "s", flush=True)
        cal_style, f_style = PN.fit(*args(sub), free_lam=True, x0=np.r_[cal_flat[:6], 0.7, cal_flat[7]])
        print("style ", np.round(cal_style, 3).tolist(), round(f_style, 5), round(time.time() - t0), "s", flush=True)
    cals = {"iid": np.array([0, 0, 0, 0, 0, 0, 0, 0.0]), "flat": cal_flat, "style": cal_style}
    allix = np.arange(len(v))
    jl = {k: PN.loglik_many(c, *args(allix)) for k, c in cals.items()}
    y, tot, fav, tb1 = outcomes(v)
    names = list(y.keys())
    P = {k: market_probs(c, v, base, fav) for k, c in cals.items()}
    print("priced", round(time.time() - t0), "s", flush=True)
    report = {"tour": a.tour, "filter_parameters": which, "filter_par": dict(zip(F.PARAM_NAMES, np.round(par, 5).tolist())),
              "pin_flat": dict(zip(PN.CAL_NAMES, np.round(cal_flat, 4).tolist())),
              "pin_style": dict(zip(PN.CAL_NAMES, np.round(cal_style, 4).tolist())),
              "base_sigma": {f"{s_}_{l_}": round(float(x), 4) for (s_, l_), x in bt.items()},
              "fit_on": f"{len(sub):,} matches sampled from 2021-2024", "sections": []}
    for label, mask in (("2021-2024 (fitted on a sample of these)", train), ("2025 to June 2026, state 16 days old", hold_lag),
                        ("after June 2026, live state, scores-only updates", live)):
        for lv in (None, 0, 1, 2):
            mm = mask if lv is None else mask & (lvl == lv)
            if mm.sum() >= 300:
                report["sections"].append(section(label + ("" if lv is None else f" | {LEVELS[lv]}"), mm, jl, P, y, names, tot, tb1))
    # where the misfit sits: holdout matches by the favourite's price
    favp = np.maximum(v.m.values, 1 - v.m.values)
    kk = len(names)
    j_ss, j_o = names.index("straight_sets"), names.index("over_21.5")
    buckets = []
    hold_all = hold_lag | live
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        mm = hold_all & (favp >= lo) & (favp < hi)
        if mm.sum() < 200:
            continue
        buckets.append({"fav_price": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": int(mm.sum()),
                        "straight_actual": float(y["straight_sets"][mm].mean()), "straight_model": float(P["style"][mm, j_ss].mean()),
                        "over21_actual": float(y["over_21.5"][mm].mean()), "over21_model": float(P["style"][mm, j_o].mean()),
                        "games_actual": float(tot[mm].mean()), "games_model": float(P["style"][mm, kk].mean())})
    report["by_price"] = buckets
    sd = np.sqrt(np.maximum(v.var_delta.values, 0) + par[2] ** 2)
    pm = win_many(v.delta0.values, v.sigma0.values, sd, bo, fmt)
    yA = v.winA.values.astype(float)
    ml = []
    for label, mask in (("2025 to June 2026, state 16 days old", hold_lag), ("after June 2026, live state", live)):
        for lv in (None, 0, 1, 2):
            mm = (mask if lv is None else mask & (lvl == lv)) & (v.known.values >= 2)
            if mm.sum() >= 300:
                ml.append({"label": label + ("" if lv is None else f" | {LEVELS[lv]}"), "n": int(mm.sum()),
                           "ll_model": float(logloss(pm[mm], yA[mm]).mean()), "ll_pinnacle": float(logloss(v.m.values[mm], yA[mm]).mean())})
    report["moneyline"] = ml
    pathlib.Path("reports").mkdir(exist_ok=True)
    pathlib.Path("models").mkdir(exist_ok=True)
    pathlib.Path(f"models/pin_{a.tour}.json").write_text(json.dumps(
        {"names": PN.CAL_NAMES, "style": cal_style.tolist(), "flat": cal_flat.tolist(), "base_sigma": report["base_sigma"],
         "fit_on": report["fit_on"]}, indent=1))
    pathlib.Path(f"reports/derivs_{a.tour}.json").write_text(json.dumps(report, indent=1))
    L = [f"# Derivatives priced off the Pinnacle close: {a.tour.upper()}", "",
         f"Filter parameters: {which}. Pinning layer fitted on {report['fit_on']}, then frozen.", "",
         "Pinning parameters (style variant): " + ", ".join(f"{k} {x:.3f}" for k, x in report["pin_style"].items()), ""]
    for s_ in report["sections"]:
        j = s_["joint"]
        L += [f"## {s_['label']} ({s_['n']:,} matches)", "",
              f"Log likelihood of the full set scores per match: iid {j['iid']:.4f}, flat {j['flat']:.4f}, style {j['style']:.4f}. "
              f"Flat over iid {j['flat_minus_iid']:+.4f} (se {j['flat_minus_iid_se']:.4f}); "
              f"style over flat {j['style_minus_flat']:+.4f} (se {j['style_minus_flat_se']:.4f}).", "",
              "| Market | Happened | Model | Log loss iid | flat | style | Style gain (se) | Slope |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, r in s_["markets"].items():
            L.append(f"| {k} | {r['happened']:.3f} | {r['model']:.3f} | {r['ll_iid']:.4f} | {r['ll_flat']:.4f} | {r['ll_style']:.4f} | "
                     f"{r['style_gain']:+.4f} ({r['style_gain_se']:.4f}) | {r['slope']:.2f} |")
        tg, tb = s_["total_games"], s_["set1_tiebreak"]
        L += ["", f"Total games: actual {tg['actual']:.2f}; iid {tg['iid']:.2f}, flat {tg['flat']:.2f}, style {tg['style']:.2f} "
                  f"(rmse {tg['rmse_iid']:.2f} / {tg['rmse_flat']:.2f} / {tg['rmse_style']:.2f}). "
                  f"First-set tiebreak: actual {tb['actual']:.3f}, style {tb['style']:.3f}.", ""]
    L += ["## Holdout (2025 on) by the favourite's de-vigged price, style variant", "",
          "| Favourite | Matches | Straight sets actual | model | Over 21.5 actual | model | Games actual | model |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b_ in buckets:
        L.append(f"| {b_['fav_price']} | {b_['n']:,} | {b_['straight_actual']:.3f} | {b_['straight_model']:.3f} | {b_['over21_actual']:.3f} | "
                 f"{b_['over21_model']:.3f} | {b_['games_actual']:.2f} | {b_['games_model']:.2f} |")
    L.append("")
    L += ["## The filter's own moneyline against Pinnacle", "", "| Sample | Matches | Log loss model | Log loss Pinnacle |", "|---|---:|---:|---:|"]
    for r in ml:
        L.append(f"| {r['label']} | {r['n']:,} | {r['ll_model']:.4f} | {r['ll_pinnacle']:.4f} |")
    pathlib.Path(f"reports/derivs_{a.tour}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
