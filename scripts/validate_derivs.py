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

Variants scored on the same matches:
  iid      independent points at the price-implied strengths, no player styles
  v1       fitted spread of delta around the price, level shifts, player styles (first version)
  v2       v1 refitted with set-to-set carry-over
  v3       v2 refitted on a calibrated price: logit m' = beta[level] * logit m, beta fitted on
           2021-2024 match winners (proportional de-vigging understates favourites)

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
    fa = fav == 1
    won = np.where(fa, v.winA.values == 1, v.winA.values == 0)
    straight = v.nsets.values == need
    y = {"first_set": (ga[:, 0] > gb[:, 0]).astype(float),
         "second_set": (ga[:, 1] > gb[:, 1]).astype(float),
         "straight_sets": straight.astype(float),
         "fav_2_0": (won & straight).astype(float), "fav_2_1": (won & ~straight).astype(float),
         "dog_2_1": (~won & ~straight).astype(float), "dog_2_0": (~won & straight).astype(float)}
    for L in TOTAL_LINES:
        y[f"over_{L}"] = (tot > L).astype(float)
    fm = np.where(fav == 1, mar, -mar)
    for h in HCAP_LINES:
        y[f"fav_-{h}"] = (fm > h).astype(float)
    return y, tot, fav, ((ga[:, 0] + gb[:, 0]) == 13).astype(float)


def market_probs(cal, v, base, fav, m, chunk=15000):
    n = len(v)
    k = 7 + len(TOTAL_LINES) + len(HCAP_LINES) + 2
    out = np.zeros((n, k))
    tg = np.arange(mk.TMAX + 1)
    mg = np.arange(2 * mk.GMAX + 1) - mk.MOFF
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        par, sets, total, margin, first, set_a = PN.price_many(
            cal, m[sl], v.sigma0.values[sl], base[sl], v.level.values[sl].astype(np.int64),
            v.best_of.values[sl].astype(np.int64), v.final_fmt.values[sl].astype(np.int64), v.indoor.values[sl].astype(np.float64))
        f = fav[sl] == 1
        a20, a21, b21, b20 = sets[:, 8], sets[:, 9], sets[:, 6], sets[:, 2]     # sets[sA * 4 + sB]
        out[sl, 0] = first[:, :7].sum(1)
        out[sl, 1] = set_a[:, 1]
        out[sl, 2] = a20 + b20
        out[sl, 3] = np.where(f, a20, b20)
        out[sl, 4] = np.where(f, a21, b21)
        out[sl, 5] = np.where(f, b21, a21)
        out[sl, 6] = np.where(f, b20, a20)
        c = 7
        for L in TOTAL_LINES:
            out[sl, c] = total[:, tg > L].sum(1)
            c += 1
        for h in HCAP_LINES:
            out[sl, c] = np.where(f, margin[:, mg > h].sum(1), margin[:, mg < -h].sum(1))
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
    order = list(P)
    last = order[-1]
    out = {"label": label, "n": int(mask.sum()), "joint": {}, "markets": {}}
    for a in order:
        out["joint"][a] = float(jl[a][mask].mean())
    for a, b in zip(order[:-1], order[1:]):
        d = jl[b][mask] - jl[a][mask]
        out["joint"][f"{b}_minus_{a}"] = float(d.mean())
        out["joint"][f"{b}_minus_{a}_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    for j, k in enumerate(names):
        yy = y[k][mask]
        r = {"happened": float(yy.mean())}
        for a in order:
            r[f"p_{a}"] = float(P[a][mask, j].mean())
            r[f"ll_{a}"] = float(logloss(P[a][mask, j], yy).mean())
        d = logloss(P[order[-2]][mask, j], yy) - logloss(P[last][mask, j], yy)
        r["gain"] = float(d.mean())
        r["gain_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        r["slope"] = cal_slope(P[last][mask, j], yy)
        out["markets"][k] = r
    k = len(names)
    out["total_games"] = {"actual": float(tot[mask].mean()), **{a: float(P[a][mask, k].mean()) for a in order}}
    out["set1_tiebreak"] = {"actual": float(tb1[mask].mean()), **{a: float(P[a][mask, k + 1].mean()) for a in order}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tour")
    ap.add_argument("--stream", default="")
    ap.add_argument("--vbt", default="")
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--maxfev", type=int, default=200)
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
    # price calibration: favourites win more often than the proportionally de-vigged price says
    z = np.log(v.m.values / (1 - v.m.values))
    yA = (v.winA.values == 1).astype(float)
    beta = np.ones(3)
    for lv in range(3):
        mm = train & (lvl == lv)
        b = 1.0
        for _ in range(40):
            mu = 1 / (1 + np.exp(-b * z[mm]))
            b += (z[mm] * (yA[mm] - mu)).sum() / (z[mm] ** 2 * mu * (1 - mu)).sum()
        beta[lv] = b
    m_raw = v.m.values
    m_cal = 1 / (1 + np.exp(-beta[lvl] * z))
    print("price beta by level", np.round(beta, 3).tolist(), flush=True)
    ind = v.indoor.values.astype(np.float64)
    args = lambda ix, m=m_raw: (m[ix], v.sigma0.values[ix], base[ix], lvl[ix], bo[ix], fmt[ix], ga[ix], gb[ix], ns[ix], ind[ix])  # noqa: E731
    pin_file = pathlib.Path(f"models/pin_{a.tour}.json")
    saved = json.loads(pin_file.read_text()) if pin_file.exists() else {}
    v1 = PN.pad(saved["v1"])
    v2 = PN.pad(saved["v2"])
    if a.reuse_pin and "v3" in saved:
        v3 = PN.pad(saved["v3"])
    else:
        v3, f3 = PN.fit(*args(sub, m_cal), x0=v2, maxfev=a.maxfev)
        print("v3 ", dict(zip(PN.CAL_NAMES, np.round(v3, 3).tolist())), round(f3, 5), round(time.time() - t0), "s", flush=True)
    cals = {"iid": np.zeros(len(PN.CAL_NAMES)), "v1": v1, "v2": v2, "v3": v3}
    ms = {"iid": m_raw, "v1": m_raw, "v2": m_raw, "v3": m_cal}
    allix = np.arange(len(v))
    jl = {k: PN.loglik_many(c, *args(allix, ms[k])) for k, c in cals.items()}
    y, tot, fav, tb1 = outcomes(v)
    names = list(y.keys())
    P = {k: market_probs(c, v, base, fav, ms[k]) for k, c in cals.items()}
    print("priced", round(time.time() - t0), "s", flush=True)
    report = {"tour": a.tour, "filter_parameters": which, "filter_par": dict(zip(F.PARAM_NAMES, np.round(par, 5).tolist())),
              "pin_v1": dict(zip(PN.CAL_NAMES, np.round(v1, 4).tolist())), "pin_v2": dict(zip(PN.CAL_NAMES, np.round(v2, 4).tolist())),
              "pin_v3": dict(zip(PN.CAL_NAMES, np.round(v3, 4).tolist())), "price_beta_pinnacle": np.round(beta, 4).tolist(),
              "base_sigma": {f"{s_}_{l_}": round(float(x), 4) for (s_, l_), x in bt.items()},
              "fit_on": f"{len(sub):,} matches sampled from 2021-2024", "sections": []}
    for label, mask in (("2021-2024 (fitted on a sample of these)", train), ("2025 to June 2026, state 16 days old", hold_lag),
                        ("after June 2026, live state, scores-only updates", live)):
        for lv in (None, 0, 1, 2):
            mm = mask if lv is None else mask & (lvl == lv)
            if mm.sum() >= 300:
                report["sections"].append(section(label + ("" if lv is None else f" | {LEVELS[lv]}"), mm, jl, P, y, names, tot, tb1))
    favp = np.maximum(v.m.values, 1 - v.m.values)
    kk = len(names)
    j_ss, j_o, j_f = names.index("straight_sets"), names.index("over_21.5"), names.index("first_set")
    fs_fav = np.where(fav == 1, y["first_set"], 1 - y["first_set"])
    buckets = []
    hold_all = hold_lag | live
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        mm = hold_all & (favp >= lo) & (favp < hi)
        if mm.sum() < 200:
            continue
        b_ = {"fav_price": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": int(mm.sum()),
              "straight_actual": float(y["straight_sets"][mm].mean()), "over21_actual": float(y["over_21.5"][mm].mean()),
              "games_actual": float(tot[mm].mean()), "fav_set1_actual": float(fs_fav[mm].mean())}
        for c in ("v1", "v2", "v3"):
            b_[f"straight_{c}"] = float(P[c][mm, j_ss].mean())
            b_[f"over21_{c}"] = float(P[c][mm, j_o].mean())
            b_[f"games_{c}"] = float(P[c][mm, kk].mean())
            b_[f"fav_set1_{c}"] = float(np.where(fav[mm] == 1, P[c][mm, j_f], 1 - P[c][mm, j_f]).mean())
        buckets.append(b_)
    report["by_price"] = buckets
    pathlib.Path("reports").mkdir(exist_ok=True)
    pathlib.Path("models").mkdir(exist_ok=True)
    pin_file.write_text(json.dumps({"names": PN.CAL_NAMES, "v3": v3.tolist(), "price_beta_pinnacle": beta.tolist(), "v2": v2.tolist(),
                                    "v1": v1.tolist(), "base_sigma": report["base_sigma"], "fit_on": report["fit_on"],
                                    "flat_v1": saved.get("flat_v1")}, indent=1))
    pathlib.Path(f"reports/derivs_{a.tour}.json").write_text(json.dumps(report, indent=1))
    L = [f"# Derivatives priced off the Pinnacle close: {a.tour.upper()}", "",
         f"Filter parameters: {which}. Pinning layer fitted on {report['fit_on']}, then frozen.", "",
         "Variants: iid (independent points); v1 (spread around the price, level shifts, player styles); v2 (v1 plus set-to-set "
         "carry-over); v3 (v2 on a calibrated price, beta by level " + ", ".join(f"{x:.3f}" for x in beta) + ").", ""]
    for c in ("v1", "v2", "v3"):
        L += [f"{c}: " + ", ".join(f"{k} {x:.3f}" for k, x in report[f"pin_{c}"].items()), ""]
    for s_ in report["sections"]:
        j = s_["joint"]
        L += [f"## {s_['label']} ({s_['n']:,} matches)", "",
              f"Log likelihood of the full set scores per match: iid {j['iid']:.4f}, v1 {j['v1']:.4f}, v2 {j['v2']:.4f}, v3 {j['v3']:.4f}. "
              f"v1 over iid {j['v1_minus_iid']:+.4f} (se {j['v1_minus_iid_se']:.4f}); v2 over v1 {j['v2_minus_v1']:+.4f} "
              f"(se {j['v2_minus_v1_se']:.4f}); v3 over v2 {j['v3_minus_v2']:+.4f} (se {j['v3_minus_v2_se']:.4f}).", "",
              "| Market | Happened | v1 says | v2 says | v3 says | Log loss iid | v1 | v2 | v3 | v3 slope |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, r in s_["markets"].items():
            L.append(f"| {k} | {r['happened']:.3f} | {r['p_v1']:.3f} | {r['p_v2']:.3f} | {r['p_v3']:.3f} | {r['ll_iid']:.4f} | {r['ll_v1']:.4f} | "
                     f"{r['ll_v2']:.4f} | {r['ll_v3']:.4f} | {r['slope']:.2f} |")
        tg, tb = s_["total_games"], s_["set1_tiebreak"]
        L += ["", f"Total games: actual {tg['actual']:.2f}; iid {tg['iid']:.2f}, v1 {tg['v1']:.2f}, v2 {tg['v2']:.2f}, v3 {tg['v3']:.2f}. "
                  f"First-set tiebreak: actual {tb['actual']:.3f}, v1 {tb['v1']:.3f}, v2 {tb['v2']:.3f}, v3 {tb['v3']:.3f}.", ""]
    L += ["## Holdout (2025 on) by the favourite's de-vigged price", "",
          "| Favourite | Matches | Straight sets actual | v1 | v3 | Fav wins set 1 actual | v1 | v3 | Over 21.5 actual | v1 | v3 | Games actual | v1 | v3 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b_ in buckets:
        L.append(f"| {b_['fav_price']} | {b_['n']:,} | {b_['straight_actual']:.3f} | {b_['straight_v1']:.3f} | {b_['straight_v3']:.3f} | "
                 f"{b_['fav_set1_actual']:.3f} | {b_['fav_set1_v1']:.3f} | {b_['fav_set1_v3']:.3f} | "
                 f"{b_['over21_actual']:.3f} | {b_['over21_v1']:.3f} | {b_['over21_v3']:.3f} | "
                 f"{b_['games_actual']:.2f} | {b_['games_v1']:.2f} | {b_['games_v3']:.2f} |")
    pathlib.Path(f"reports/derivs_{a.tour}.md").write_text("\n".join(L) + "\n")
    for b_ in buckets:
        print({k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in b_.items()})


if __name__ == "__main__":
    main()
