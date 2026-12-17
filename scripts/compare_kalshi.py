"""Model prices against Kalshi's pre-match quotes on tennis derivative markets.

For every tour-level (and Challenger set-winner) match with Kalshi derivative markets:
  1. link the Kalshi match to its Valuebetennis row (surnames, first initials, date) for the start
     time, surface, level and the players' filter states;
  2. take every market's standing yes bid / yes ask a few minutes before the start;
  3. turn the match-winner mid into a win probability, price the derivatives with the pinning
     layer (models/pin_<tour>.json, fitted on 2021-2024 Pinnacle data: nothing here is fitted on
     Kalshi except one calibration slope for the winner mid);
  4. settle against Kalshi's own results.

Reported per market type: log loss of the Kalshi mid and of the model, whether the model's
disagreement with the mid predicts the result, and what buying at the ask / selling at the bid
would have returned after the taker fee whenever the model saw an edge.

    python scripts/compare_kalshi.py
Writes reports/kalshi_derivs.json, reports/kalshi_derivs.md and data/derived/kalshi_derivs.csv.gz.
"""
import argparse
import glob
import json
import math
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import validate_derivs as V  # noqa: E402
from tennis import data as D, markov as mk, pinning as PN  # noqa: E402

RAW = pathlib.Path("data/raw/kalshi")
LEAD_MIN = 20          # snapshot this many minutes before the start
VBT_UTC_OFFSET_MIN = 180   # Valuebetennis start times are written in UTC+3 (see docs/DATA_SOURCES.md)
DERIV_RX = r"(SETWINNER|EXACTMATCH|GTOTAL|GAMETOTAL|GSPREAD|GAMESPREAD|TOTALSETS|SSPREAD)$"
KIND = {"SETWINNER": "set_winner", "EXACTMATCH": "set_score", "GTOTAL": "total_games", "GAMETOTAL": "total_games",
        "GSPREAD": "game_spread", "GAMESPREAD": "game_spread", "TOTALSETS": "total_sets", "SSPREAD": "set_spread", "MATCH": "winner"}


def key_name(n):
    t = D.norm_name(str(n).replace("'", "")).split()
    return (t[-1], t[0][0]) if t else ("", "")


def load_markets():
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
    m["series"] = m.event_ticker.str.split("-").str[0]
    m = m[m.series.str.match(r"^KX(?:ATP|WTA)(?:CHALLENGER)?(?:MATCH|SETWINNER|EXACTMATCH|GTOTAL|GAMETOTAL|GSPREAD|GAMESPREAD|TOTALSETS|SSPREAD)$")].copy()
    m["key"] = m.ticker.str.split("-").str[1]
    m["tourx"] = m.series.str.extract(r"^KX((?:ATP|WTA)(?:CHALLENGER)?)")[0]
    m["tour"] = np.where(m.tourx.str.startswith("ATP"), "atp", "wta")
    m["mk"] = m.tourx + ":" + m.key
    m["kind"] = m.series.str.extract(r"(MATCH|" + DERIV_RX[1:-2] + ")$")[0].map(KIND)
    m["closed"] = pd.to_datetime(m.close_time, utc=True, errors="coerce")
    sub = m.yes_sub_title.astype(str)
    m["player"] = np.where(m.kind.isin(["winner", "set_winner"]), sub,
                           np.where(m.kind == "set_score", sub.str.replace(r" wins \d-\d$", "", regex=True),
                                    np.where(m.kind == "game_spread", sub.str.replace(r"( wins at least .*| -\d+(\.\d+)? games)$", "", regex=True),
                                             np.where(m.kind == "set_spread", sub.str.replace(r" wins by over .*$", "", regex=True), ""))))
    m["setno"] = pd.to_numeric(np.where(m.kind == "set_winner", m.ticker.str.split("-").str[2], np.nan), errors="coerce")
    m["score"] = np.where(m.kind == "set_score", sub.str.extract(r"(\d-\d)$")[0], "")
    line = pd.to_numeric(m.floor_strike, errors="coerce")
    m["line"] = np.where(m.kind.isin(["total_sets", "set_spread"]), pd.to_numeric(sub.str.extract(r"(\d\.\d)")[0], errors="coerce"), line)
    return m


def link_matches(m, vals):
    """One row per Kalshi match with its Valuebetennis row index and who player A is."""
    w = m[m.kind == "winner"]
    rows = []
    for mkey, g in w.groupby("mk"):
        names = list(dict.fromkeys(g.player.tolist()))
        if len(names) != 2:
            continue
        rows.append({"mk": mkey, "tour": g.tour.iloc[0], "n1": names[0], "n2": names[1], "end": g.closed.max()})
    km = pd.DataFrame(rows)
    km = km[km.end.notna()]
    out = []
    for tour, v in vals.items():
        idx = {}
        tv = v.t.values.astype("datetime64[s]").astype("int64")
        for i, (a, b) in enumerate(zip(v.nameA.values, v.nameB.values)):
            idx.setdefault(frozenset((key_name(a)[0], key_name(b)[0])), []).append(i)
        for r in km[km.tour == tour].itertuples():
            k1, k2 = key_name(r.n1), key_name(r.n2)
            end = int(r.end.timestamp())
            best, bd = None, None
            for i in idx.get(frozenset((k1[0], k2[0])), []):
                ka, kb = key_name(v.nameA.values[i]), key_name(v.nameB.values[i])
                if {ka, kb} != {k1, k2}:
                    continue
                d = end - tv[i]
                if -6 * 3600 <= d <= 36 * 3600 and (bd is None or abs(d - 2 * 3600) < bd):
                    best, bd = i, abs(d - 2 * 3600)
            if best is not None:
                a_is_n1 = key_name(v.nameA.values[best]) == k1
                out.append({"mk": r.mk, "tour": tour, "vi": best, "nameA_k": r.n1 if a_is_n1 else r.n2,
                            "name_first": min(r.n1, r.n2, key=D.norm_name), "end": r.end, "vbt_t": v.t.values[best]})
    return km, pd.DataFrame(out)


def snapshots(tickers, t0_by_ticker):
    """Standing quote of each ticker at its t0: last sparse candle row at or before it."""
    files = sorted(glob.glob(str(RAW / "prematch" / "*.parquet")))
    c = pd.concat([pd.read_parquet(f, columns=["ticker", "ts", "bid_c", "ask_c", "p_close", "volume"]) for f in files], ignore_index=True)
    c = c[c.ticker.isin(tickers)].sort_values(["ticker", "ts"])
    out = {}
    for tk, g in c.groupby("ticker", sort=False):
        t0 = t0_by_ticker.get(tk)
        if t0 is None:
            continue
        ts = g.ts.values
        j = np.searchsorted(ts, t0, side="right") - 1
        if j < 0:
            continue
        j20 = max(np.searchsorted(ts, t0 - 20 * 60, side="right") - 1, 0)
        vol_before = float(g.volume.values[: j + 1].sum())
        out[tk] = (float(g.bid_c.values[j]), float(g.ask_c.values[j]), float(g.bid_c.values[j20]), float(g.ask_c.values[j20]),
                   int(ts[j]), vol_before, int(ts[0]))
    return out, c


def fee(p):
    """Kalshi taker fee per contract, rounded up to the cent."""
    return math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100


def boot(groups, fn, reps=300, seed=0):
    """Cluster bootstrap over matches. groups: list of row-index arrays, fn(index array) -> number."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(np.concatenate([groups[i] for i in pick])))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def groups_of(keys):
    order = np.argsort(keys, kind="stable")
    k = np.asarray(keys)[order]
    cuts = np.flatnonzero(k[1:] != k[:-1]) + 1
    return np.split(order, cuts)


def slope(z_mkt, z_dif, y):
    """Logistic regression y ~ a + b1 z_mkt + b2 (z_model - z_mkt); returns b1, b2."""
    X = np.column_stack([np.ones_like(z_mkt), z_mkt, z_dif])
    b = np.array([0.0, 1.0, 0.0])
    for _ in range(40):
        mu = 1 / (1 + np.exp(-(X @ b)))
        b = b + np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-8 * np.eye(3), X.T @ (y - mu))
    return float(b[1]), float(b[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-spread", type=float, default=0.10)
    ap.add_argument("--variant", default="v4")
    a = ap.parse_args()
    m = load_markets()
    vals, pins, bases = {}, {}, {}
    for tour in ("atp", "wta"):
        par, _ = V.load_params(tour)
        v, _ = V.build_validation(tour, par)
        v = v[(v.final_fmt != 2) & (v.best_of == 3)].reset_index(drop=True)
        vals[tour] = v
        pins[tour] = json.loads(pathlib.Path(f"models/pin_{tour}.json").read_text())
        bs = pins[tour]["base_sigma"]
        bases[tour] = np.array([bs.get(f"{s_}_{l_}", np.mean(list(bs.values()))) for s_, l_ in zip(v.surf.values, v.level.values)])
    km, lk = link_matches(m, vals)
    print(len(km), "Kalshi matches with a winner market;", len(lk), "linked to a priced Valuebetennis match", flush=True)
    d = m[m.mk.isin(set(lk.mk))].merge(lk, on=["mk", "tour"])
    # start time: Valuebetennis start; snapshot LEAD_MIN before it
    d["start"] = d.vbt_t.values.astype("datetime64[s]").astype("int64") - VBT_UTC_OFFSET_MIN * 60
    d["t0"] = d.start - LEAD_MIN * 60
    snap, candles = snapshots(set(d.ticker), dict(zip(d.ticker, d.t0)))
    d = d[d.ticker.isin(snap)].copy()
    q = np.array([snap[t] for t in d.ticker])
    d["bid"], d["ask"], d["bid20"], d["ask20"], d["q_ts"], d["vol_before"], d["first_ts"] = q.T
    d["mid"] = (d.bid + d.ask) / 2
    d["spread"] = d.ask - d.bid
    d["quoted"] = d.bid.notna() & d.ask.notna() & (d.bid > 0) & (d.ask < 1) & (d.spread > 0) & (d.spread <= a.max_spread)
    # the winner market, turned to player A
    w = d[(d.kind == "winner") & d.quoted].copy()
    w["a_side"] = [key_name(p) == key_name(n) for p, n in zip(w.player, w.nameA_k)]
    w["mA"] = np.where(w.a_side, w.mid, 1 - w.mid)
    w["mA20"] = np.where(w.a_side, (w.bid20 + w.ask20) / 2, 1 - (w.bid20 + w.ask20) / 2)
    w["yA"] = np.where(w.a_side, w.result == "yes", w.result == "no").astype(float)
    w = w[w.result.isin(["yes", "no"])].drop_duplicates("mk")
    # check on the start time: Kalshi closes the winner market shortly after the match ends
    gap = (w.end.dt.tz_localize(None).values.astype("datetime64[s]").astype("int64") - w.start.values) / 60.0
    timing = {"n": int(len(gap)), "winner_close_minus_start_min": {q_: float(np.percentile(gap, q_)) for q_ in (1, 5, 25, 50, 75, 95, 99)}}
    print("winner-market close minus start, minutes:", {k: round(x) for k, x in timing["winner_close_minus_start_min"].items()}, flush=True)
    w = w[(gap > 35) & (gap < 420)]
    stable = (w.mA - w.mA20).abs() <= 0.03
    w = w[stable]
    # calibration of the Kalshi winner mid (one slope through the origin, so it does not depend
    # on which player is called A)
    z = np.log(w.mA / (1 - w.mA)).values
    b = 1.0
    for _ in range(40):
        mu = 1 / (1 + np.exp(-b * z))
        b += (z * (w.yA.values - mu)).sum() / (z ** 2 * mu * (1 - mu)).sum()
    ll_raw = float(V.logloss(w.mA.values, w.yA.values).mean())
    ll_cal = float(V.logloss(1 / (1 + np.exp(-b * z)), w.yA.values).mean())
    print(len(w), "matches with a stable, quoted winner market; winner-mid slope", round(b, 3), "log loss", round(ll_raw, 4), "->", round(ll_cal, 4), flush=True)
    w["mA_cal"] = 1 / (1 + np.exp(-b * z))
    # model distributions per match
    dist = {}
    for tour in ("atp", "wta"):
        wt = w[w.tour == tour]
        if not len(wt):
            continue
        v, vi = vals[tour], wt.vi.values.astype(int)
        cal = PN.pad(pins[tour][a.variant])
        par, sets, total, margin, first, set_a = PN.price_many(
            cal, wt.mA_cal.values, v.sigma0.values[vi], bases[tour][vi], v.level.values[vi].astype(np.int64),
            v.best_of.values[vi].astype(np.int64), v.final_fmt.values[vi].astype(np.int64), v.indoor.values[vi].astype(np.float64))
        for i, mkey in enumerate(wt.mk.values):
            dist[mkey] = (sets[i].reshape(4, 4), total[i], margin[i], set_a[i])
    tg = np.arange(mk.TMAX + 1)
    mg = np.arange(2 * mk.GMAX + 1) - mk.MOFF
    x = d[(d.kind != "winner") & d.mk.isin(dist) & d.result.isin(["yes", "no"])].copy()
    x = x.merge(w[["mk", "mA", "mA_cal"]], on="mk")
    pm = np.full(len(x), np.nan)
    for i, r in enumerate(x.itertuples()):
        sets, total, margin, set_a = dist[r.mk]
        is_a = key_name(r.player) == key_name(r.nameA_k) if r.player else True
        if r.kind == "set_winner" and r.setno in (1, 2):
            p = set_a[int(r.setno) - 1]
            pm[i] = p if is_a else 1 - p
        elif r.kind == "set_score" and r.score in ("2-0", "2-1"):
            lo = int(r.score[2])
            pm[i] = sets[2, lo] if is_a else sets[lo, 2]
        elif r.kind == "total_games":
            pm[i] = total[tg > r.line].sum()
        elif r.kind == "game_spread":
            pm[i] = margin[mg > r.line].sum() if is_a else margin[mg < -r.line].sum()
        elif r.kind == "total_sets" and r.line == 2.5:
            pm[i] = 1 - sets[2, 0] - sets[0, 2]
        elif r.kind == "set_spread" and r.line == 1.5:
            pm[i] = sets[2, 0] if is_a else sets[0, 2]
    x["p_model"] = pm
    x["y"] = (x.result == "yes").astype(float)
    x = x[x.p_model.notna()].copy()
    # Only one side of each set-winner market was fetched, the one with more volume, and volume
    # follows the eventual winner. Turn those rows to the player whose name sorts first, which
    # does not depend on the result. (A yes on one side is a no on the other at one minus the
    # price, so log loss and the trades are the same either way; averages and slopes are not.)
    fl = (x.kind == "set_winner") & np.array([key_name(p_) != key_name(n_) for p_, n_ in zip(x.player, x.name_first)])
    x.loc[fl, ["bid", "ask"]] = np.column_stack([1 - x.ask[fl].values, 1 - x.bid[fl].values])
    x.loc[fl, "mid"] = 1 - x.mid[fl]
    x.loc[fl, "p_model"] = 1 - x.p_model[fl]
    x.loc[fl, "y"] = 1 - x.y[fl]
    x.loc[fl, "player"] = x.name_first[fl]
    x["challenger"] = x.ticker.str.contains("CHALLENGER")
    pathlib.Path("data/derived").mkdir(parents=True, exist_ok=True)
    x[["ticker", "mk", "tour", "kind", "player", "setno", "score", "line", "bid", "ask", "mid", "spread", "quoted", "vol_before",
       "mA", "mA_cal", "p_model", "y", "closed", "start"]].to_csv("data/derived/kalshi_derivs.csv.gz", index=False)
    xq = x[x.quoted].copy()
    print(len(x), "derivative markets priced;", len(xq), "with a two-sided quote no wider than", a.max_spread, flush=True)

    def block(df, label):
        if len(df) < 60:
            return None
        pmid, pmod, yy = df.mid.values, np.clip(df.p_model.values, 0.005, 0.995), df.y.values
        bid, ask = df.bid.values, df.ask.values
        zm = np.log(pmid / (1 - pmid))
        zd = np.log(pmod / (1 - pmod)) - zm
        dll = V.logloss(pmid, yy) - V.logloss(pmod, yy)
        grp = groups_of(df.mk.values)
        b1, b2 = slope(zm, zd, yy)
        out = {"label": label, "markets": int(len(df)), "matches": int(df.mk.nunique()), "mean_spread": float(df.spread.mean()),
               "yes_rate": float(yy.mean()), "mid_mean": float(pmid.mean()), "model_mean": float(pmod.mean()),
               "ll_mid": float(V.logloss(pmid, yy).mean()), "ll_model": float(V.logloss(pmod, yy).mean()),
               "ll_gain": float(dll.mean()), "ll_gain_ci": boot(grp, lambda ix: dll[ix].mean()), "mid_slope": b1,
               "disagreement_slope": b2, "disagreement_slope_ci": boot(grp, lambda ix: slope(zm[ix], zd[ix], yy[ix])[1], reps=200),
               "trades": {}}
        fy = np.array([fee(p) for p in ask])
        fn_ = np.array([fee(1 - p) for p in bid])
        for thr in (0.0, 0.02, 0.05):
            buy_yes = (pmod - ask - fy) > thr
            buy_no = ((1 - pmod) - (1 - bid) - fn_) > thr
            pnl = np.where(buy_yes, yy - ask - fy, np.where(buy_no, (1 - yy) - (1 - bid) - fn_, 0.0))
            cost = np.where(buy_yes, ask + fy, np.where(buy_no, 1 - bid + fn_, 0.0))
            on = buy_yes | buy_no
            if on.sum() < 30:
                continue
            roi = lambda ix: pnl[ix].sum() / max(cost[ix].sum(), 1e-9)  # noqa: E731
            out["trades"][str(thr)] = {"bets": int(on.sum()), "matches": int(df.mk[on].nunique()), "pnl_per_contract": float(pnl[on].mean()),
                                       "roi": float(pnl.sum() / cost.sum()), "roi_ci": boot(grp, roi), "win_rate": float((pnl[on] > 0).mean()),
                                       "mean_cost": float(cost[on].mean()), "yes_share": float(buy_yes.sum() / on.sum())}
        return out

    report = {"variant": a.variant, "lead_minutes": LEAD_MIN, "max_spread": a.max_spread, "kalshi_matches": int(len(km)),
              "linked": int(len(lk)), "winner_quoted_stable": int(len(w)), "winner_mid_slope": b, "winner_ll_raw": ll_raw,
              "winner_ll_cal": ll_cal, "timing": timing, "markets_priced": int(len(x)), "markets_quoted": int(len(xq)),
              "date_range": [str(x.closed.min())[:10], str(x.closed.max())[:10]], "blocks": []}
    for label, df in [("all", xq)] + [(k, xq[xq.kind == k]) for k in ("set_winner", "set_score", "total_games", "game_spread", "total_sets", "set_spread")] \
            + [("men", xq[xq.tour == "atp"]), ("women", xq[xq.tour == "wta"]), ("Challenger set winner", xq[xq.challenger]),
               ("spread <= 0.04", xq[xq.spread <= 0.04]), ("since October", xq[xq.closed.astype(str) >= "2026-10-01"])]:
        bl = block(df, label)
        if bl:
            report["blocks"].append(bl)
            print(label, bl["markets"], "ll mid", round(bl["ll_mid"], 4), "model", round(bl["ll_model"], 4), "disagreement slope",
                  round(bl["disagreement_slope"], 2), [round(c, 2) for c in bl["disagreement_slope_ci"]],
                  {k: (v_["bets"], round(v_["roi"], 3), [round(c, 3) for c in v_["roi_ci"]]) for k, v_ in bl["trades"].items()}, flush=True)
    pathlib.Path("reports").mkdir(exist_ok=True)
    pathlib.Path("reports/kalshi_derivs.json").write_text(json.dumps(report, indent=1, default=str))
    L = ["# Model against Kalshi's pre-match derivative quotes", "",
         f"{report['kalshi_matches']:,} Kalshi matches with a winner market; {report['linked']:,} linked to a Valuebetennis match the model can price "
         f"(best of three, Pinnacle close present); {report['winner_quoted_stable']:,} with a two-sided winner quote {LEAD_MIN} minutes before the start that "
         f"had not moved more than 3 cents in the previous 20 minutes. {report['markets_quoted']:,} derivative markets with a two-sided quote no wider than "
         f"{a.max_spread:.2f}, {report['date_range'][0]} to {report['date_range'][1]}.", "",
         f"Pinning variant {a.variant}, fitted on 2021-2024 Pinnacle data. The Kalshi winner mid is calibrated with one slope fitted here "
         f"({b:.3f}; winner log loss {ll_raw:.4f} raw, {ll_cal:.4f} calibrated).", "",
         "Disagreement slope: in a logistic regression of the result on the Kalshi mid and on (model minus mid), both in logits, the weight on "
         "the model's disagreement. 0 means the model adds nothing to the Kalshi price; 1 means the model's price should replace it.", "",
         "| Markets | Count | Matches | Mean spread | Yes happened | Kalshi mid | Model | Log loss Kalshi mid | Log loss model | Model gain (95% CI) | Disagreement slope (95% CI) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for bl in report["blocks"]:
        L.append(f"| {bl['label']} | {bl['markets']:,} | {bl['matches']:,} | {bl['mean_spread']:.3f} | {bl['yes_rate']:.3f} | {bl['mid_mean']:.3f} | "
                 f"{bl['model_mean']:.3f} | {bl['ll_mid']:.4f} | {bl['ll_model']:.4f} | "
                 f"{bl['ll_gain']:+.4f} ({bl['ll_gain_ci'][0]:+.4f} to {bl['ll_gain_ci'][1]:+.4f}) | "
                 f"{bl['disagreement_slope']:.2f} ({bl['disagreement_slope_ci'][0]:.2f} to {bl['disagreement_slope_ci'][1]:.2f}) |")
    L += ["", "## Taking the quote when the model sees an edge after the fee", "",
          "One contract per market: buy yes at the ask, or no at one minus the bid, when the model's probability beats the price plus the taker fee "
          "(0.07 p (1 - p), rounded up to the cent) by more than the threshold. Quote sizes are not in the data, so this says nothing about how much "
          "could have been bought.", "",
          "| Markets | Threshold | Bets | Matches | Mean cost | Won | Profit per contract | Return on cost (95% CI) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for bl in report["blocks"]:
        for thr, t in bl["trades"].items():
            L.append(f"| {bl['label']} | {float(thr):.2f} | {t['bets']:,} | {t['matches']:,} | {t['mean_cost']:.3f} | {t['win_rate']:.3f} | "
                     f"{t['pnl_per_contract']:+.4f} | {t['roi']:+.3f} ({t['roi_ci'][0]:+.3f} to {t['roi_ci'][1]:+.3f}) |")
    pathlib.Path("reports/kalshi_derivs.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
