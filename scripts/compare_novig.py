"""Model prices against what actually traded on Novig before each tennis match.

Novig publishes every trade (data/raw/novig/trades) and its history API names every market and
gives each outcome's result (data/raw/novig/history, from scrapers/novig_history.py). There is no
quote history, so the test uses trades: every pre-match trade is a taker buying one outcome at
price p from a maker (pre-match taking is fee-free on tennis).

For every match that can be linked to a Valuebetennis row (for the players' filter states):
  1. the moneyline price is the stake-weighted average of pre-match MONEY trades in the last
     hours before the start, with one calibration slope fitted here on match winners;
  2. the derivatives (first set, game spread, total games, set spread, total sets) are priced with
     the pinning layer (models/pin_<tour>.json, fitted on 2021-2024 Pinnacle data);
  3. every pre-match straight trade on those markets is settled on Novig's own result.

Reported: what takers and makers made overall; what they made on the trades where the model
disagreed with the traded price; and, per market, the log loss of the traded price against the
model's.

    python scripts/compare_novig.py
Writes reports/novig_derivs.json, reports/novig_derivs.md, data/derived/novig_deriv_trades.csv.gz.
"""
import argparse
import glob
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_kalshi as C  # noqa: E402
import validate_derivs as V  # noqa: E402
from tennis import markov as mk, pinning as PN  # noqa: E402

RAW = pathlib.Path("data/raw/novig")
HIST = RAW / "history"
ML_WINDOW_H = 4          # moneyline: trades in the last hours before the start
TRADE_WINDOW_H = 12      # derivative trades counted from this long before the start
ROUND_RX = re.compile(r"\s+(Round of \d+|(\d(st|nd|rd|th) )?Qualifying Round|Qualification|Quarter-?finals?|Semi-?finals?|Finals?|N/A)\s*$", re.I)
DERIV = ["FIRST_SET_MONEYLINE", "SPREAD", "TOTAL", "SET_SPREAD", "TOTAL_SETS"]


def load_history():
    m = pd.read_csv(HIST / "markets.csv.gz", dtype=str)
    o = pd.read_csv(HIST / "outcomes.csv.gz", dtype=str)
    e = pd.read_csv(HIST / "events.csv.gz", dtype=str)
    e["start"] = pd.to_datetime(e.starts_utc, utc=True, errors="coerce")
    parts = e.description.fillna("").str.split(" @ ", n=1, expand=True)
    e["away_name"] = parts[0].str.strip()
    e["home_name"] = parts[1].fillna("").map(lambda s: ROUND_RX.sub("", s).strip()) if 1 in parts else ""
    return m, o, e


def load_trades(market_ids):
    out = []
    for f in sorted(glob.glob(str(RAW / "trades" / "*.csv.gz"))):
        d = pd.read_csv(f, usecols=["timestamp", "outcomeId", "marketId", "tradeType", "legs", "cost", "qty", "side"],
                        dtype={"outcomeId": str, "marketId": str})
        d = d[d.marketId.isin(market_ids) & (d.tradeType == "STRAIGHT") & (d.qty > 0)]
        out.append(d)
    t = pd.concat(out, ignore_index=True)
    t["ts"] = pd.to_datetime(t.timestamp, utc=True, errors="coerce")
    t["price"] = t.cost / t.qty
    return t[(t.price > 0) & (t.price < 1)]


def link_events(e, vals):
    """Novig event -> Valuebetennis row, by surnames and first initials within two days."""
    out = []
    for tour, v in vals.items():
        idx = {}
        tv = v.t.values.astype("datetime64[s]").astype("int64") - C.VBT_UTC_OFFSET_MIN * 60
        for i, (a, b) in enumerate(zip(v.nameA.values, v.nameB.values)):
            idx.setdefault(frozenset((C.key_name(a)[0], C.key_name(b)[0])), []).append(i)
        for r in e[e.league.str.upper().str.contains(tour.upper(), na=False) & e.start.notna()].itertuples():
            kh, ka = C.key_name(r.home_name), C.key_name(r.away_name)
            st = int(r.start.timestamp())
            best, bd = None, None
            for i in idx.get(frozenset((kh[0], ka[0])), []):
                if {C.key_name(v.nameA.values[i]), C.key_name(v.nameB.values[i])} != {kh, ka}:
                    continue
                d = abs(tv[i] - st)
                if d <= 36 * 3600 and (bd is None or d < bd):
                    best, bd = i, d
            if best is not None:
                out.append({"event_id": r.event_id, "tour": tour, "vi": best,
                            "home_is_a": C.key_name(v.nameA.values[best]) == kh, "start": r.start,
                            "vbt_start": int(tv[best]), "novig_start": st})
    return pd.DataFrame(out)


def outcome_line(name):
    m = re.search(r"([+-]\d+(?:\.\d+)?)\s*$", str(name))
    return float(m.group(1)) if m else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v4")
    ap.add_argument("--min-ml-stake", type=float, default=200.0)
    a = ap.parse_args()
    m, o, e = load_history()
    vals, pins, bases = {}, {}, {}
    for tour in ("atp", "wta"):
        par, _ = V.load_params(tour)
        v, _ = V.build_validation(tour, par)
        v = v[(v.final_fmt != 2) & (v.best_of == 3)].reset_index(drop=True)
        vals[tour] = v
        pins[tour] = json.loads(pathlib.Path(f"models/pin_{tour}.json").read_text())
        bs = pins[tour]["base_sigma"]
        bases[tour] = np.array([bs.get(f"{s_}_{l_}", np.mean(list(bs.values()))) for s_, l_ in zip(v.surf.values, v.level.values)])
    lk = link_events(e, vals)
    print(len(e), "Novig tennis events;", len(lk), "linked to a Valuebetennis match the model can price", flush=True)
    m = m[m.event_id.isin(set(lk.event_id)) & m.market_type.isin(DERIV + ["MONEY"])]
    o = o[o.market_id.isin(set(m.market_id))].merge(m[["market_id", "event_id", "market_type", "strike"]], on="market_id").merge(lk, on="event_id")
    t = load_trades(set(m.market_id))
    t = t.merge(o[["outcome_id", "market_id", "event_id", "market_type", "strike", "name", "side", "status", "tour", "vi", "home_is_a",
                   "vbt_start", "novig_start"]].rename(columns={"side": "o_side"}), left_on=["outcomeId", "marketId"], right_on=["outcome_id", "market_id"])
    ts = t.ts.dt.tz_localize(None).values.astype("datetime64[s]").astype("int64")
    start = np.minimum(t.vbt_start.values, t.novig_start.values)
    t["mins_before"] = (start - ts) / 60.0
    t = t[t.mins_before >= 1.0]
    print(len(t), "pre-match trade rows on linked events (each trade has a taker row and a maker row)", flush=True)

    # moneyline: stake-weighted home price in the last hours
    ml = t[(t.market_type == "MONEY") & (t.mins_before <= ML_WINDOW_H * 60) & (t.side == "TAKER")].copy()
    ml["p_home"] = np.where(ml.o_side == "HOME", ml.price, 1 - ml.price)
    g = ml.groupby("event_id")
    mlp = pd.DataFrame({"p_home": g.apply(lambda x: np.average(x.p_home, weights=x.cost)), "ml_stake": g.cost.sum(),
                        "ml_trades": g.size()}).reset_index()
    win = o[(o.market_type == "MONEY") & (o.side == "HOME")][["event_id", "status"]].rename(columns={"status": "home_status"})
    mlp = mlp.merge(win, on="event_id").merge(lk, on="event_id")
    mlp = mlp[(mlp.ml_stake >= a.min_ml_stake) & mlp.home_status.isin(["WIN", "LOSS"]) & (mlp.p_home > 0.02) & (mlp.p_home < 0.98)]
    yh = (mlp.home_status == "WIN").values.astype(float)
    z = np.log(mlp.p_home / (1 - mlp.p_home)).values
    b = 1.0
    for _ in range(40 if len(mlp) >= 300 else 0):      # too few matches: leave the price as traded
        mu = 1 / (1 + np.exp(-b * z))
        b += (z * (yh - mu)).sum() / (z ** 2 * mu * (1 - mu)).sum()
    ll_raw = float(V.logloss(mlp.p_home.values, yh).mean())
    ll_cal = float(V.logloss(1 / (1 + np.exp(-b * z)), yh).mean())
    mlp["p_home_cal"] = 1 / (1 + np.exp(-b * z))
    mlp["mA"] = np.where(mlp.home_is_a, mlp.p_home_cal, 1 - mlp.p_home_cal)
    print(len(mlp), "events with a traded pre-match moneyline; moneyline slope", round(b, 3), "log loss", round(ll_raw, 4), "->", round(ll_cal, 4), flush=True)

    dist = {}
    for tour in ("atp", "wta"):
        w = mlp[mlp.tour == tour]
        if not len(w):
            continue
        v, vi = vals[tour], w.vi.values.astype(int)
        par, sets, total, margin, first, set_a = PN.price_many(
            PN.pad(pins[tour][a.variant]), w.mA.values, v.sigma0.values[vi], bases[tour][vi], v.level.values[vi].astype(np.int64),
            v.best_of.values[vi].astype(np.int64), v.final_fmt.values[vi].astype(np.int64), v.indoor.values[vi].astype(np.float64))
        for i, (eid, ha) in enumerate(zip(w.event_id.values, w.home_is_a.values)):
            dist[eid] = (sets[i].reshape(4, 4), total[i], margin[i], set_a[i], bool(ha), int(v.level.values[vi[i]]))
    tg = np.arange(mk.TMAX + 1)
    mg = np.arange(2 * mk.GMAX + 1) - mk.MOFF

    def model_p(eid, mtype, o_side, name, strike):
        sets, total, margin, set_a, home_is_a, _ = dist[eid]
        is_a = (o_side == "HOME") == home_is_a
        if mtype == "FIRST_SET_MONEYLINE":
            return set_a[0] if is_a else 1 - set_a[0]
        if mtype == "TOTAL":
            p = total[tg > float(strike)].sum()
            return p if o_side == "OVER" else 1 - p
        if mtype == "TOTAL_SETS":
            if float(strike) != 2.5:
                return np.nan
            p = 1 - sets[2, 0] - sets[0, 2]
            return p if o_side == "OVER" else 1 - p
        h = outcome_line(name)
        if not np.isfinite(h):
            return np.nan
        if mtype == "SPREAD":
            return margin[(mg if is_a else -mg) + h > 0].sum()
        if mtype == "SET_SPREAD":
            tot = 0.0
            for sa in range(3):
                for sb in range(3):
                    if max(sa, sb) == 2 and ((sa - sb) if is_a else (sb - sa)) + h > 0:
                        tot += sets[sa, sb]
            return tot
        return np.nan

    d = t[t.market_type.isin(DERIV) & t.event_id.isin(dist) & (t.mins_before <= TRADE_WINDOW_H * 60)].copy()
    keys = d[["event_id", "market_type", "o_side", "name", "strike"]].drop_duplicates()
    keys["p_model"] = [model_p(*r) for r in keys.itertuples(index=False)]
    d = d.merge(keys, on=["event_id", "market_type", "o_side", "name", "strike"])
    d["level"] = d.event_id.map(lambda x: dist[x][5])
    d = d[d.p_model.notna()]
    void = ~d.status.isin(["WIN", "LOSS"])
    n_void = int(void.sum())
    d = d[~void].copy()
    d["y"] = (d.status == "WIN").astype(float)
    d["edge"] = d.p_model - d.price                       # the model's edge for whoever holds this row's outcome at this price
    d["pnl"] = d.qty * (d.y - d.price)                    # profit of the holder of this row
    pathlib.Path("data/derived").mkdir(parents=True, exist_ok=True)
    d[["timestamp", "event_id", "marketId", "market_type", "name", "o_side", "strike", "side", "price", "qty", "cost", "mins_before",
       "p_model", "y", "tour", "level"]].to_csv("data/derived/novig_deriv_trades.csv.gz", index=False)
    tk = d[d.side == "TAKER"]
    mkr = d[d.side == "MAKER"]
    print(len(tk), "pre-match taker trades on", tk.marketId.nunique(), "derivative markets of", tk.event_id.nunique(), "events;",
          n_void, "rows on voided markets left out", flush=True)

    def roi_block(df, label):
        """Stake-weighted return of the holders of these rows, with a match-resampled interval."""
        if len(df) < 30:
            return None
        pnl, cost = df.pnl.values, df.cost.values
        grp = C.groups_of(df.event_id.values)
        f = lambda ix: pnl[ix].sum() / max(cost[ix].sum(), 1e-9)  # noqa: E731
        f1 = lambda ix: (df.y.values[ix] - df.price.values[ix]).mean()  # noqa: E731
        return {"label": label, "trades": int(len(df)), "events": int(df.event_id.nunique()), "staked": float(cost.sum()),
                "roi": float(f(np.arange(len(df)))), "roi_ci": C.boot(grp, f, 300),
                "per_trade": float(f1(np.arange(len(df)))), "per_trade_ci": C.boot(grp, f1, 300)}

    report = {"variant": a.variant, "events": int(len(e)), "linked": int(len(lk)), "events_priced": int(len(mlp)),
              "ml_slope": b, "ml_ll_raw": ll_raw, "ml_ll_cal": ll_cal, "voided_rows": n_void,
              "date_range": [str(d.timestamp.min())[:10], str(d.timestamp.max())[:10]], "takers": [], "model": [], "markets": [],
              "taker_trades": int(len(tk)), "markets_traded": int(tk.marketId.nunique()), "events_traded": int(tk.event_id.nunique()),
              "model_edge_share": {"taker_over_2c": float((tk.edge > 0.02).mean()), "maker_over_2c": float((mkr.edge > 0.02).mean())},
              "model_minus_price_by_side": {k: float(g.edge.mean()) for k, g in tk.groupby("o_side")}}
    for label, df in [("all", tk)] + [(k, tk[tk.market_type == k]) for k in DERIV] + \
            [("ITF", tk[tk.level == 0]), ("Challenger", tk[tk.level == 1]), ("tour", tk[tk.level == 2]),
             ("last hour", tk[tk.mins_before <= 60]), ("earlier", tk[tk.mins_before > 60]),
             ("men", tk[tk.tour == "atp"]), ("women", tk[tk.tour == "wta"]),
             ("stake under $25", tk[tk.cost < 25]), ("stake $25 to $250", tk[(tk.cost >= 25) & (tk.cost < 250)]),
             ("stake $250 or more", tk[tk.cost >= 250]),
             ("price under 0.35", tk[tk.price < 0.35]), ("price 0.35 to 0.65", tk[(tk.price >= 0.35) & (tk.price <= 0.65)]),
             ("price over 0.65", tk[tk.price > 0.65]),
             ("game spread, last hour", tk[(tk.market_type == "SPREAD") & (tk.mins_before <= 60)]),
             ("total games, last hour", tk[(tk.market_type == "TOTAL") & (tk.mins_before <= 60)])]:
        r = roi_block(df, label)
        if r:
            report["takers"].append(r)
            print("takers", label, r["trades"], "staked", round(r["staked"]), "roi", round(r["roi"], 4), [round(x, 4) for x in r["roi_ci"]], flush=True)
    for thr in (0.02, 0.04, 0.06):
        for who, df, sign in (("taker had the model's edge", tk[tk.edge > thr], 1), ("maker had the model's edge", mkr[mkr.edge > thr], 1)):
            for label, dd in [("all", df)] + [(k, df[df.market_type == k]) for k in ("SPREAD", "TOTAL")]:
                r = roi_block(dd, f"{who}, edge > {thr:.2f}, {label}")
                if r:
                    report["model"].append(r)
                    print(r["label"], r["trades"], "roi", round(r["roi"], 4), [round(x, 4) for x in r["roi_ci"]], flush=True)
    # per market: stake-weighted traded price of the first-listed outcome against the model
    first = d[d.side == "TAKER"].sort_values("name")
    ref = first.groupby("marketId").name.first().rename("ref")
    q = d.merge(ref, on="marketId")
    q["p_ref"] = np.where(q.name == q.ref, q.price, 1 - q.price)
    q["pm_ref"] = np.where(q.name == q.ref, q.p_model, 1 - q.p_model)
    q["y_ref"] = np.where(q.name == q.ref, q.y, 1 - q.y)
    q = q[q.side == "TAKER"]
    gq = q.groupby("marketId")
    mm = pd.DataFrame({"p": gq.apply(lambda x: np.average(x.p_ref, weights=x.cost)), "pm": gq["pm_ref"].first(), "y": gq["y_ref"].first(),
                       "event_id": gq["event_id"].first(), "market_type": gq["market_type"].first(), "level": gq["level"].first(),
                       "stake": gq["cost"].sum()}).reset_index()
    mm = mm[(mm.p > 0.02) & (mm.p < 0.98)]
    for label, df in [("all", mm)] + [(k, mm[mm.market_type == k]) for k in DERIV] + \
            [("ITF", mm[mm.level == 0]), ("Challenger", mm[mm.level == 1]), ("tour", mm[mm.level == 2])]:
        if len(df) < 60:
            continue
        p, pm, yy = df.p.values, np.clip(df.pm.values, 0.005, 0.995), df.y.values
        zm = np.log(p / (1 - p))
        zd = np.log(pm / (1 - pm)) - zm
        dll = V.logloss(p, yy) - V.logloss(pm, yy)
        grp = C.groups_of(df.event_id.values)
        b1, b2 = C.slope(zm, zd, yy)
        r = {"label": label, "markets": int(len(df)), "events": int(df.event_id.nunique()), "ll_traded": float(V.logloss(p, yy).mean()),
             "ll_model": float(V.logloss(pm, yy).mean()), "ll_gain": float(dll.mean()), "ll_gain_ci": C.boot(grp, lambda ix: dll[ix].mean(), 300),
             "traded_slope": b1, "disagreement_slope": b2, "disagreement_slope_ci": C.boot(grp, lambda ix: C.slope(zm[ix], zd[ix], yy[ix])[1], 200),
             "mean_abs_gap": float(np.abs(p - pm).mean())}
        report["markets"].append(r)
        print("markets", label, r["markets"], "ll traded", round(r["ll_traded"], 4), "model", round(r["ll_model"], 4), "slope", round(b2, 2),
              [round(x, 2) for x in r["disagreement_slope_ci"]], flush=True)
    pathlib.Path("reports").mkdir(exist_ok=True)
    pathlib.Path("reports/novig_derivs.json").write_text(json.dumps(report, indent=1, default=str))
    L = ["# Model against what traded on Novig before the match", "",
         f"{report['events']:,} Novig tennis events in the history tables; {report['linked']:,} linked to a Valuebetennis match the model can price (best of "
         f"three, Pinnacle close present); {report['events_priced']:,} with at least ${a.min_ml_stake:,.0f} of pre-match moneyline trades in the last "
         f"{ML_WINDOW_H} hours. Trades from {report['date_range'][0]} to {report['date_range'][1]}; straight bets only; markets voided at fair value left out "
         f"({n_void:,} rows).", "",
         f"Pinning variant {a.variant}, fitted on 2021-2024 Pinnacle data. The Novig moneyline is calibrated with one slope fitted here ({b:.3f}; "
         f"winner log loss {ll_raw:.4f} raw, {ll_cal:.4f} calibrated).", "",
         "## What takers made", "", "Every pre-match trade is a taker buying an outcome at the traded price; the maker holds the other side, so the maker's "
         "return on the same stakes is the opposite sign. Pre-match taking is fee-free on tennis.", "",
         "| Trades | Count | Matches | Staked by takers | Return on stake (95% CI) | Mean result minus price (95% CI) |", "|---|---:|---:|---:|---:|---:|"]
    for r in report["takers"]:
        L.append(f"| {r['label']} | {r['trades']:,} | {r['events']:,} | ${r['staked']:,.0f} | {r['roi'] * 100:+.1f}% ({r['roi_ci'][0] * 100:+.1f} to {r['roi_ci'][1] * 100:+.1f}) | "
                 f"{r['per_trade'] * 100:+.1f} ({r['per_trade_ci'][0] * 100:+.1f} to {r['per_trade_ci'][1] * 100:+.1f}) cents |")
    L += ["", "## Trades where the model disagreed with the traded price", "",
          "Edge = model probability of the outcome minus the price paid for it. Return is for the side the model favoured.", "",
          "| Trades | Count | Matches | Staked | Return on stake (95% CI) |", "|---|---:|---:|---:|---:|"]
    for r in report["model"]:
        L.append(f"| {r['label']} | {r['trades']:,} | {r['events']:,} | ${r['staked']:,.0f} | {r['roi'] * 100:+.1f}% ({r['roi_ci'][0] * 100:+.1f} to {r['roi_ci'][1] * 100:+.1f}) |")
    L += ["", "## Per market: stake-weighted traded price against the model", "",
          "| Markets | Count | Matches | Log loss traded price | Log loss model | Model gain (95% CI) | Disagreement slope (95% CI) | Mean gap |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["markets"]:
        L.append(f"| {r['label']} | {r['markets']:,} | {r['events']:,} | {r['ll_traded']:.4f} | {r['ll_model']:.4f} | {r['ll_gain']:+.4f} "
                 f"({r['ll_gain_ci'][0]:+.4f} to {r['ll_gain_ci'][1]:+.4f}) | {r['disagreement_slope']:.2f} ({r['disagreement_slope_ci'][0]:.2f} to "
                 f"{r['disagreement_slope_ci'][1]:.2f}) | {r['mean_abs_gap']:.3f} |")
    pathlib.Path("reports/novig_derivs.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
