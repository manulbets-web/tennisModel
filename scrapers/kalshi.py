"""Kalshi tennis: every market, and every trade on settled match markets.

Kalshi's market-data endpoints need no key. Kalshi splits its data into a live
tier and a historical tier: markets that settled before `market_settled_ts`
(and trades filled before `trades_created_ts`) from GET /historical/cutoff are
only served by the /historical/... endpoints, so both tiers are read.

  series    every Sports series whose tags or title say tennis (table tennis
            excluded) -> data/raw/kalshi/series.json
  markets   every market of those series, live and historical tiers
            -> data/raw/kalshi/markets.csv.gz
  trades    every trade on each settled market of a match-level event (events
            with at most 4 markets; futures with many markets are skipped),
            newest markets first, resumable -> data/raw/kalshi/trades/part-*.parquet
            and data/raw/kalshi/trades_done.csv (one row per market fetched)

Usage (GitHub Actions):
    python scrapers/kalshi.py markets
    python scrapers/kalshi.py trades --max-minutes 330
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import re
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Http  # noqa: E402

API = "https://api.elections.kalshi.com/trade-api/v2"
RAW = pathlib.Path("data/raw/kalshi")
TENNIS_RX = re.compile(r"tennis|\bATP\b|\bWTA\b|\bITF\b|Challenger|Wimbledon|Roland Garros|Davis Cup|"
                       r"Billie Jean King|Australian Open tennis", re.I)
NOT_TENNIS_RX = re.compile(r"table tennis|ping pong|\bTT\b|WTT|Setka|pickleball|padel|beach tennis", re.I)
SEED_SERIES = ["KXATPMATCH", "KXWTAMATCH", "KXATPCHALLENGERMATCH", "KXWTACHALLENGERMATCH",
               "KXATPCHALLENGERDOUBLES", "KXITFMATCH", "KXITFWMATCH", "KXITFDOUBLES"]
DROP = {"rules_primary", "rules_secondary", "early_close_condition"}


def paged(http: Http, path: str, key: str, params: dict, limit: int = 1000) -> list[dict]:
    out, cursor = [], None
    while True:
        p = dict(params, limit=limit)
        if cursor:
            p["cursor"] = cursor
        r = http.get(f"{API}{path}", params=p)
        if r.status_code == 404:
            return out
        if r.status_code >= 400:
            raise RuntimeError(f"{path} {params} -> {r.status_code}: {r.text[:200]}")
        j = r.json()
        out += j.get(key) or []
        cursor = j.get("cursor")
        if not cursor or not j.get(key):
            return out


def flat(m: dict) -> dict:
    o = {}
    for k, v in m.items():
        if k in DROP:
            continue
        o[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    return o


def discover_series(http: Http) -> list[dict]:
    allser = paged(http, "/series", "series", {"category": "Sports"}, limit=1000)
    if not allser:      # some API versions do not page /series
        allser = http.get(f"{API}/series", params={"category": "Sports"}).json().get("series") or []
    keep = {}
    for s in allser:
        text = " ".join([s.get("title") or "", " ".join(s.get("tags") or []), s.get("ticker") or ""])
        if TENNIS_RX.search(text) and not NOT_TENNIS_RX.search(text):
            keep[s["ticker"]] = s
    for t in SEED_SERIES:
        if t not in keep:
            r = http.get(f"{API}/series/{t}")
            if r.status_code == 200 and (r.json().get("series")):
                keep[t] = r.json()["series"]
    print(len(allser), "sports series;", len(keep), "tennis series:", sorted(keep)[:60], flush=True)
    return list(keep.values())


def markets(http: Http) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cutoff = http.get(f"{API}/historical/cutoff").json()
    (RAW / "cutoff.json").write_text(json.dumps(cutoff, indent=1))
    series = discover_series(http)
    (RAW / "series.json").write_text(json.dumps(series, indent=1))
    rows = []
    for s in series:
        t = s["ticker"]
        live = paged(http, "/markets", "markets", {"series_ticker": t})
        try:
            hist = paged(http, "/historical/markets", "markets", {"series_ticker": t})
        except RuntimeError as e:
            print("historical markets:", str(e)[:200], flush=True)
            hist = []
        for tier, ms in (("live", live), ("historical", hist)):
            for m in ms:
                rows.append({**flat(m), "series_ticker": t, "tier": tier})
        print(f"{t}: {len(live)} live, {len(hist)} historical markets", flush=True)
    d = pd.DataFrame(rows)
    if len(d):
        d = d.drop_duplicates("ticker", keep="first")
    d.to_csv(RAW / "markets.csv.gz", index=False, compression="gzip")
    if len(d):
        print(len(d), "markets;", d.groupby("series_ticker").size().to_dict(), flush=True)
        print("status:", d.status.value_counts().to_dict(), flush=True)
        (RAW / "market_sample.json").write_text(json.dumps(rows[:3], indent=1, default=str))
    return d


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def trades(http: Http, max_minutes: float) -> None:
    t0 = time.time()
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
    vol = m.get("volume_fp", m.get("volume"))
    m["vol"] = pd.to_numeric(vol, errors="coerce").fillna(0)
    m["n_in_event"] = m.groupby("event_ticker").ticker.transform("size")
    done_path = RAW / "trades_done.csv"
    done = set(pd.read_csv(done_path).ticker) if done_path.exists() else set()
    todo = m[m.status.isin(["settled", "finalized", "determined"]) & (m.vol > 0) & (m.n_in_event <= 4)
             & ~m.ticker.isin(done)].copy()
    todo["closed"] = pd.to_datetime(todo.get("close_time"), utc=True, errors="coerce")
    todo = todo.sort_values("closed", ascending=False)
    cutoff = json.loads((RAW / "cutoff.json").read_text())
    tcut = pd.Timestamp(cutoff.get("trades_created_ts") or "1970-01-01T00:00:00Z")
    print(len(todo), "settled match markets to fetch;", len(done), "done; trades cutoff", tcut, flush=True)
    (RAW / "trades").mkdir(parents=True, exist_ok=True)
    run = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    buf, part, n_m, n_t = [], 0, 0, 0
    new_done = not done_path.exists()
    fd = open(done_path, "a", newline="")
    wd = csv.DictWriter(fd, fieldnames=["ticker", "n_trades", "volume", "first_ts", "last_ts", "fetched_at"])
    if new_done:
        wd.writeheader()

    def flush():
        nonlocal buf, part
        if not buf:
            return
        df = pd.DataFrame(buf)
        df.to_parquet(RAW / "trades" / f"part-{run}-{part:03d}.parquet", index=False, compression="zstd")
        buf, part = [], part + 1
        fd.flush()

    for r in todo.itertuples():
        if (time.time() - t0) / 60 > max_minutes:
            print("time budget reached", flush=True)
            break
        got = {}
        tiers = [("/markets/trades", {"ticker": r.ticker})]
        if pd.isna(r.closed) or r.closed - pd.Timedelta(days=30) < tcut:
            tiers.append(("/historical/trades", {"ticker": r.ticker}))
        for path, params in tiers:
            try:
                for t in paged(http, path, "trades", params):
                    got[t.get("trade_id") or (t.get("created_time"), t.get("count_fp"))] = t
            except RuntimeError as e:
                print(r.ticker, str(e)[:160], flush=True)
        rows = [{"ticker": r.ticker, "ts": t.get("created_time"),
                 "yes_price": _num(t.get("yes_price_dollars", (t.get("yes_price") or 0) / 100)),
                 "count": _num(t.get("count_fp", t.get("count"))),
                 "taker_side": t.get("taker_side"), "is_block": bool(t.get("is_block_trade", False))}
                for t in got.values()]
        buf += rows
        ts = sorted(x["ts"] for x in rows if x["ts"])
        wd.writerow({"ticker": r.ticker, "n_trades": len(rows), "volume": sum(x["count"] for x in rows),
                     "first_ts": ts[0] if ts else "", "last_ts": ts[-1] if ts else "",
                     "fetched_at": run})
        n_m += 1
        n_t += len(rows)
        if len(buf) >= 250_000:
            flush()
        if n_m % 500 == 0:
            print(f"{n_m} markets, {n_t} trades, {(time.time() - t0) / 60:.0f} min", flush=True)
    flush()
    fd.close()
    left = len(todo) - n_m
    print(f"{n_m} markets fetched this run ({n_t} trades); {left} left", flush=True)
    (RAW / "trades_left.txt").write_text(str(left))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["markets", "trades", "all"])
    ap.add_argument("--max-minutes", type=float, default=330)
    a = ap.parse_args()
    http = Http(delay=0.07)
    if a.cmd in ("markets", "all"):
        markets(http)
    if a.cmd in ("trades", "all"):
        trades(http, a.max_minutes)


if __name__ == "__main__":
    main()
