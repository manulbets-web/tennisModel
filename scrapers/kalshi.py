"""Kalshi tennis: every market, and every trade on settled match markets.

Kalshi's market-data endpoints need no key. Kalshi splits its data into a live
tier and a historical tier: markets that settled before `market_settled_ts`
(and trades filled before `trades_created_ts`) from GET /historical/cutoff are
only served by the /historical/... endpoints, so both tiers are read.

  series    every Sports series whose tags or title say tennis (table tennis
            excluded) -> data/raw/kalshi/series.json
  markets   every market of those series, live and historical tiers
            -> data/raw/kalshi/markets.csv.gz
  events    every event of those series with its competition (tournament and draw)
            -> data/raw/kalshi/events.csv.gz
  trades    every trade on each settled market in PRIORITY order (tour and Challenger
            winners first), fetched in parallel and reduced to one-minute bars (count,
            contracts, VWAP, OHLC, contracts bought by yes- and no-takers, largest
            trade) -> data/raw/kalshi/bars_1m/part-*.parquet, plus
            data/raw/kalshi/trades_done.csv (one row per market). Resumable.

Usage (GitHub Actions):
    python scrapers/kalshi.py markets
    python scrapers/kalshi.py trades --max-minutes 330
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import pathlib
import re
import sys
import threading
import time

import pandas as pd
import requests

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


def events(http: Http) -> pd.DataFrame:
    """Every event of the tennis series: title, sub_title and the competition (tournament
    and draw, e.g. "Next Gen ATP Finals Men Singles"). /events serves all events,
    historical ones included. -> data/raw/kalshi/events.csv.gz"""
    series = json.loads((RAW / "series.json").read_text())
    rows = []
    for s_ in series:
        t = s_["ticker"]
        for e in paged(http, "/events", "events", {"series_ticker": t}, limit=200):
            pm = e.get("product_metadata") or {}
            rows.append({"event_ticker": e.get("event_ticker"), "series_ticker": t, "title": e.get("title"),
                         "sub_title": e.get("sub_title"), "competition": pm.get("competition"),
                         "competition_scope": pm.get("competition_scope"),
                         "mutually_exclusive": e.get("mutually_exclusive"),
                         "last_updated_ts": e.get("last_updated_ts")})
    d = pd.DataFrame(rows).drop_duplicates("event_ticker")
    d.to_csv(RAW / "events.csv.gz", index=False, compression="gzip")
    detail = {}
    for s_ in series:     # each series' own record holds its rules (retirement, no-start, ...)
        r = http.get(f"{API}/series/{s_['ticker']}")
        if r.status_code == 200:
            detail[s_["ticker"]] = r.json().get("series")
    (RAW / "series_detail.json").write_text(json.dumps(detail, indent=1))
    print(len(d), "events;", d.competition.notna().mean().round(3), "with a competition;",
          d.competition.nunique(), "competitions", flush=True)
    return d


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


# Fetch order: (series regex, closed on/after, closed before). Markets matching none are skipped.
PRIORITY = [
    (r"^KX(?:ATP|WTA)(?:CHALLENGER)?MATCH$", "2026-08-01", None),     # tour + Challenger winners, Novig era
    (r"^KX(?:ATP|WTA)(?:CHALLENGER)?MATCH$", None, "2026-08-01"),     # the same, earlier
    (r"^KXITFW?MATCH$", "2026-08-01", None),                      # ITF winners, Novig era
    (r"^KXITFW?MATCH$", None, "2026-08-01"),
    (r"^KX(?:ATP|WTA)(?:CHALLENGER)?(?:SETWINNER|GSPREAD|GTOTAL|GAMESPREAD|GAMETOTAL|TOTALSETS|SSPREAD)$", None, None),
    (r"^KX(?:UNITEDCUP|DAVISCUP|LAVERCUP)MATCH$", None, None),
    (r"DOUBLES$", None, None),
]


class Rate:
    """Shared request pacing for the worker threads (requests per second)."""
    def __init__(self, per_s: float):
        self.gap, self.next, self.lock = 1.0 / per_s, time.time(), threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


def _pages_rate(sess, rate: Rate, path: str, params: dict) -> list[dict]:
    out, cursor = [], None
    while True:
        p = dict(params, limit=1000)
        if cursor:
            p["cursor"] = cursor
        for attempt in range(8):
            rate.wait()
            try:
                r = sess.get(f"{API}{path}", params=p, timeout=60)
            except Exception:
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(float(r.headers.get("Retry-After") or 2 * (attempt + 1)), 60)); continue
            break
        if r.status_code == 404:
            return out
        if r.status_code >= 400:
            raise RuntimeError(f"{path} -> {r.status_code}: {r.text[:160]}")
        j = r.json()
        out += j.get("trades") or []
        cursor = j.get("cursor")
        if not cursor or not j.get("trades"):
            return out


def bars(ticker: str, trades: list[dict]) -> pd.DataFrame:
    """One-minute bars of a market's trades: count, contracts, VWAP, OHLC of the yes
    price, contracts bought by yes-takers and no-takers, largest trade."""
    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame({"ts": pd.to_datetime([x.get("created_time") for x in trades], utc=True, format="ISO8601"),
                      "p": [_num(x.get("yes_price_dollars", (x.get("yes_price") or 0) / 100)) for x in trades],
                      "q": [_num(x.get("count_fp", x.get("count"))) for x in trades],
                      "yes": [x.get("taker_side") == "yes" for x in trades]}).sort_values("ts")
    t["minute"] = t.ts.dt.floor("min")
    t["pq"] = t.p * t.q
    t["qy"] = t.q.where(t.yes, 0.0)
    g = t.groupby("minute")
    b = pd.DataFrame({"n": g.size(), "contracts": g.q.sum(), "pq": g.pq.sum(), "open": g.p.first(),
                      "high": g.p.max(), "low": g.p.min(), "close": g.p.last(), "taker_yes": g.qy.sum(),
                      "max_trade": g.q.max()}).reset_index()
    b["vwap"] = (b.pq / b.contracts.where(b.contracts > 0)).astype("float32")
    b = b.drop(columns="pq")
    b.insert(0, "ticker", ticker)
    for c in ("contracts", "open", "high", "low", "close", "taker_yes", "max_trade"):
        b[c] = b[c].astype("float32")
    b["n"] = b.n.astype("int32")
    return b


def plan(m: pd.DataFrame, done: set) -> pd.DataFrame:
    m = m.copy()
    m["vol"] = pd.to_numeric(m.get("volume_fp", m.get("volume")), errors="coerce").fillna(0)
    m["closed"] = pd.to_datetime(m.close_time, utc=True, errors="coerce")
    m = m[m.status.isin(["settled", "finalized", "determined"]) & (m.vol > 0) & ~m.ticker.isin(done)]
    m["prio"] = 99
    for i, (rx, lo, hi) in enumerate(PRIORITY):
        hit = m.series_ticker.str.contains(rx, regex=True) & (m.prio == 99)
        if lo:
            hit &= m.closed >= pd.Timestamp(lo, tz="UTC")
        if hi:
            hit &= m.closed < pd.Timestamp(hi, tz="UTC")
        m.loc[hit, "prio"] = i
    return m[m.prio < 99].sort_values(["prio", "closed"], ascending=[True, False])


def trades(http: Http, max_minutes: float, workers: int = 12, per_s: float = 12) -> None:
    """Every trade of each planned market, reduced to one-minute bars (see `bars`)."""
    t0 = time.time()
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
    done_path = RAW / "trades_done.csv"
    if done_path.exists():
        dd = pd.read_csv(done_path, dtype={"error": str})
        done = set(dd.ticker[dd.error.isna() | (dd.error == "")])
    else:
        done = set()
    todo = plan(m, done)
    cutoff = json.loads((RAW / "cutoff.json").read_text())
    tcut = pd.Timestamp(cutoff.get("trades_created_ts") or "1970-01-01T00:00:00Z")
    print(len(todo), "markets planned;", todo.groupby("prio").size().to_dict(), "|", len(done), "done;",
          "trades cutoff", tcut, flush=True)
    out = RAW / "bars_1m"
    out.mkdir(parents=True, exist_ok=True)
    run = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    rate = Rate(per_s)
    local = threading.local()

    def fetch(r):
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"User-Agent": "TennisModel-research/0.1"})
        got = {}
        paths = ["/markets/trades"]
        if pd.isna(r.closed) or r.closed - pd.Timedelta(days=30) < tcut:
            paths.append("/historical/trades")
        err = ""
        for path in paths:
            try:
                for x in _pages_rate(local.s, rate, path, {"ticker": r.ticker}):
                    got[x.get("trade_id") or (x.get("created_time"), x.get("count_fp"))] = x
            except RuntimeError as e:
                err = str(e)[:120]
        return r, bars(r.ticker, list(got.values())), len(got), err

    new_done = not done_path.exists()
    fd = open(done_path, "a", newline="")
    wd = csv.DictWriter(fd, fieldnames=["ticker", "series_ticker", "n_trades", "n_bars", "contracts",
                                        "first_ts", "last_ts", "fetched_at", "error"])
    if new_done:
        wd.writeheader()
    buf, rows_buf, part, n_m, n_t = [], 0, 0, 0, 0

    def flush():
        nonlocal buf, rows_buf, part
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(out / f"part-{run}-{part:03d}.parquet",
                                                         index=False, compression="zstd")
            buf, rows_buf, part = [], 0, part + 1
        fd.flush()

    it = iter(todo.itertuples())
    stop = False
    with cf.ThreadPoolExecutor(workers) as ex:
        pending = set()
        while True:
            while not stop and len(pending) < workers * 3:
                r = next(it, None)
                if r is None:
                    stop = True
                    break
                pending.add(ex.submit(fetch, r))
            if not pending:
                break
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                r, b, n, err = f.result()
                if len(b):
                    buf.append(b)
                    rows_buf += len(b)
                wd.writerow({"ticker": r.ticker, "series_ticker": r.series_ticker, "n_trades": n,
                             "n_bars": len(b), "contracts": float(b.contracts.sum()) if len(b) else 0,
                             "first_ts": b.minute.min().isoformat() if len(b) else "",
                             "last_ts": b.minute.max().isoformat() if len(b) else "",
                             "fetched_at": run, "error": err})
                n_m += 1
                n_t += n
                if n_m % 1000 == 0:
                    print(f"{n_m} markets, {n_t} trades, {(time.time() - t0) / 60:.0f} min", flush=True)
            if rows_buf >= 400_000:
                flush()
            if not stop and (time.time() - t0) / 60 > max_minutes:
                print("time budget reached: finishing the markets in flight", flush=True)
                stop = True
    flush()
    fd.close()
    left = len(todo) - n_m
    print(f"{n_m} markets this run ({n_t} trades); {left} left", flush=True)
    (RAW / "trades_left.txt").write_text(str(left))


def _cv(c: dict, side: str, f: str) -> float:
    # live markets: "close_dollars"; the historical tier (settled before the cutoff): "close"
    d = c.get(side) or {}
    v = d.get(f + "_dollars", d.get(f))
    return float(v) if v not in (None, "") else float("nan")


# Candles of historical-tier markets fetched before this time were read with the live field
# names and came back empty; they are fetched again.
HIST_FIELDS_FIXED = "20261217T163000"


def _candles(sess, rate: Rate, r, start: int, end: int, period: int, hist: bool) -> list[dict]:
    path = (f"/historical/markets/{r.ticker}/candlesticks" if hist
            else f"/series/{r.series_ticker}/markets/{r.ticker}/candlesticks")
    for attempt in range(8):
        rate.wait()
        try:
            resp = sess.get(f"{API}{path}", params={"start_ts": start, "end_ts": end, "period_interval": period},
                            timeout=60)
        except Exception:
            time.sleep(3 * (attempt + 1)); continue
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2 * (attempt + 1)); continue
        break
    if resp.status_code != 200:
        raise RuntimeError(f"{path} -> {resp.status_code}: {resp.text[:120]}")
    out = []
    for c in resp.json().get("candlesticks") or []:
        out.append({"ticker": r.ticker, "ts": int(c.get("end_period_ts") or 0),
                    "bid_o": _cv(c, "yes_bid", "open"), "bid_h": _cv(c, "yes_bid", "high"),
                    "bid_l": _cv(c, "yes_bid", "low"), "bid_c": _cv(c, "yes_bid", "close"),
                    "ask_o": _cv(c, "yes_ask", "open"), "ask_h": _cv(c, "yes_ask", "high"),
                    "ask_l": _cv(c, "yes_ask", "low"), "ask_c": _cv(c, "yes_ask", "close"),
                    "p_close": _cv(c, "price", "close"), "p_mean": _cv(c, "price", "mean"),
                    "volume": _num(c.get("volume_fp", c.get("volume"))),
                    "oi": _num(c.get("open_interest_fp", c.get("open_interest")))})
    return out


def candles(http: Http, max_minutes: float, prio_max: int = 1, workers: int = 10, per_s: float = 10) -> None:
    """Quote history from Kalshi's candlesticks for the markets in PRIORITY groups
    0..prio_max (tour and Challenger match winners by default):
      candles_1h       hourly yes bid / yes ask OHLC, last and mean price, volume, open
                       interest over the market's whole life
      candles_1m_last  one-minute candles for the 6 hours before the market closed (the
                       run-up to the start and the match itself), kept only for minutes
                       where the quote changed or something traded
    -> data/raw/kalshi/candles_1h/, candles_1m_last/, candles_done.csv. Resumable."""
    t0 = time.time()
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
    done_path = RAW / "candles_done.csv"
    cutoff = json.loads((RAW / "cutoff.json").read_text())
    mcut = pd.Timestamp(cutoff.get("market_settled_ts") or "1970-01-01T00:00:00Z")
    if done_path.exists():
        dd = pd.read_csv(done_path, dtype={"error": str, "fetched_at": str})
        ok = dd.error.isna() | (dd.error == "")
        hist_tickers = set(m.ticker[pd.to_datetime(m.close_time, utc=True, errors="coerce") < mcut])
        stale = dd.ticker.isin(hist_tickers) & (dd.fetched_at < HIST_FIELDS_FIXED)
        done = set(dd.ticker[ok & ~stale]) - set(dd.ticker[stale & ~dd.ticker.isin(dd.ticker[ok & ~stale])])
    else:
        done = set()
    todo = plan(m, done)
    todo = todo[todo.prio <= prio_max]
    todo["opened"] = pd.to_datetime(todo.open_time, utc=True, errors="coerce")
    print(len(todo), "markets planned for candles;", len(done), "done", flush=True)
    for d in ("candles_1h", "candles_1m_last"):
        (RAW / d).mkdir(parents=True, exist_ok=True)
    run = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    rate = Rate(per_s)
    local = threading.local()

    def fetch(r):
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"User-Agent": "TennisModel-research/0.1"})
        end = int(r.closed.timestamp()) + 60
        start = int((r.opened if pd.notna(r.opened) else r.closed - pd.Timedelta(days=7)).timestamp())
        start = max(start, end - 4990 * 3600)
        hist = r.closed < mcut
        h, mm, err = [], [], ""
        try:
            h = _candles(local.s, rate, r, start, end, 60, hist)
            mm = _candles(local.s, rate, r, end - 6 * 3600, end, 1, hist)
        except RuntimeError as e:
            err = str(e)[:120]
        if mm:
            x = pd.DataFrame(mm)
            q = x[["bid_c", "ask_c"]].fillna(-1)
            keep = (q.diff().abs().sum(axis=1) > 0) | (x.volume > 0)
            keep.iloc[0] = True
            mm = x[keep]
        else:
            mm = pd.DataFrame()
        return r, pd.DataFrame(h), mm, err

    new_done = not done_path.exists()
    fd = open(done_path, "a", newline="")
    wd = csv.DictWriter(fd, fieldnames=["ticker", "n_1h", "n_1m", "fetched_at", "error"])
    if new_done:
        wd.writeheader()
    b1h, b1m, part, n_m = [], [], 0, 0

    def flush():
        nonlocal b1h, b1m, part
        for buf, d in ((b1h, "candles_1h"), (b1m, "candles_1m_last")):
            if buf:
                pd.concat(buf, ignore_index=True).to_parquet(RAW / d / f"part-{run}-{part:03d}.parquet",
                                                             index=False, compression="zstd")
        b1h, b1m, part = [], [], part + 1
        fd.flush()

    it = iter(todo.itertuples())
    stop = False
    with cf.ThreadPoolExecutor(workers) as ex:
        pending = set()
        while True:
            while not stop and len(pending) < workers * 3:
                r = next(it, None)
                if r is None:
                    stop = True
                    break
                pending.add(ex.submit(fetch, r))
            if not pending:
                break
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                r, h, mm, err = f.result()
                if len(h):
                    b1h.append(h)
                if len(mm):
                    b1m.append(mm)
                wd.writerow({"ticker": r.ticker, "n_1h": len(h), "n_1m": len(mm), "fetched_at": run, "error": err})
                n_m += 1
                if n_m == 1:
                    print("first:", r.ticker, len(h), "hourly,", len(mm), "minute rows", err, flush=True)
                if n_m % 2000 == 0:
                    print(f"{n_m} markets, {(time.time() - t0) / 60:.0f} min", flush=True)
                    flush()
            if not stop and (time.time() - t0) / 60 > max_minutes:
                print("time budget reached: finishing the markets in flight", flush=True)
                stop = True
    flush()
    fd.close()
    left = len(todo) - n_m
    print(f"{n_m} markets this run; {left} left", flush=True)
    (RAW / "candles_left.txt").write_text(str(left))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["markets", "events", "trades", "candles", "all"])
    ap.add_argument("--max-minutes", type=float, default=330)
    a = ap.parse_args()
    http = Http(delay=0.07)
    if a.cmd in ("markets", "all"):
        markets(http)
    if a.cmd in ("events", "all"):
        events(http)
    if a.cmd in ("trades", "all"):
        trades(http, a.max_minutes)
    if a.cmd == "candles":
        candles(http, a.max_minutes)


if __name__ == "__main__":
    main()
