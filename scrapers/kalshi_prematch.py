"""Quotes around the start of each match for Kalshi's tennis derivative markets and the
match-winner market they belong to.

Derivative series (ATP, WTA and their Challenger versions): set winner, exact set score, total
games, game spread, total sets, set spread. For every match that has at least one of these with
volume, fetch one-minute candles (yes bid / yes ask / last price / volume) for
    the derivative markets that traded (set winner: one side per set), and
    one side of the match-winner market,
over the 6.5 hours before the match-winner market closed, which covers the run-up, the start
and the match. Rows are kept only for minutes where the quote changed or something traded
(plus the first), so the state at any minute is the last row at or before it.

-> data/raw/kalshi/prematch/part-<shard>-<run>-NNN.parquet, prematch_done_<shard>.csv
Resumable; split into shards so several runners can work at once.

    python scrapers/kalshi_prematch.py --shard 0 --shards 3 --max-minutes 120
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import pathlib
import sys
import threading
import time
import zlib

import pandas as pd
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scrapers.kalshi import HIST_FIELDS_FIXED, RAW, Rate, _candles  # noqa: E402

DERIV_RX = r"^KX(?:ATP|WTA)(?:CHALLENGER)?(?:SETWINNER|EXACTMATCH|GTOTAL|GAMETOTAL|GSPREAD|GAMESPREAD|TOTALSETS|SSPREAD)$"
WIN_RX = r"^KX(?:ATP|WTA)(?:CHALLENGER)?MATCH$"
WINDOW_S = int(6.5 * 3600)


def plan() -> pd.DataFrame:
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
    m["series"] = m.event_ticker.str.split("-").str[0]
    m["key"] = m.ticker.str.split("-").str[1]
    m["tour"] = m.series.str.extract(r"^KX((?:ATP|WTA)(?:CHALLENGER)?)")[0]
    m["vol"] = pd.to_numeric(m.volume_fp, errors="coerce").fillna(0)
    m["closed"] = pd.to_datetime(m.close_time, utc=True, errors="coerce")
    m = m[m.status.isin(["settled", "finalized", "determined"]) & m.closed.notna()]
    d = m[m.series.str.contains(DERIV_RX, regex=True) & (m.vol > 0) & m.result.isin(["yes", "no"])].copy()
    # set winner: the side with more volume, sets 1 and 2 only
    sw = d.series.str.endswith("SETWINNER")
    setno = d.ticker.str.split("-").str[2]
    d = d[~sw | setno.isin(["1", "2"])]
    sw = d.series.str.endswith("SETWINNER")
    d = pd.concat([d[~sw], d[sw].sort_values("vol", ascending=False).drop_duplicates("event_ticker")])
    w = m[m.series.str.contains(WIN_RX, regex=True)].copy()
    w["mk"] = w.tour + ":" + w.key
    d["mk"] = d.tour + ":" + d.key
    w = w[w.mk.isin(set(d.mk))]
    end = w.groupby("mk").closed.max()
    w = w.sort_values("vol", ascending=False).drop_duplicates("mk")
    out = pd.concat([d, w], ignore_index=True)
    out["end"] = out.mk.map(end)
    out = out[out.end.notna()]               # derivative markets with no match-winner market are skipped
    out["shard_key"] = out.mk.map(lambda s: zlib.crc32(s.encode()))
    return out[["ticker", "series", "series_ticker", "event_ticker", "mk", "closed", "end", "vol", "shard_key"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=120)
    ap.add_argument("--per-s", type=float, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--since", default="2026-06-18",
                    help="only matches that ended on or after this day (older candles answered very slowly on 17 Dec 2026)")
    a = ap.parse_args()
    t0 = time.time()
    todo = plan()
    todo = todo[todo.shard_key % a.shards == a.shard]
    out = RAW / "prematch"
    out.mkdir(parents=True, exist_ok=True)
    done_path = RAW / f"prematch_done_{a.shard}.csv"
    # done = markets with at least one quote or price in a saved part, plus those fetched with no
    # rows after the historical field names were fixed. (A stopped run can list a market in the
    # done file before its part is written; and historical-tier markets fetched before the fix
    # were saved as one empty row.)
    done = set()
    for f in out.glob("*.parquet"):
        x = pd.read_parquet(f, columns=["ticker", "bid_c", "ask_c", "p_close"])
        done |= set(x.ticker[x.bid_c.notna() | x.ask_c.notna() | x.p_close.notna()].unique())
    for f in RAW.glob("prematch_done_*.csv"):
        dd = pd.read_csv(f, dtype={"error": str, "fetched_at": str})
        done |= set(dd.ticker[(dd.error.isna() | (dd.error == "")) & (dd.n == 0) & (dd.fetched_at >= HIST_FIELDS_FIXED)])
    if a.since:
        todo = todo[todo.end >= pd.Timestamp(a.since, tz="UTC")]
    todo = todo[~todo.ticker.isin(done)].sort_values("end", ascending=False)
    cutoff = json.loads((RAW / "cutoff.json").read_text())
    mcut = pd.Timestamp(cutoff.get("market_settled_ts") or "1970-01-01T00:00:00Z")
    print(len(todo), "markets to fetch in shard", a.shard, "of", a.shards, ";", len(done), "done", flush=True)
    run = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    rate = Rate(a.per_s)
    local = threading.local()

    def fetch(r):
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"User-Agent": "TennisModel-research/0.1"})
        end = int(r.end.timestamp()) + 60
        rows, err = [], ""
        try:
            rows = _candles(local.s, rate, r, end - WINDOW_S, end, 1, r.closed < mcut)
        except Exception as e:      # an unanswered request must not stop the run
            err = repr(e)[:120]
        if rows:
            x = pd.DataFrame(rows)
            q = x[["bid_c", "ask_c"]].fillna(-1)
            keep = (q.diff().abs().sum(axis=1) > 0) | (x.volume > 0)
            keep.iloc[0] = True
            x = x[keep]
        else:
            x = pd.DataFrame()
        return r, x, err

    new = not done_path.exists()
    fd = open(done_path, "a", newline="")
    wd = csv.DictWriter(fd, fieldnames=["ticker", "n", "fetched_at", "error"])
    if new:
        wd.writeheader()
    buf, part, n_m, n_err = [], 0, 0, 0

    def flush():
        nonlocal buf, part
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(out / f"part-{a.shard}-{run}-{part:03d}.parquet", index=False,
                                                         compression="zstd")
        buf, part = [], part + 1
        fd.flush()

    it = iter(todo.itertuples())
    stop = False
    with cf.ThreadPoolExecutor(a.workers) as ex:
        pending = set()
        while True:
            while not stop and len(pending) < a.workers * 3:
                r = next(it, None)
                if r is None:
                    stop = True
                    break
                pending.add(ex.submit(fetch, r))
            if not pending:
                break
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                r, x, err = f.result()
                if len(x):
                    buf.append(x)
                n_err += bool(err)
                wd.writerow({"ticker": r.ticker, "n": len(x), "fetched_at": run, "error": err})
                n_m += 1
                if n_m == 1:
                    print("first:", r.ticker, len(x), "rows", err, flush=True)
                if n_m % 2000 == 0:
                    print(f"{n_m} markets, {n_err} errors, {(time.time() - t0) / 60:.0f} min", flush=True)
                    flush()
            if not stop and (time.time() - t0) / 60 > a.max_minutes:
                print("time budget reached", flush=True)
                stop = True
    flush()
    fd.close()
    print(f"{n_m} markets this run, {n_err} errors; {len(todo) - n_m} left", flush=True)


if __name__ == "__main__":
    main()
