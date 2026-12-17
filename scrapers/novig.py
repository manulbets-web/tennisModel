"""Novig tennis: every trade from Novig's public daily trade files, plus its public catalog.

  trades    data.novig.com/reporting/trade-data/<YYYY-MM-DD>/trades.csv holds every
            Novig trade of the day, all sports (the files the CBB and NHL projects
            read). Tennis rows are kept with all their columns, one gzipped file
            per day -> data/raw/novig/trades/<day>.csv.gz. Rows per league and day
            go to data/raw/novig/leagues.csv so other sports' names are visible too.
  catalog   api.novig.com/v3/public (no key): one pull of tennis events and markets
            per league -> data/raw/novig/catalog/*.jsonl.gz (first pull, 16 Dec 2026).
  snapshot  what the catalog lists now, added to catalog/events_seen.csv.gz and
            markets_seen.csv.gz (names, start times, lines, outcome ids, Sportradar ids).
            The catalog drops finished markets, so this is the only way to keep their
            names and lines; coverage.json reports what share of traded markets is named.

Usage (GitHub Actions):
    python scrapers/novig.py trades --start 2026-08-01
    python scrapers/novig.py snapshot
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import io
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import UA, Http  # noqa: E402

TRADES_URL = "https://data.novig.com/reporting/trade-data/{day}/trades.csv"
API = "https://api.novig.com/v3/public"
RAW = pathlib.Path("data/raw/novig")
LEAGUE_RX = re.compile(r"ATP|WTA|ITF|TENNIS|CHALLENGER|WIMBLEDON|ROLAND|AUS.?OPEN|DAVIS|BJK", re.I)


def is_tennis(row: dict) -> bool:
    sport = (row.get("sport") or "").upper()
    if sport:
        return sport == "TENNIS"
    return bool(LEAGUE_RX.search(row.get("league") or ""))


def fetch_day(http: Http, day: str) -> tuple[int, int, dict] | None:
    """Stream one day's file (urllib, as the CBB project does: requests' raw stream
    closed early here). Returns (rows scanned, tennis rows kept, rows per league)."""
    req = urllib.request.Request(TRADES_URL.format(day=day), headers={"User-Agent": UA})
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise
    with resp:
        reader = csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8", newline=""))
        return _scan(reader, day)


def _scan(reader, day):
    cols = reader.fieldnames or []
    cols_path = RAW / "trade_columns.json"
    if not cols_path.exists():
        cols_path.write_text(json.dumps(cols))
    leagues: dict[tuple[str, str], int] = {}
    kept, n = [], 0
    for row in reader:
        n += 1
        k = ((row.get("sport") or "").upper(), row.get("league") or "")
        leagues[k] = leagues.get(k, 0) + 1
        if is_tennis(row):
            kept.append(row)
    (RAW / "trades").mkdir(parents=True, exist_ok=True)
    with gzip.open(RAW / "trades" / f"{day}.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(kept)
    return n, len(kept), leagues


def trades(http: Http, start: str, max_minutes: float, redo: bool = False) -> None:
    t0 = time.time()
    RAW.mkdir(parents=True, exist_ok=True)
    yesterday = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date() - dt.timedelta(days=1)
    d = dt.date.fromisoformat(start)
    missing_path = RAW / "days_missing.txt"
    missing = set(missing_path.read_text().split()) if missing_path.exists() else set()
    lpath = RAW / "leagues.csv"
    new_l = not lpath.exists()
    with open(lpath, "a", newline="") as fl:
        wl = csv.writer(fl)
        if new_l:
            wl.writerow(["day", "sport", "league", "trades"])
        while d <= yesterday:
            day = d.isoformat()
            d += dt.timedelta(days=1)
            if not redo and ((RAW / "trades" / f"{day}.csv.gz").exists() or day in missing):
                continue
            if (time.time() - t0) / 60 > max_minutes:
                print("time budget reached", flush=True)
                break
            t1 = time.time()
            try:
                res = fetch_day(http, day)
            except Exception as e:  # network trouble: try the day again next run
                print(day, "error:", repr(e)[:160], flush=True)
                continue
            if res is None:
                print(day, "no file", flush=True)
                missing.add(day)
                continue
            n, k, leagues = res
            for (sp, lg), c in sorted(leagues.items(), key=lambda kv: -kv[1]):
                wl.writerow([day, sp, lg, c])
            fl.flush()
            tl = {f"{sp}/{lg}": c for (sp, lg), c in leagues.items() if sp == "TENNIS" or LEAGUE_RX.search(lg)}
            print(f"{day}: {n} trades, {k} tennis {tl} ({time.time() - t1:.0f}s)", flush=True)
    # a day reported missing may simply not have been published yet: only keep old misses
    keep = {x for x in missing if x < (yesterday - dt.timedelta(days=3)).isoformat()}
    missing_path.write_text("\n".join(sorted(keep)))
    left, d = 0, dt.date.fromisoformat(start)
    while d <= yesterday:
        day = d.isoformat()
        left += not (RAW / "trades" / f"{day}.csv.gz").exists() and day not in missing
        d += dt.timedelta(days=1)
    (RAW / "days_left.txt").write_text(str(left))
    print(left, "days left", flush=True)


def _pages(http: Http, path: str, params: dict):
    after = None
    while True:
        q = dict(params, limit=5000)
        if after:
            q["after"] = after
        r = http.get(f"{API}{path}", params=q)
        if r.status_code >= 400:
            print(path, params, "->", r.status_code, r.text[:200], flush=True)
            return
        d = r.json()
        yield from d.get("items") or []
        after = d.get("next")
        if not after or not d.get("items"):
            return


def catalog(http: Http, start: str) -> None:
    """Tennis events and markets from the public catalog, past ones included if listed."""
    out = RAW / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    leagues = set()
    lpath = RAW / "leagues.csv"
    if lpath.exists():
        for r in csv.DictReader(open(lpath)):
            if r["sport"] == "TENNIS" or LEAGUE_RX.search(r["league"]):
                leagues.add(r["league"])
    leagues |= {"ATP", "WTA"}
    lo = int(dt.datetime.fromisoformat(start).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    hi = int((dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=14)).timestamp() * 1000)
    summary = {}
    for lg in sorted(leagues):
        ev = list(_pages(http, "/catalog/events", {"league": lg, "startsAfter": lo, "startsBefore": hi}))
        mk = list(_pages(http, "/catalog/markets", {"league": lg, "startsAfter": lo, "startsBefore": hi}))
        for name, items in (("events", ev), ("markets", mk)):
            with gzip.open(out / f"{name}_{re.sub(r'[^A-Za-z0-9]+', '_', lg)}.jsonl.gz", "wt") as f:
                for it in items:
                    f.write(json.dumps(it) + "\n")
        st = {}
        for e in ev:
            st[e.get("status")] = st.get(e.get("status"), 0) + 1
        first = min((e.get("startsTs") or 0) for e in ev) if ev else None
        summary[lg] = {"events": len(ev), "markets": len(mk), "event_status": st,
                       "earliest_event": dt.datetime.fromtimestamp(first / 1000, dt.timezone.utc).isoformat()
                       if first else None,
                       "market_types": sorted({m.get("marketType") for m in mk if m.get("marketType")})}
        print(lg, json.dumps(summary[lg]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


EV_COLS = ["eventId", "description", "sport", "league", "status", "startsTs", "sr_id", "oo_id"]
MK_COLS = ["marketId", "eventId", "description", "marketType", "strike", "status", "voids", "startsTs",
           "outcomes", "fee"]


def _merge(path: pathlib.Path, items: list[dict], key: str, cols: list[str], now: str) -> tuple[int, int]:
    """Add items to a 'seen' table: first_seen kept, everything else updated. Returns (new, total)."""
    import pandas as pd
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=cols + ["first_seen", "last_seen"])
    rows = []
    for it in items:
        r = {c: it.get(c) for c in cols}
        if "sr_id" in cols:
            r["sr_id"] = (it.get("ids") or {}).get("sr")
            r["oo_id"] = (it.get("ids") or {}).get("oo")
        for c in ("outcomes", "fee"):
            if c in r and r[c] is not None:
                r[c] = json.dumps(r[c])
        r["last_seen"] = now
        rows.append(r)
    new = pd.DataFrame(rows, columns=cols + ["last_seen"]).astype(str).drop_duplicates(key, keep="last")
    first = dict(zip(old[key], old.first_seen)) if len(old) else {}
    new["first_seen"] = new[key].map(first).fillna(now)
    n_new = int((~new[key].isin(old[key])).sum()) if len(old) else len(new)
    merged = pd.concat([old[~old[key].isin(new[key])], new], ignore_index=True)
    merged.to_csv(path, index=False, compression="gzip")
    return n_new, len(merged)


def snapshot(http: Http) -> None:
    """Save every tennis event and market the public catalog lists now (open, about to
    start or just finished) into catalog/events_seen.csv.gz and markets_seen.csv.gz.
    Novig drops markets from the catalog once they finish, so names and lines of a
    market are only kept if a snapshot ran while it was listed: coverage.json says
    what share of the markets traded since the first snapshot have been captured."""
    import pandas as pd
    out = RAW / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    now_dt = dt.datetime.now(dt.timezone.utc)
    now = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    leagues = {"ATP", "WTA"}
    lpath = RAW / "leagues.csv"
    if lpath.exists():
        leagues |= {r["league"] for r in csv.DictReader(open(lpath))
                    if r["sport"] == "TENNIS" or LEAGUE_RX.search(r["league"])}
    lo = int((now_dt - dt.timedelta(days=3)).timestamp() * 1000)
    hi = int((now_dt + dt.timedelta(days=30)).timestamp() * 1000)
    ev, mk = [], []
    # the first catalog pull (16 Dec) seeds the tables
    if not (out / "markets_seen.csv.gz").exists():
        for f in sorted(out.glob("events_*.jsonl.gz")):
            ev += [json.loads(x) for x in gzip.open(f, "rt")]
        for f in sorted(out.glob("markets_*.jsonl.gz")):
            mk += [json.loads(x) for x in gzip.open(f, "rt")]
    for lg in sorted(leagues):
        ev += list(_pages(http, "/catalog/events", {"league": lg, "startsAfter": lo, "startsBefore": hi}))
        mk += list(_pages(http, "/catalog/markets", {"league": lg, "startsAfter": lo, "startsBefore": hi}))
    ne, te = _merge(out / "events_seen.csv.gz", ev, "eventId", EV_COLS, now)
    nm, tm = _merge(out / "markets_seen.csv.gz", mk, "marketId", MK_COLS, now)
    # coverage of traded markets since the first snapshot
    seen = pd.read_csv(out / "markets_seen.csv.gz", dtype=str, usecols=["marketId", "first_seen"])
    since = seen.first_seen.min()[:10]
    days = sorted(f for f in (RAW / "trades").glob("*.csv.gz") if f.name[:10] >= since)
    cov = {"snapshot_at": now, "events_new": ne, "events_total": te, "markets_new": nm, "markets_total": tm,
           "coverage_since": since}
    if days:
        tr = pd.concat(pd.read_csv(f, dtype=str, usecols=["marketId", "marketType"]) for f in days)
        tr = tr.drop_duplicates("marketId")
        tr["named"] = tr.marketId.isin(seen.marketId)
        cov["traded_markets"] = len(tr)
        cov["named_share"] = round(float(tr.named.mean()), 3)
        cov["named_share_by_type"] = tr.groupby("marketType").named.mean().round(3).to_dict()
    (out / "coverage.json").write_text(json.dumps(cov, indent=1))
    print(json.dumps(cov), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["trades", "catalog", "snapshot", "all"])
    ap.add_argument("--start", default="2026-08-01")
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    http = Http(delay=0.3)
    if a.cmd in ("trades", "all"):
        trades(http, a.start, a.max_minutes, a.redo)
    if a.cmd in ("catalog", "all"):
        catalog(http, a.start)
    if a.cmd in ("snapshot", "all"):
        snapshot(http)


if __name__ == "__main__":
    main()
