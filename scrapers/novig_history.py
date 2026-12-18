"""Names, lines and settlements for every past Novig tennis market, from Novig's signed history API.

The public trade files give only IDs (marketId, outcomeId) and the public catalog lists only open
markets. The history API answers for any market, open or settled:
    GET /v3/history/markets/{marketId}   description, type, line (strike), start, status, and each
                                         outcome's id, name and result
    GET /v3/history/events/{eventId}     the match: description, start, status, Sportradar id
It needs a Novig API key. Use a READ-ONLY key, stored as the repository secrets NOVIG_KEY_ID and
NOVIG_PRIVATE_KEY (the same two secrets as in manulbets-web/goalie_saves, where this route was
first used for NHL props). The key is read from the environment and never written or printed.

Looks up every marketId in data/raw/novig/trades/ not yet fetched, most recently traded first,
then the events those markets belong to. Resumable.
-> data/raw/novig/history/markets_raw/part-*.jsonl.gz, events_raw/part-*.jsonl.gz (answers as given)
   data/raw/novig/history/markets.csv.gz, outcomes.csv.gz, events.csv.gz (tidy, rebuilt each run)
   data/raw/novig/history/done.csv, history_left.txt

    python scrapers/novig_history.py --max-minutes 300
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import csv
import datetime as dt
import glob
import gzip
import hashlib
import json
import os
import pathlib
import re
import sys
import textwrap
import threading
import time
import urllib.parse
import urllib.request
from urllib.error import HTTPError

import pandas as pd

RAW = pathlib.Path("data/raw/novig")
OUT = RAW / "history"
HOST = "https://api.novig.com"
UA = "TennisModel-research/0.1"


class Restricted(RuntimeError):
    pass


def _repair(pem: str) -> str:
    """Secrets pasted into GitHub often lose their line breaks; rebuild a standard PEM."""
    m = re.search(r"-----BEGIN ([A-Z ]+)-----(.*?)-----END \1-----", pem.replace("\\n", "\n"), re.S)
    if not m:
        return pem
    body = re.sub(r"\s+", "", m.group(2))
    return f"-----BEGIN {m.group(1)}-----\n" + "\n".join(textwrap.wrap(body, 64)) + f"\n-----END {m.group(1)}-----\n"


class Signed:
    """NOVIG-V3 request signing (the scheme in manulbets-web/goalie_saves tools/novig_history.py)."""

    def __init__(self):
        from cryptography.hazmat.primitives import serialization
        self.key_id = os.environ.get("NOVIG_KEY_ID", "").strip()
        pem = os.environ.get("NOVIG_PRIVATE_KEY", "")
        if not self.key_id or not pem.strip():
            print("NO_KEY: NOVIG_KEY_ID / NOVIG_PRIVATE_KEY are not set in this repository's secrets.", flush=True)
            sys.exit(3)
        self.key = serialization.load_pem_private_key(_repair(pem).encode(), None)

    def get(self, path: str, retries: int = 6):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec, ed25519
        for attempt in range(retries):
            ts = str(int(time.time() * 1000))
            text = "\n".join(["NOVIG-V3", ts, "GET", path, "", hashlib.sha256(b"").hexdigest()]).encode()
            sig = self.key.sign(text) if isinstance(self.key, ed25519.Ed25519PrivateKey) \
                else self.key.sign(text, ec.ECDSA(hashes.SHA256()))
            req = urllib.request.Request(HOST + path, headers={
                "Novig-Key-Id": self.key_id, "Novig-Timestamp": ts, "Novig-Signature": base64.b64encode(sig).decode(),
                "User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = r.read()
                    return 200, (json.loads(raw) if raw else {})
            except HTTPError as e:
                body = e.read()[:200].decode("utf-8", "replace")
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(float(e.headers.get("Retry-After") or 2 * (attempt + 1)))
                    continue
                if e.code == 404:
                    return 404, None
                if e.code == 451 or "RESTRICTED" in body:
                    raise Restricted(body)
                return e.code, {"error": body}
            except Exception as e:  # network trouble: try again, then give up on this one
                if attempt < retries - 1:
                    time.sleep(2 * (attempt + 1))
                    continue
                return -1, {"error": repr(e)[:200]}
        return -1, {"error": "retries exhausted"}


class Rate:
    def __init__(self, per_s: float):
        self.gap, self.lock, self.next = 1.0 / per_s, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(self.next, now)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


def iso_ms(ms):
    if ms in (None, ""):
        return ""
    return dt.datetime.fromtimestamp(int(ms) / 1000, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def traded_markets() -> pd.DataFrame:
    """Every marketId in the trade files with its type, league and last trade day."""
    rows = {}
    for f in sorted(glob.glob(str(RAW / "trades" / "*.csv.gz"))):
        day = pathlib.Path(f).name[:10]
        d = pd.read_csv(f, usecols=["marketId", "marketType", "league"], dtype=str).drop_duplicates("marketId")
        for mid, mt, lg in zip(d.marketId.values, d.marketType.values, d.league.values):
            rows[mid] = (mt, lg, day)
    return pd.DataFrame([(k, *v) for k, v in rows.items()], columns=["market_id", "market_type", "league", "last_day"])


def read_raw(kind: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(OUT / f"{kind}_raw" / "*.jsonl.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


def tidy() -> dict:
    """Rebuild the tidy tables from every saved answer.

    Outcome status is WIN, LOSS, TBD, or a number between 0 and 1 when the market was voided and
    paid at a fair value (the market's `voids` field says how voids are settled)."""
    ms = {m.get("marketId"): m for m in read_raw("markets")}
    mrows, orows = [], []
    for mid, m in ms.items():
        outs = m.get("outcomes") or []
        fee = m.get("fee") or {}
        mrows.append({"market_id": mid, "event_id": m.get("eventId"), "market_type": m.get("marketType"),
                      "description": m.get("description"), "strike": m.get("strike"), "status": m.get("status"),
                      "settled_utc": iso_ms(m.get("settledTs")), "voids": m.get("voids"),
                      "fee_charged": fee.get("charged"), "fee_pregame": (fee.get("preGame") or {}).get("coefficient"),
                      "fee_live": (fee.get("live") or {}).get("coefficient"), "n_outcomes": len(outs)})
        for k, o in enumerate(outs):
            orows.append({"outcome_id": o.get("outcomeId"), "market_id": mid, "index": k, "name": o.get("name"),
                          "side": o.get("side"), "status": o.get("status"), "subject_id": o.get("subjectId")})
    es = {e.get("eventId"): e for e in read_raw("events")}
    erows = [{"event_id": eid, "description": e.get("description"), "league": e.get("league"), "sport": e.get("sport"),
              "starts_utc": iso_ms(e.get("startsTs")), "status": e.get("status"),
              "home_id": (e.get("game") or {}).get("homeCompetitorId"), "away_id": (e.get("game") or {}).get("awayCompetitorId"),
              "sr_id": (e.get("ids") or {}).get("sr", "")} for eid, e in es.items()]
    for name, rows in (("markets", mrows), ("outcomes", orows), ("events", erows)):
        if rows:
            pd.DataFrame(rows).to_csv(OUT / f"{name}.csv.gz", index=False, compression="gzip")
    return {"markets": len(mrows), "outcomes": len(orows), "events": len(erows)}


def fetch_all(api: Signed, kind: str, ids: list[str], rate: Rate, workers: int, deadline: float, run: str) -> tuple[int, int, bool]:
    """Fetch /v3/history/<kind>/<id> for ids; write raw parts and done rows. Returns (fetched, left, restricted)."""
    (OUT / f"{kind}_raw").mkdir(parents=True, exist_ok=True)
    done_path = OUT / f"{kind}_done.csv"
    new = not done_path.exists()
    fd = open(done_path, "a", newline="")
    wd = csv.writer(fd)
    if new:
        wd.writerow(["id", "code", "fetched_at"])
    stop = threading.Event()
    restricted = [False]

    def one(i):
        if stop.is_set():
            return i, None, None
        rate.wait()
        try:
            code, body = api.get(f"/v3/history/{kind}/{i}")
        except Restricted as e:
            restricted[0] = True
            stop.set()
            print("Novig refused this runner's network region (HTTP 451):", str(e)[:120], flush=True)
            return i, None, None
        return i, code, body

    buf, rows, part, n = [], [], 0, 0

    def flush():
        nonlocal buf, rows, part
        if buf:
            with gzip.open(OUT / f"{kind}_raw" / f"part-{run}-{part:03d}.jsonl.gz", "wt", encoding="utf-8") as fh:
                for b in buf:
                    fh.write(json.dumps(b, separators=(",", ":")) + "\n")
            part += 1
        wd.writerows(rows)          # done rows only after their answers are on disk
        fd.flush()
        buf, rows = [], []

    it = iter(ids)
    with cf.ThreadPoolExecutor(workers) as ex:
        pending = set()
        exhausted = False
        while True:
            while not exhausted and not stop.is_set() and len(pending) < workers * 3:
                i = next(it, None)
                if i is None:
                    exhausted = True
                    break
                pending.add(ex.submit(one, i))
            if not pending:
                break
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                i, code, body = f.result()
                if code is None:
                    continue
                if code == 200 and body:
                    buf.append(body)
                    if n == 0:
                        print(f"first {kind} answer, fields:", sorted(body.keys()), flush=True)
                        o = (body.get("outcomes") or [{}])[0]
                        if o:
                            print("  outcome fields:", sorted(o.keys()), flush=True)
                if code in (200, 404):
                    rows.append([i, code, run])
                elif n < 5 or n % 500 == 0:
                    print(f"  {kind} {i}: HTTP {code} {str(body)[:120]}", flush=True)
                n += 1
                if n % 2000 == 0:
                    flush()
                    print(f"  {n}/{len(ids)} {kind}", flush=True)
            if time.time() > deadline and not stop.is_set():
                print("time budget reached", flush=True)
                stop.set()
    flush()
    fd.close()
    return n, max(len(ids) - n, 0), restricted[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=300)
    ap.add_argument("--per-s", type=float, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    api = Signed()
    t0 = time.time()
    deadline = t0 + a.max_minutes * 60
    run = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    rate = Rate(a.per_s)

    tm = traded_markets()
    done = set(pd.read_csv(OUT / "markets_done.csv", dtype=str).id) if (OUT / "markets_done.csv").exists() else set()
    todo = tm[~tm.market_id.isin(done)].sort_values(["last_day", "market_id"], ascending=[False, True])
    ids = todo.market_id.tolist()[: a.limit or None]
    print(f"{len(tm):,} traded tennis markets; {len(done):,} looked up; {len(ids):,} to fetch", flush=True)
    n, left, restricted = fetch_all(api, "markets", ids, rate, a.workers, deadline, run)
    left += max(len(todo) - len(ids), 0)

    ev_left = 0
    if not restricted:
        want = {m.get("eventId") for m in read_raw("markets")} - {None, ""}
        edone = set(pd.read_csv(OUT / "events_done.csv", dtype=str).id) if (OUT / "events_done.csv").exists() else set()
        eids = sorted(want - edone)
        print(f"{len(want):,} events referenced; {len(eids):,} to fetch", flush=True)
        if eids:
            _, ev_left, restricted = fetch_all(api, "events", eids, rate, a.workers, deadline, run)
    counts = tidy()
    (OUT / "history_left.txt").write_text(str(left + ev_left))
    (OUT / "summary.json").write_text(json.dumps({"run": run, "traded_markets": len(tm), **counts, "left": left + ev_left,
                                                  "restricted": restricted}, indent=1))
    print(f"markets fetched this run {n:,}; left {left:,} markets, {ev_left:,} events; tidy tables {counts}; "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
