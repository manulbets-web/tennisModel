"""Which Novig public catalog queries return finished tennis events and settled markets?
Writes data/raw/novig/probe.json (status code and a snippet for each query)."""
import datetime as dt
import gzip
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Http  # noqa: E402

API = "https://api.novig.com/v3/public"
RAW = pathlib.Path("data/raw/novig")
http = Http(delay=0.4)
lo = int(dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
hi = int(dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc).timestamp() * 1000)
old_market = "01a07917-32a9-77d1-8bdf-810f0d815e26"
ev_id = None
f = RAW / "catalog" / "events_ATP.jsonl.gz"
if f.exists():
    with gzip.open(f, "rt") as fh:
        evs = [json.loads(x) for x in fh]
    fin = [e for e in evs if e.get("status") == "FINAL"]
    ev_id = (fin or evs)[0]["eventId"]
q = []
for st in ["FINAL", "SETTLED", "CLOSED", "COMPLETED", "RESOLVED", "CLOSED_POSTGAME", "OPEN_LIVE", "LIVE", "ALL"]:
    q.append(("/catalog/events", {"league": "ATP", "status": st, "startsAfter": lo, "startsBefore": hi, "limit": 50}))
for st in ["SETTLED", "CLOSED", "RESOLVED", "FINAL", "SUSPENDED", "GRADED", "ALL"]:
    q.append(("/catalog/markets", {"league": "ATP", "status": st, "startsAfter": lo, "startsBefore": hi, "limit": 50}))
for k in ["marketId", "marketIds", "ids", "id"]:
    q.append(("/catalog/markets", {k: old_market}))
q += [(f"/catalog/markets/{old_market}/book", {"depth": 1}), (f"/markets/{old_market}", {}),
      (f"/catalog/markets/{old_market}/trades", {}), ("/catalog/leagues", {}), ("/catalog/sports", {})]
if ev_id:
    q += [(f"/catalog/events/{ev_id}", {}), ("/catalog/markets", {"eventId": ev_id, "limit": 50}),
          ("/catalog/markets", {"eventIds": ev_id, "limit": 50})]
out = []
for path, params in q:
    r = http.get(f"{API}{path}", params=params)
    body = r.text
    try:
        j = r.json()
        n = len(j.get("items", [])) if isinstance(j, dict) else None
        sts = sorted({str(i.get("status")) for i in j.get("items", [])}) if isinstance(j, dict) else None
    except ValueError:
        n, sts = None, None
    out.append({"path": path, "params": params, "code": r.status_code, "n_items": n, "statuses": sts,
                "snippet": body[:400]})
    print(r.status_code, path, params, "items:", n, sts, body[:160].replace("\n", " "), flush=True)
(RAW / "probe.json").write_text(json.dumps(out, indent=1))
