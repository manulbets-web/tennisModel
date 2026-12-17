"""Print the raw shape of Kalshi's candlestick answers for a market in the historical tier
and one in the live tier, to see which fields carry quotes."""
import json
import sys
import pathlib

import pandas as pd
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scrapers.kalshi import API, RAW  # noqa: E402

m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False)
m["closed"] = pd.to_datetime(m.close_time, utc=True, errors="coerce")
m["vol"] = pd.to_numeric(m.volume_fp, errors="coerce").fillna(0)
cut = pd.Timestamp(json.loads((RAW / "cutoff.json").read_text())["market_settled_ts"])
print("cutoff", cut)
s = requests.Session()
s.headers.update({"User-Agent": "TennisModel-research/0.1"})
for label, sel in (("historical", (m.closed < cut - pd.Timedelta(days=20)) & (m.closed > cut - pd.Timedelta(days=40))),
                   ("older", m.closed < cut - pd.Timedelta(days=150)), ("live", m.closed > cut + pd.Timedelta(days=20))):
    r = m[sel & m.series_ticker.eq("KXATPMATCH") & (m.vol > 1000)].sort_values("vol", ascending=False).iloc[0]
    end = int(r.closed.timestamp()) + 60
    print("=====", label, r.ticker, r.closed)
    for path in (f"/historical/markets/{r.ticker}/candlesticks", f"/series/{r.series_ticker}/markets/{r.ticker}/candlesticks"):
        for period, span in ((1, 3 * 3600), (60, 30 * 3600)):
            resp = s.get(f"{API}{path}", params={"start_ts": end - span, "end_ts": end, "period_interval": period}, timeout=60)
            txt = resp.text
            try:
                j = resp.json()
                c = j.get("candlesticks") or []
                print(path.split("/")[1], "period", period, "->", resp.status_code, "keys", list(j.keys()), "candles", len(c))
                if c:
                    print("  first:", json.dumps(c[0])[:700])
                    print("  last: ", json.dumps(c[-1])[:700])
            except Exception:
                print(path.split("/")[1], "period", period, "->", resp.status_code, txt[:300])
