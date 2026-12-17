"""Player information and results from two free, keyless sources.

  sackmann     Jeff Sackmann's tennis_atp / tennis_wta GitHub repositories: player
               bios (hand, birth date, country, height), rankings, and match files
               (tour, qualifying + Challenger, ITF/futures) with serve and return
               statistics -> data/raw/sackmann/*.csv.gz, plus meta.json saying how
               recent each file is.
  tennisdata   tennis-data.co.uk yearly result files for the ATP and WTA tours:
               scores, rankings, and closing odds from several books (Pinnacle among
               them) -> data/raw/tennis_data/{atp,wta}_<year>.csv.gz

Usage (GitHub Actions):
    python scrapers/players.py sackmann tennisdata
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Http  # noqa: E402

RAW = pathlib.Path("data/raw")
YEARS = range(2018, dt.date.today().year + 1)


def sackmann() -> None:
    out = RAW / "sackmann"
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for repo in ("tennis_atp", "tennis_wta"):
        tmp = pathlib.Path("/tmp") / repo
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/JeffSackmann/{repo}", str(tmp)],
                       check=True)
        last = subprocess.run(["git", "-C", str(tmp), "log", "-1", "--format=%cI %s"],
                              capture_output=True, text=True).stdout.strip()
        meta[repo] = {"last_commit": last, "files": {}}
        tour = "atp" if repo.endswith("atp") else "wta"
        pats = [rf"^{tour}_players\.csv$", rf"^{tour}_rankings_(current|20s)\.csv$",
                rf"^{tour}_matches_(\d{{4}})\.csv$", rf"^{tour}_matches_qual_(chall|itf)_(\d{{4}})\.csv$",
                rf"^{tour}_matches_futures_(\d{{4}})\.csv$"]
        for f in sorted(tmp.glob("*.csv")):
            if not any(re.match(p, f.name) for p in pats):
                continue
            yr = re.search(r"_(\d{4})\.csv$", f.name)
            if yr and int(yr.group(1)) < YEARS.start:
                continue
            d = pd.read_csv(f, low_memory=False, encoding="latin-1")
            d.to_csv(out / (f.name + ".gz"), index=False, compression="gzip")
            info = {"rows": len(d)}
            for c in ("tourney_date", "ranking_date"):
                if c in d:
                    info["latest"] = str(pd.to_numeric(d[c], errors="coerce").max())
            meta[repo]["files"][f.name] = info
        print(repo, last, {k: v.get("latest") for k, v in meta[repo]["files"].items() if "matches" in k}, flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def tennisdata() -> None:
    http = Http(delay=1.5)
    out = RAW / "tennis_data"
    out.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        for tour, folder in (("atp", f"{y}"), ("wta", f"{y}w")):
            got = None
            for ext in ("xlsx", "xls"):
                r = http.get(f"http://www.tennis-data.co.uk/{folder}/{y}.{ext}")
                if r.status_code == 200 and len(r.content) > 1000:
                    try:
                        got = pd.read_excel(io.BytesIO(r.content))
                        break
                    except Exception as e:
                        print(tour, y, ext, "unreadable:", repr(e)[:120], flush=True)
            if got is None:
                print(tour, y, "not found", flush=True)
                continue
            got.to_csv(out / f"{tour}_{y}.csv.gz", index=False, compression="gzip")
            print(tour, y, len(got), "matches; latest", got.get("Date", pd.Series(dtype=str)).max(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["sackmann", "tennisdata"])
    a = ap.parse_args()
    for w in a.what:
        try:
            {"sackmann": sackmann, "tennisdata": tennisdata}[w]()
        except Exception as e:
            print(w, "failed:", repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
