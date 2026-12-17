"""Player information and results from free, keyless sources.

  github       public GitHub datasets, cloned and filtered to the files we use:
                 JeffSackmann/tennis_atp, tennis_wta (the originals; they stopped updating
                   at the end of 2024 and refused anonymous clones in Dec 2026)
                 Aneeshers/tennis-sackmann-archive (a mirror of Sackmann's repos)
               -> data/raw/players/<repo>/*.csv.gz and data/raw/players/meta.json saying
               which repo answered, its last commit and each file's latest date.
  espn         ESPN's public tennis scoreboard, one request per tour and day:
               tour-level matches with players, winners and set scores
               -> data/raw/espn/{atp,wta}_<year>.jsonl.gz

tennis-data.co.uk is not used: it refuses our requests and keeps copyright in its files.
Valuebetennis (scrapers/results.py) supplies results with Pinnacle odds instead.

Usage (GitHub Actions):
    python scrapers/players.py github espn
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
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
FIRST_YEAR = 2018
# Tennismylife/TML-Database is not used: since Oct 2026 its licence prohibits use in
# prediction models.
REPOS = ["JeffSackmann/tennis_atp", "JeffSackmann/tennis_wta", "Aneeshers/tennis-sackmann-archive"]
KEEP = re.compile(r"(players|rankings_current|rankings_20s|matches|ongoing|^\d{4}\.csv$)", re.I)


def _year_ok(name: str) -> bool:
    years = [int(y) for y in re.findall(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", name)]
    return not years or max(years) >= FIRST_YEAR


def github() -> None:
    meta = {}
    for repo in REPOS:
        tmp = pathlib.Path("/tmp") / repo.replace("/", "__")
        shutil.rmtree(tmp, ignore_errors=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}", str(tmp)],
                           capture_output=True, text=True, env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"})
        if r.returncode:
            meta[repo] = {"error": r.stderr.strip()[-200:]}
            print(repo, "not available:", r.stderr.strip()[-160:], flush=True)
            continue
        last = subprocess.run(["git", "-C", str(tmp), "log", "-1", "--format=%cI %s"],
                              capture_output=True, text=True).stdout.strip()
        out = RAW / "players" / repo.split("/")[1]
        out.mkdir(parents=True, exist_ok=True)
        files = {}
        for f in sorted(tmp.rglob("*.csv")):
            if not KEEP.search(f.name) or not _year_ok(f.name) or "doubles" in f.name or "amateur" in f.name:
                continue
            try:
                d = pd.read_csv(f, low_memory=False, encoding="latin-1")
            except Exception as e:
                print(repo, f.name, "unreadable:", repr(e)[:100], flush=True)
                continue
            rel = f.relative_to(tmp).as_posix().replace("/", "__")
            d.to_csv(out / (rel + ".gz"), index=False, compression="gzip")
            info = {"rows": len(d)}
            for c in ("tourney_date", "ranking_date", "Date", "date"):
                if c in d:
                    info["latest"] = str(d[c].dropna().astype(str).max())
                    break
            files[rel] = info
        meta[repo] = {"last_commit": last, "files": files}
        latest = max((v.get("latest", "") for k, v in files.items() if "match" in k.lower() or re.match(r"^\d{4}", k)),
                     default="")
        print(repo, "|", last, "|", len(files), "files | latest match date", latest, flush=True)
    (RAW / "players").mkdir(parents=True, exist_ok=True)
    (RAW / "players" / "meta.json").write_text(json.dumps(meta, indent=1))


def espn(start: str = "2025-01-01") -> None:
    """ESPN's public scoreboard: one request per tour and day; days already saved are skipped."""
    http = Http(delay=0.35)
    out = RAW / "espn"
    out.mkdir(parents=True, exist_ok=True)
    end = dt.date.today() - dt.timedelta(days=1)
    for tour in ("atp", "wta"):
        done_path = out / f"{tour}_days_done.txt"
        done = set(done_path.read_text().split()) if done_path.exists() else set()
        d = dt.date.fromisoformat(start)
        n_days = n_ev = 0
        while d <= end:
            day = d.isoformat()
            d += dt.timedelta(days=1)
            if day in done:
                continue
            r = http.get(f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard",
                         params={"dates": day.replace("-", "")})
            if r.status_code != 200:
                print(tour, day, r.status_code, flush=True)
                continue
            evs = r.json().get("events") or []
            with gzip.open(out / f"{tour}_{day[:4]}.jsonl.gz", "at") as f:
                for e in evs:
                    f.write(json.dumps({"day": day, "event": e}) + "\n")
            done.add(day)
            n_days += 1
            n_ev += len(evs)
        done_path.write_text("\n".join(sorted(done)))
        print(tour, n_days, "days read,", n_ev, "events", flush=True)
    try:
        for tour in ("atp", "wta"):
            r = http.get(f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/rankings")
            if r.status_code == 200:
                (out / f"{tour}_rankings_{dt.date.today()}.json").write_text(r.text)
    except Exception as e:
        print("rankings:", repr(e)[:120], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["github", "espn"])
    a = ap.parse_args()
    for w in a.what:
        try:
            {"github": github, "espn": espn}[w]()
        except Exception as e:
            print(w, "failed:", repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
