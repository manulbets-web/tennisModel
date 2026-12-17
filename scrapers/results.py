"""Results, odds, match statistics and player facts from open datasets.

  valuebetennis  Valuebetennis "Résultats et cotes de tennis depuis 2021" (CC BY 4.0):
                 every ATP/WTA singles match it captured from 2021, ITF and Challenger
                 included: tournament, category, surface, round, set scores, duration,
                 and Pinnacle opening and last pre-match odds for both players.
                 Yearly files from https://www.valuebetennis.com/datasets/ ; a re-run
                 fetches the current and previous year again (pass --all for every year).
                 If the site refuses us, the same rows are taken from the copy kept in
                 sumeetamin/tennis-history-data (data/odds/atp_wta_match_odds.csv).
                 -> data/raw/valuebetennis/matches_<year>.csv.gz, terms.html, meta.json
  charting       The Tennis Abstract Match Charting Project (CC BY-NC-SA 4.0): shot-by-shot
                 charted matches, mostly tour level, updated through late Nov 2026. Keeps
                 the match lists, the serve/return/rally summary tables and the 2020s points.
                 -> data/raw/charting/*.csv.gz, meta.json
  wikidata       Wikidata (CC0): every person with an ATP, WTA or ITF player ID, with
                 name, birth date, height, playing hand and sporting country.
                 -> data/raw/wikidata/players.csv.gz, meta.json

Usage (GitHub Actions):  python scrapers/results.py valuebetennis charting wikidata
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import pathlib
import shutil
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Blocked, Http, robots_allowed  # noqa: E402

RAW = pathlib.Path("data/raw")
GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"}
NOW = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")  # noqa: E731


def _clone(repo: str, dest: pathlib.Path, sparse: list[str] | None = None) -> str:
    shutil.rmtree(dest, ignore_errors=True)
    args = ["git", "clone", "-q", "--depth", "1"]
    if sparse:
        args += ["--filter=blob:none", "--sparse"]
    r = subprocess.run(args + [f"https://github.com/{repo}", str(dest)], capture_output=True, text=True, env=GIT_ENV)
    if r.returncode:
        raise RuntimeError(f"{repo}: {r.stderr.strip()[-200:]}")
    if sparse:
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *sparse],
                       check=True, capture_output=True, env=GIT_ENV)
    return subprocess.run(["git", "-C", str(dest), "log", "-1", "--format=%H %cI"],
                          capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- Valuebetennis
VBT = "https://www.valuebetennis.com"
VBT_FIRST = 2021
VBT_MIRROR = "sumeetamin/tennis-history-data"


def _vbt_frame(text: str) -> pd.DataFrame:
    sep = ";" if text[:2000].count(";") > text[:2000].count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def _vbt_save(out: pathlib.Path, year: int, d: pd.DataFrame, source: str, meta: dict) -> None:
    d.to_csv(out / f"matches_{year}.csv.gz", index=False, compression="gzip")
    dates = d["date"].str[:10] if "date" in d else pd.Series(dtype=str)
    meta["years"][str(year)] = {"rows": len(d), "first": dates.min(), "last": dates.max(), "source": source,
                                "categories": d.get("categorie", pd.Series(dtype=str)).value_counts().to_dict()}
    print(year, len(d), "matches", dates.min(), "to", dates.max(), "from", source, flush=True)


def valuebetennis(all_years: bool = False) -> None:
    out = RAW / "valuebetennis"
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"years": {}}
    meta.update({"source": f"{VBT}/donnees.htm", "license": "CC BY 4.0 (attribute Valuebetennis)",
                 "fetched_at": NOW()})
    this_year = dt.date.today().year
    years = [y for y in range(VBT_FIRST, this_year + 1)
             if all_years or y >= this_year - 1 or not (out / f"matches_{y}.csv.gz").exists()]
    http = Http(delay=3.0)
    missing = []
    try:
        if robots_allowed(f"{VBT}/donnees.htm"):
            r = http.get(f"{VBT}/donnees.htm")
            if r.status_code == 200:
                (out / "terms.html").write_text(r.text)
        for y in years:
            url = f"{VBT}/datasets/valuebetennis-matchs-{y}.csv"
            if not robots_allowed(url):
                print("robots.txt disallows", url, flush=True)
                missing.append(y)
                continue
            r = http.get(url)
            if r.status_code != 200 or len(r.content) < 500:
                print(y, "HTTP", r.status_code, flush=True)
                missing.append(y)
                continue
            r.encoding = "utf-8-sig"
            _vbt_save(out, y, _vbt_frame(r.text), url, meta)
    except Blocked as e:
        print("Valuebetennis refused:", e, flush=True)
        missing = [y for y in years if str(y) not in meta["years"] or y >= this_year - 1]
    if missing:
        print("taking", missing, "from the", VBT_MIRROR, "copy", flush=True)
        tmp = pathlib.Path("/tmp/vbt_mirror")
        head = _clone(VBT_MIRROR, tmp, ["/data/odds/atp_wta_match_odds.csv"])
        d = pd.read_csv(tmp / "data/odds/atp_wta_match_odds.csv", dtype=str, keep_default_na=False)
        for y in missing:
            _vbt_save(out, y, d[d["date"].str[:4] == str(y)], f"github.com/{VBT_MIRROR}@{head}", meta)
    mp.write_text(json.dumps(meta, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- Match Charting Project
MCP = "JeffSackmann/tennis_MatchChartingProject"
MCP_KEEP = ["matches", "stats-Overview", "stats-ServeBasics", "stats-KeyPointsServe", "stats-KeyPointsReturn",
            "stats-SvBreakTotal", "stats-ReturnOutcomes", "stats-Rally", "points-2020s"]


def charting() -> None:
    out = RAW / "charting"
    out.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path("/tmp/mcp")
    head = _clone(MCP, tmp)
    meta = {"repo": MCP, "head": head, "fetched_at": NOW(),
            "license": "CC BY-NC-SA 4.0 (Tennis Abstract Match Charting Project): attribution, non-commercial"}
    for g in "mw":
        for k in MCP_KEEP:
            src = tmp / f"charting-{g}-{k}.csv"
            if not src.exists():
                continue
            with open(src, "rb") as f, gzip.open(out / f"{g}_{k}.csv.gz", "wb", compresslevel=6) as o:
                shutil.copyfileobj(f, o)
        m = pd.read_csv(tmp / f"charting-{g}-matches.csv", encoding="latin1", dtype=str)
        dcol = next(c for c in m.columns if c.lower().startswith("date"))
        d = pd.to_datetime(m[dcol], format="%Y%m%d", errors="coerce")
        meta[g] = {"matches": len(m), "last": str(d.max().date()), "since_2026_06": int((d >= "2026-06-01").sum())}
        print(g, meta[g], flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- Wikidata
WDQS = "https://query.wikidata.org/sparql"
ID_PROPS = {"atp_id": "P536", "wta_id": "P597", "itf_id": "P599"}
HANDS = {"Q3039938": "R", "Q789447": "L", "Q1153856": "A"}
QUERY = """SELECT ?p ?id ?name ?dob ?height ?hand ?iso WHERE {
  ?p wdt:%s ?id .
  OPTIONAL { ?p rdfs:label ?name FILTER(LANG(?name) = "en") }
  OPTIONAL { ?p wdt:P569 ?dob }
  OPTIONAL { ?p p:P2048/psn:P2048/wikibase:quantityAmount ?height }
  OPTIONAL { ?p wdt:P741 ?hand }
  OPTIONAL { ?p wdt:P1532/wdt:P298 ?iso }
}"""


def wikidata() -> None:
    out = RAW / "wikidata"
    out.mkdir(parents=True, exist_ok=True)
    http = Http(delay=5.0, timeout=120)
    http.s.headers["Accept"] = "application/sparql-results+json"
    frames, meta = [], {"source": WDQS, "license": "CC0", "fetched_at": NOW()}
    for col, prop in ID_PROPS.items():
        time.sleep(5)
        r = http.s.post(WDQS, data={"query": QUERY % prop}, timeout=120)
        if r.status_code != 200:
            print(col, "HTTP", r.status_code, r.text[:200], flush=True)
            meta[col] = f"HTTP {r.status_code}"
            continue
        rows = [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
        d = pd.DataFrame(rows)
        d["qid"] = d["p"].str.rsplit("/", n=1).str[-1]
        d = d.rename(columns={"id": col}).drop(columns="p")
        frames.append(d)
        meta[col] = len(d)
        print(col, len(d), "rows", flush=True)
    if not frames:
        raise RuntimeError("no Wikidata answers")
    d = pd.concat(frames, ignore_index=True)
    d["hand"] = d.get("hand", pd.Series(dtype=str)).str.rsplit("/", n=1).str[-1].map(HANDS)
    d["dob"] = d.get("dob", pd.Series(dtype=str)).str[:10]
    d["height_cm"] = (pd.to_numeric(d.get("height"), errors="coerce") * 100).round()
    agg = {c: (lambda s: ";".join(sorted(set(s.dropna().astype(str)))) or None)
           for c in ["name", "dob", "height_cm", "hand", "iso", *ID_PROPS] if c in d}
    p = d.groupby("qid").agg(agg).reset_index()
    p.to_csv(out / "players.csv.gz", index=False, compression="gzip")
    meta["players"] = len(p)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(len(p), "players;", {c: int(p[c].notna().sum()) for c in p.columns}, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["valuebetennis", "charting", "wikidata"])
    ap.add_argument("--all", action="store_true", help="Valuebetennis: fetch every year again")
    a = ap.parse_args()
    failed = []
    for w in a.what:
        try:
            valuebetennis(a.all) if w == "valuebetennis" else {"charting": charting, "wikidata": wikidata}[w]()
        except Exception as e:
            failed.append(w)
            print(w, "failed:", repr(e)[:300], flush=True)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
