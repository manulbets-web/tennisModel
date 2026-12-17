"""Second round of source checks from GitHub's runners: match statistics and lower-tier
results, from open public sources only. Identifies itself honestly, reads each site's
robots.txt first and skips paths it disallows; sources that have refused us before are
not retried. Saves each response (up to 3 MB) under data/raw/probe/p2/ with a summary
of which keywords (serve statistics, player names) each page contains."""
import json
import pathlib
import re
import subprocess
import sys
import urllib.parse
import urllib.robotparser

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import UA, Blocked, Http  # noqa: E402

OUT = pathlib.Path("data/raw/probe/p2")
OUT.mkdir(parents=True, exist_ok=True)
http = Http(delay=2.0, ua=UA, max_429=1)
KEYS = ["Aces", "Double", "1st serve", "First serve", "service points", "Service Points", "break point",
        "Break Points", "Landaluce", "Fonseca", "Tien", "Kouame", "ITF", "Challenger", "M15", "W15"]
summary = []
robots: dict[str, urllib.robotparser.RobotFileParser] = {}


def allowed(url: str) -> bool:
    host = urllib.parse.urlsplit(url)
    base = f"{host.scheme}://{host.netloc}"
    if base not in robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = http.get(base + "/robots.txt")
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except Exception:
            rp.parse([])
        robots[base] = rp
    return robots[base].can_fetch(UA, url)


def probe(name, url):
    if not allowed(url):
        summary.append({"name": name, "url": url, "code": "robots.txt disallows"})
        print("robots.txt disallows", name, url, flush=True)
        return None, ""
    try:
        r = http.get(url)
        code, body = r.status_code, r.text
    except Blocked as e:
        code, body = 403, str(e)
    except Exception as e:
        code, body = -1, repr(e)
    hits = {k: body.count(k) for k in KEYS if k in body}
    fn = re.sub(r"[^A-Za-z0-9]+", "_", name)[:60] + (".json" if body[:1] in "{[" else ".html")
    if code == 200:
        (OUT / fn).write_text(body[:3_000_000])
    summary.append({"name": name, "url": url, "code": code, "bytes": len(body), "hits": hits,
                    "file": fn if code == 200 else None})
    print(code, len(body), name, hits, body[:120].replace("\n", " "), flush=True)
    return code, body


# ESPN's public core API (already used for scoreboards): per-competitor statistics, plays
E = "https://sports.core.api.espn.com/v2/sports/tennis/leagues/atp/events/865-2026/competitions/187768"
probe("espn competitor stats", f"{E}/competitors/11641/statistics")
probe("espn plays", f"{E}/plays")
# CoreTennis: results for every level
probe("coretennis home", "https://www.coretennis.net/majic/pageServer/0i010100m6/en/2026-CoreTennis-Stats-Home.html")
probe("coretennis challenger stats", "https://www.coretennis.net/majic/pageServer/0p010000mb/en/2026-ATP-Challengers-Stats.html")
# Tennis Temple: calendars and results for ATP, WTA, Challenger, ITF
probe("tennistemple atp", "https://en.tennistemple.com/competitions/atp")
# Tennis Live: results and match statistics
probe("tennislive home", "https://www.tennislive.net/")
# Tennis Abstract (Sackmann's site): Elo ratings by surface
probe("tennisabstract elo atp", "https://www.tennisabstract.com/reports/atp_elo_ratings.html")
probe("tennisabstract elo wta", "https://www.tennisabstract.com/reports/wta_elo_ratings.html")
# Hugging Face copy of the Sackmann archive: file list
probe("huggingface sackmann tree", "https://huggingface.co/api/datasets/Aneeshers/tennis-sackmann-archive/tree/main/atp")

for repo in ("JeffSackmann/tennis_MatchChartingProject", "JeffSackmann/tennis_pointbypoint",
             "JeffSackmann/tennis_slam_pointbypoint"):
    r = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}", "HEAD"], capture_output=True, text=True,
                       env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"})
    summary.append({"name": repo, "code": r.returncode, "out": (r.stdout or r.stderr)[:200]})
    print("git", repo, r.returncode, (r.stdout or r.stderr)[:120], flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
