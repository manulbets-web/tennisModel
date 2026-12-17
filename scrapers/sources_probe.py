"""Which sources answer GitHub's runners, and what do they hold? One request each.
Writes data/raw/probe/sources.json (status, size, content type, a snippet)."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Blocked, Http  # noqa: E402

BROWSER = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/131.0 Safari/537.36")
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
http = Http(delay=1.0, ua=BROWSER, max_429=1)
out = []


def probe(name, url, **kw):
    try:
        r = http.get(url, **kw)
        code, body, ctype = r.status_code, r.text, r.headers.get("content-type", "")
    except Blocked as e:
        code, body, ctype = 403, str(e), ""
    except Exception as e:
        code, body, ctype = -1, repr(e), ""
    out.append({"name": name, "url": url, "code": code, "bytes": len(body), "type": ctype, "snippet": body[:1500]})
    print(code, len(body), name, body[:200].replace("\n", " "), flush=True)
    return code, body


# Sofascore: results for every level, per-match statistics, surface, players
c, b = probe("sofascore schedule", "https://api.sofascore.com/api/v1/sport/tennis/scheduled-events/2026-12-10")
if c != 200:
    c, b = probe("sofascore schedule (www)", "https://www.sofascore.com/api/v1/sport/tennis/scheduled-events/2026-12-10")
if c == 200:
    evs = json.loads(b).get("events") or []
    if evs:
        e = next((x for x in evs if x.get("status", {}).get("type") == "finished"), evs[0])
        base = "https://api.sofascore.com/api/v1" if "api.sofascore" in out[-1]["url"] else "https://www.sofascore.com/api/v1"
        probe("sofascore event", f"{base}/event/{e['id']}")
        probe("sofascore statistics", f"{base}/event/{e['id']}/statistics")
        probe("sofascore player", f"{base}/team/{e['homeTeam']['id']}")
        probe("sofascore pbp", f"{base}/event/{e['id']}/point-by-point")
        probe("sofascore odds", f"{base}/event/{e['id']}/odds/1/all")
# ESPN: per-match summary (stats?)
probe("espn summary", "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/summary?event=187758")
probe("espn core competition", "https://sports.core.api.espn.com/v2/sports/tennis/leagues/atp/events/865-2026/competitions/187758")
# ITF results (Challenger-level and below)
probe("itf calendar", "https://www.itftennis.com/tennis/api/TournamentApi/GetCalendar?circuitCode=MT&searchString="
      "&skip=0&take=5&nationCodes=&zoneCodes=&dateFrom=2026-12-01&dateTo=2026-12-31&indoorOutdoor=&categories="
      "&isOrderAscending=true&orderField=startDate&surfaceCodes=")
# WTA's own API
probe("wta tournaments", "https://api.wtatennis.com/tennis/tournaments/?page=0&pageSize=5&from=2026-11-01&to=2026-12-31")
probe("wta rankings", "https://api.wtatennis.com/tennis/players/ranked?page=0&pageSize=5&type=rankSingles&sort=asc")
# ATP's site
probe("atp results archive", "https://www.atptour.com/en/scores/results-archive?year=2026")
probe("atp challenger rankings", "https://www.atptour.com/en/rankings/singles?rankRange=1-100")
# Tennis Abstract (Sackmann's site; same licence)
probe("tennis abstract player", "https://www.tennisabstract.com/jsmatches/JannikSinner.js")
# Tennis Explorer (results for all levels, surfaces, average odds)
probe("tennisexplorer results", "https://www.tennisexplorer.com/results/?type=atp-single&year=2026&month=12&day=10")
# OddsPortal tennis (average closing odds; worked for darts)
probe("oddsportal tennis", "https://www.oddsportal.com/tennis/results/")
# Kalshi event metadata and series rules
probe("kalshi events", f"{KALSHI}/events?series_ticker=KXATPMATCH&limit=3")
probe("kalshi series", f"{KALSHI}/series/KXATPMATCH")
probe("kalshi itf events", f"{KALSHI}/events?series_ticker=KXITFMATCH&limit=2")

p = pathlib.Path("data/raw/probe")
p.mkdir(parents=True, exist_ok=True)
(p / "sources.json").write_text(json.dumps(out, indent=1))
