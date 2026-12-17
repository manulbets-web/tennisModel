"""Save a few full Tennis Explorer pages (results day, tournament, player, match) and robots.txt."""
import pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Http  # noqa: E402
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
h = Http(delay=2.0, ua=UA)
out = pathlib.Path("data/raw/probe/te"); out.mkdir(parents=True, exist_ok=True)
B = "https://www.tennisexplorer.com"
(out / "robots.txt").write_text(h.get(f"{B}/robots.txt").text)
pages = {"results_atp_2026-12-10.html": f"{B}/results/?type=atp-single&year=2026&month=12&day=10",
         "results_wta_2026-08-20.html": f"{B}/results/?type=wta-single&year=2026&month=08&day=20"}
for name, url in pages.items():
    (out / name).write_text(h.get(url).text)
t = (out / "results_wta_2026-08-20.html").read_text()
links = {k: re.findall(rf'href="(/{k}/[^"]+)"', t) for k in ("player", "match-detail", "[a-z-]+/2026")}
print({k: v[:3] for k, v in links.items()})
p = re.findall(r'href="(/player/[^"/]+/)"', t)
m = re.findall(r'href="(/match-detail/\?id=\d+)"', t)
tour = re.findall(r'href="(/[a-z0-9-]+/2026/(?:wta-women|atp-men|itf-women|itf-men)/)"', t)
for name, url in (("player.html", p[:1]), ("match.html", m[:1]), ("tournament.html", tour[:1])):
    if url:
        (out / name).write_text(h.get(B + url[0]).text)
        print(name, url[0])
