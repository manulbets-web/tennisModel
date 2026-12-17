"""Save OddsPortal's tennis results index and a few tournament results pages, to design a parser."""
import pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tennis.http import Http  # noqa: E402
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
h = Http(delay=5.0, ua=UA, max_429=2)
out = pathlib.Path("data/raw/probe/op"); out.mkdir(parents=True, exist_ok=True)
B = "https://www.oddsportal.com"
idx = h.get(f"{B}/tennis/results/").text
(out / "index.html").write_text(idx)
links = sorted(set(re.findall(r'href="(/tennis/[a-z0-9-]+/[a-z0-9-]+/results/)"', idx)))
print(len(links), "tournament results links", links[:30])
pick = [l for l in links if "challenger" in l][:1] + [l for l in links if "itf" in l][:1] + \
       [l for l in links if re.search(r"/atp-|/wta-", l)][:1]
for l in pick:
    t = h.get(B + l).text
    (out / (l.strip("/").replace("/", "__") + ".html")).write_text(t)
    print(l, len(t), "h2h links:", len(re.findall(r'href="/tennis/h2h/', t)), "| odds-like:", len(re.findall(r">\d+\.\d{2}<", t)))
