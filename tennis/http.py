"""Polite HTTP helper for the scrapers (they run on GitHub Actions runners).

One request at a time with a fixed delay. 429 honours Retry-After; a 403 or a
Cloudflare challenge is raised as Blocked and never retried around.
"""
from __future__ import annotations

import time

import requests

UA = "TennisModel-research/0.1 (github.com/manulbets-web; research) python-requests"


class Blocked(RuntimeError):
    pass


_robots: dict = {}


def robots_allowed(url: str, ua: str = UA) -> bool:
    """True unless the site's robots.txt disallows this path for us."""
    import urllib.parse
    import urllib.robotparser
    p = urllib.parse.urlsplit(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": ua}, timeout=30)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except requests.RequestException:
            rp.parse([])
        _robots[base] = rp
    return _robots[base].can_fetch(ua, url)


class Http:
    def __init__(self, delay: float = 1.0, ua: str = UA, max_429: int = 6, timeout: float = 40):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept": "application/json, */*"})
        self.delay = delay
        self.max_429 = max_429
        self.timeout = timeout
        self._last = 0.0

    def get(self, url: str, **kw) -> requests.Response:
        r = None
        for attempt in range(self.max_429 + 1):
            wait = self.delay - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.s.get(url, timeout=self.timeout, **kw)
            except requests.RequestException:
                if attempt == self.max_429:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            self._last = time.time()
            if r.status_code == 429 and attempt < self.max_429:
                time.sleep(min(float(r.headers.get("Retry-After") or 10), 120))
                continue
            if r.status_code >= 500 and attempt < self.max_429:
                time.sleep(5 * (attempt + 1))
                continue
            break
        if r.status_code == 403 or "cf-chl" in r.text[:5000]:
            raise Blocked(f"{r.status_code} at {url}")
        return r
