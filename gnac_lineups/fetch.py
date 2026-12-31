"""Polite, cached HTTP fetching."""

import hashlib
import time
from pathlib import Path

import requests

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36 gnac-lineups/0.1")


class Fetcher:
    def __init__(self, cache_dir="data/html", delay=1.5, timeout=30):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self._last = 0.0

    def path_for(self, url: str) -> Path:
        h = hashlib.sha1(url.encode()).hexdigest()[:16]
        return self.cache / f"{h}.html"

    def get(self, url: str, refresh=False) -> str:
        p = self.path_for(url)
        if p.exists() and not refresh:
            return p.read_text(encoding="utf-8", errors="replace")
        wait = self.delay - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.session.get(url, timeout=self.timeout)
        self._last = time.time()
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
        (p.with_suffix(".url")).write_text(url)
        return r.text
