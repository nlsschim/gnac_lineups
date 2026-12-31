"""Find box score links on each team's Sidearm schedule page."""

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .config import GNAC_TEAMS, SPORT_PATH, canonical_team

SLUG_RX = re.compile(r"/stats/(\d{4}-\d{2})/([^/]+)/boxscore/(\d+)")


def schedule_url(base, season):
    return f"{base.rstrip('/')}/sports/{SPORT_PATH}/schedule/{season}"


def boxscore_links(html, base):
    soup = BeautifulSoup(html, "lxml")
    out = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "boxscore" not in href.lower() or href.lower().endswith(".pdf"):
            continue
        url = urljoin(base + "/", href)
        m = SLUG_RX.search(url)
        slug = m.group(2) if m else ""
        if not slug:
            # older layout: /boxscore.aspx?id=123&path=wbball -- read opponent from the game row
            row = a.find_parent(["li", "tr", "div"], class_=re.compile("schedule-game|sidearm-schedule"))
            opp = row.find(class_=re.compile("opponent-name")) if row else None
            slug = opp.get_text(" ", strip=True) if opp else ""
        out[url] = slug.replace("-", " ")
    return out


def discover(fetcher, season, conference_only=True, teams=None, log=print):
    from collections import Counter
    games = []
    dropped = Counter()
    for t in teams or GNAC_TEAMS:
        url = schedule_url(t["base"], season)
        try:
            html = fetcher.get(url)
        except Exception as ex:  # noqa: BLE001
            log(f"  ! {t['name']}: could not load schedule ({ex})")
            continue
        links = boxscore_links(html, t["base"])
        kept = unknown = 0
        for link, opp in links.items():
            opp_c = canonical_team(opp)
            if conference_only and not opp_c and opp.strip():
                dropped[opp] += 1
                continue
            if not opp.strip():
                # opponent not readable from the link or schedule row: keep it, `build` reads the
                # team names from the box score itself and drops it there if it isn't a GNAC game
                unknown += 1
            games.append(dict(site_team=t["name"], opponent=opp_c or opp or "?", url=link))
            kept += 1
        log(f"  {t['name']}: {len(links)} box scores, kept {kept}"
            + (f" (incl. {unknown} with opponent not shown in the link; checked at build)" if unknown else ""))
    if dropped:
        log("  Opponents treated as non-conference (add any GNAC ones to aliases in config.py):")
        for opp, n in dropped.most_common():
            log(f"     {n:3d}  {opp!r}")
    return games
