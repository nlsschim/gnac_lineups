"""Read Sidearm roster pages: class year, position, height and previous school for each player.

Tries the table view first ({base}/sports/womens-basketball/roster/{season}?view=2), then the normal
page, and understands both the table layout and the player-card / list layouts. Writes
data/<season>/roster.csv with the same player_key the rest of the module uses (team|surname|first initial).
"""

import re

import pandas as pd
from bs4 import BeautifulSoup

from .aggregate import player_key
from .config import GNAC_TEAMS, SPORT_PATH

CLASS_RX = [
    (re.compile(r"\b(5th|fifth|grad(uate)?( student)?|gr\.?|gs)\b", re.I), 5),
    (re.compile(r"\b(sr\.?|senior)\b", re.I), 4),
    (re.compile(r"\b(jr\.?|junior)\b", re.I), 3),
    (re.compile(r"\b(so\.?|soph\.?|sophomore)\b", re.I), 2),
    (re.compile(r"\b(fr\.?|freshman|first[- ]year)\b", re.I), 1),
]
CLASS_NAME = {1: "Fr", 2: "So", 3: "Jr", 4: "Sr", 5: "Gr"}


def parse_class(text):
    """'R-Fr.' -> (1, True); 'Junior' -> (3, False); 'Gr.' -> (5, False); unknown -> (None, False)."""
    t = (text or "").strip()
    red = bool(re.search(r"\b(r-|rs\.?|redshirt)\s*", t, re.I))
    t2 = re.sub(r"\b(r-|rs\.?\s*|redshirt\s*)", "", t, flags=re.I)
    for rx, n in CLASS_RX:
        if rx.search(t2):
            return n, red
    return None, red


def parse_height(text):
    m = re.search(r"(\d)\s*['\-’]\s*(\d{1,2})", text or "")
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def _txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def _clean_name(name):
    name = re.sub(r"^\s*#?\d{1,2}\s+", "", name or "")
    name = re.sub(r"\s+", " ", name).strip()
    return name


def parse_roster(html):
    """Return a list of {name, number, class_year, redshirt, position, height_in, previous_school}."""
    soup = BeautifulSoup(html, "lxml")
    players = []
    # 1) table layout
    for table in soup.find_all("table"):
        head = table.find("thead") or table.find("tr")
        hdr = [_txt(c).lower() for c in head.find_all(["th", "td"])] if head else []
        if not hdr or not any("name" in h for h in hdr):
            continue
        ci = lambda *keys: next((i for i, h in enumerate(hdr) if any(k in h for k in keys)), None)  # noqa: E731
        i_name, i_num = ci("name"), ci("no", "#", "jersey")
        i_cls = ci("yr", "cl", "class", "year", "academic", "elig")
        i_pos, i_ht = ci("pos"), ci("ht", "height")
        i_prev = ci("previous", "last school", "high school", "hometown")
        if i_cls is None:
            continue
        for tr in (table.find("tbody") or table).find_all("tr"):
            cells = tr.find_all(["td", "th"])
            if len(cells) <= max(i for i in (i_name, i_cls) if i is not None):
                continue
            name = _clean_name(_txt(cells[i_name]))
            if not name or name.lower() in ("name",):
                continue
            cls, red = parse_class(_txt(cells[i_cls]))
            players.append(dict(
                name=name, number=_txt(cells[i_num]) if i_num is not None and i_num < len(cells) else "",
                class_year=cls, redshirt=red,
                position=_txt(cells[i_pos]) if i_pos is not None and i_pos < len(cells) else "",
                height_in=parse_height(_txt(cells[i_ht])) if i_ht is not None and i_ht < len(cells) else None,
                previous_school=_txt(cells[i_prev]) if i_prev is not None and i_prev < len(cells) else ""))
        if players:
            return players
    # 2) card / list layouts (class names differ between Sidearm versions)
    cards = soup.select("[class*=roster-player]:not([class*=roster-player-]), [class*=s-person-card]:not([class*=s-person-card__])"
                        ", li.sidearm-roster-player")
    seen = set()
    for c in cards:
        name_el = (c.select_one("[class*=player-name] a, [class*=person-details__personal-single-line] a, "
                                "[class*=s-person-details__personal] h3, h3 a, h3") or c.find("a"))
        name = _clean_name(_txt(name_el))
        if not name or name in seen:
            continue
        seen.add(name)
        text = _txt(c)
        cls_el = c.select_one("[class*=academic-year], [class*=class-year], [class*=s-person-details__bio-stats-item]")
        cls, red = parse_class(_txt(cls_el) if cls_el else text)
        pos_el = c.select_one("[class*=position]")
        ht_el = c.select_one("[class*=height]")
        prev_el = c.select_one("[class*=previous-school], [class*=highschool], [class*=high-school]")
        num_el = c.select_one("[class*=jersey], [class*=number]")
        players.append(dict(name=name, number=_txt(num_el), class_year=cls, redshirt=red, position=_txt(pos_el),
                            height_in=parse_height(_txt(ht_el) if ht_el else text),
                            previous_school=_txt(prev_el)))
    return players


def roster_urls(base, season):
    b = base.rstrip("/")
    return [f"{b}/sports/{SPORT_PATH}/roster/{season}?view=2", f"{b}/sports/{SPORT_PATH}/roster/{season}"]


def fetch_rosters(fetcher, season, teams=None, log=print):
    rows = []
    for t in teams or GNAC_TEAMS:
        got = []
        for url in roster_urls(t["base"], season):
            try:
                got = parse_roster(fetcher.get(url))
            except Exception as ex:  # noqa: BLE001
                log(f"  ! {t['name']}: {url} ({ex})")
                continue
            if got and any(p["class_year"] for p in got):
                break
        known = sum(1 for p in got if p["class_year"])
        log(f"  {t['name']}: {len(got)} players, class year for {known}")
        for p in got:
            name = p["name"]
            if "," not in name and " " in name:          # "First Last" -> "Last, First" for the player key
                first, last = name.rsplit(" ", 1)
                name = f"{last}, {first}"
            rows.append(dict(season=season, team=t["name"], player_key=player_key(t["name"], name),
                             name=p["name"], class_year=p["class_year"],
                             class_name=CLASS_NAME.get(p["class_year"], ""), redshirt=p["redshirt"],
                             position=p["position"], height_in=p["height_in"], previous_school=p["previous_school"]))
    return pd.DataFrame(rows)
