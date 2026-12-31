"""Parse a Sidearm basketball box score page into a Game object.

The parser is deliberately layout-tolerant:
  * box score tables are any tables whose header has MIN and PTS;
  * play-by-play tables are tables in a play-by-play section (or whose caption
    mentions play-by-play / a period) with a MM:SS time cell per row;
  * scores, team and play text are detected per cell, not by fixed column.
Run `python -m gnac_lineups inspect <url-or-file>` to see what it found.
"""

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

from .config import canonical_team, norm
from .pbp import NameMatcher, Player, classify

TIME_RX = re.compile(r"^\d{1,2}:\d{2}(?:\.\d+)?$")
SAME_TIME_RX = re.compile(r"^(?:-{1,3}|\u2014|\u2013)$")   # "--" = same clock as previous row
SCORE_RX = re.compile(r"^\d{1,3}$|^\d{1,3}\s*-\s*\d{1,3}$")
# "2-0", "WWU 2-0 (-2)", "SM 4-4 (T)", "Saint Martin's 10-8 (+2)", "F-11 2-0 (+2)" (some sites show an internal
# team id like F-11 / F-30263 where the team abbreviation usually goes)
SCORE_CELL_RX = re.compile(
    r"^(?:(?:[A-Za-z]{1,3}-\d{1,6}|[A-Za-z][A-Za-z.'&\- ]{0,30})\s+)?(\d{1,3})\s*-\s*(\d{1,3})"
    r"(?:\s*\(\s*(?:[+-]?\d+|T|TIE|E|EVEN)\s*\))?$", re.I)
PERIOD_RX = re.compile(r"(\d+)(?:st|nd|rd|th)\s+(quarter|qtr|period|half)|\b(ot|overtime)\s*(\d*)|\b(\d)ot\b", re.I)


@dataclass
class Event:
    period: int
    clock: int            # seconds remaining in period
    text: str
    team: str = None      # "away" / "home" / None
    away_score: int = None
    home_score: int = None
    play: object = None


@dataclass
class Game:
    source: str
    away: str
    home: str
    away_canon: str
    home_canon: str
    away_pts: int
    home_pts: int
    date: str
    players: list
    events: list = field(default_factory=list)
    period_len: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def roster(self, side):
        return [p for p in self.players if p.team == side]


def _txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def _clock(s):
    m, sec = s.split(":")
    return int(m) * 60 + int(float(sec))


def _header_cells(table):
    thead = table.find("thead")
    row = thead.find_all("tr")[-1] if thead and thead.find_all("tr") else table.find("tr")
    return [_txt(c).upper() for c in row.find_all(["th", "td"])] if row else []


def _team_name_for_table(table):
    cap = table.find("caption")
    name = _txt(cap)
    if not name:
        prev = table.find_previous(["h2", "h3", "h4", "h5", "caption"])
        name = _txt(prev)
    name = re.sub(r"(?i)\b(box ?score|individual|player)?\s*stat(istic)?s?\b", "", name)
    name = re.sub(r"\(\d+-\d+.*?\)|\b\d+\b", "", name)
    name = re.sub(r"(?i)\bbox score\b", "", name)
    return re.sub(r"\s+", " ", name).strip(" -:|")


def _player_name(cell):
    cands = []
    a = cell.find("a")
    if a:
        cands.append(_txt(a))
    for sp in cell.find_all("span"):
        cands.append(_txt(sp))
    cands.append(_txt(cell))
    cands = [c for c in cands if c and re.search(r"[A-Za-z]", c)]
    with_sep = [c for c in cands if "," in c] or [c for c in cands if " " in c] or cands
    # prefer the shortest candidate that still looks like a full name (avoids doubled text)
    full = [c for c in with_sep if not re.match(r"^[A-Z]\.\s", c)]
    best = min(full or with_sep, key=len) if (full or with_sep) else ""
    return clean_player_name(best)


def clean_player_name(name):
    """Drop jersey numbers, starter stars and captain marks: '33 Garrison, Aspen*' -> 'Garrison, Aspen'."""
    name = name.replace("*", " ")
    name = re.sub(r"\((?:c|capt\.?|captain)\)", " ", name, flags=re.I)
    name = re.sub(r"(?<![\w])#?\d{1,2}(?![\w])", " ", name)
    name = re.sub(r"\s+,", ",", name)
    return re.sub(r"\s+", " ", name).strip(" ,-")


def _parse_box_tables(soup):
    out = []
    seen = set()
    for table in soup.find_all("table"):
        hdr = _header_cells(table)
        if not ("MIN" in hdr and "PTS" in hdr):
            continue
        try:
            pcol = next(i for i, h in enumerate(hdr) if h in ("PLAYER", "NAME", "PLAYERS") or "PLAYER" in h)
        except StopIteration:
            pcol = 1 if len(hdr) > 1 and hdr[0] in ("#", "NO", "NO.") else 0
        gcol = next((i for i, h in enumerate(hdr) if h in ("GS", "ST", "S")), None)
        ncol = next((i for i, h in enumerate(hdr) if h in ("#", "NO", "NO.")), None)
        mcol = hdr.index("MIN")
        ptcol = hdr.index("PTS")
        team = _team_name_for_table(table)
        rows = []
        total_pts = None
        for tr in table.find_all("tr"):  # totals row is often in <tfoot>
            cells = tr.find_all(["th", "td"])
            if len(cells) <= max(pcol, mcol):
                continue
            row_low = norm(" ".join(_txt(c) for c in cells[:pcol + 2]))
            if re.search(r"\btotals?\b", row_low):
                if ptcol < len(cells) and _txt(cells[ptcol]).isdigit():
                    total_pts = int(_txt(cells[ptcol]))
                continue
            if tr.find_parent("thead"):
                continue
            name = _player_name(cells[pcol])
            low = norm(name)
            if (not name or low in ("team", "totals", "total", "tm")
                    or ("," not in name and re.search(r"\b(team|tm)\b", low))):
                continue
            mins = _txt(cells[mcol])
            starter = False
            if gcol is not None and gcol < len(cells):
                starter = "*" in _txt(cells[gcol]) or _txt(cells[gcol]) in ("1", "Y", "X")
            if "*" in _txt(cells[pcol]) or "starter" in " ".join(tr.get("class", [])).lower():
                starter = True
            num = _txt(cells[ncol]) if ncol is not None and ncol < len(cells) else ""
            if not num:
                m_ = re.search(r"(?<![\w])#?(\d{1,2})(?![\w])", _txt(cells[pcol]))
                num = m_.group(1) if m_ else ""
            rows.append(dict(name=name, number=num, starter=starter, mins=mins))
        if not rows:
            continue
        sig = (team, tuple(r["name"] for r in rows))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((team, rows, total_pts))
    return out


def _team_totals(soup):
    """Final scores from the period scoring table (first row away, second home)."""
    for table in soup.find_all("table"):
        hdr = _header_cells(table)
        if not hdr or "MIN" in hdr:
            continue
        if any(h in ("T", "TOT", "TOTAL", "F", "FINAL") for h in hdr) and any(h in ("1", "1ST", "Q1") for h in hdr):
            rows = []
            for tr in (table.find("tbody") or table).find_all("tr"):
                cells = [_txt(c) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 3 and re.match(r"^\d+$", cells[-1]):
                    rows.append((cells[0], int(cells[-1])))
            if len(rows) >= 2:
                return rows[:2]
    return None


def _find_pbp_tables(soup):
    sect = None
    for sel in ["#play-by-play", "[id*=play-by-play]", "[id*=playbyplay]", "[id*=pbp]", "[class*=play-by-play]"]:
        sect = soup.select_one(sel)
        if sect:
            break
    tables = sect.find_all("table") if sect else []
    if not tables:
        for t in soup.find_all("table"):
            cap = norm(_txt(t.find("caption")))
            if "play" in cap or PERIOD_RX.search(cap or ""):
                tables.append(t)
    # keep tables that actually have clock rows
    good, seen = [], set()
    for t in tables:
        cap = norm(_txt(t.find("caption")))
        if "scoring" in cap or "summary" in cap:
            continue  # scoring-only views would break lineup tracking
        n = sum(1 for tr in t.find_all("tr") for c in tr.find_all(["th", "td"])[:3] if TIME_RX.match(_txt(c)))
        sig = norm(_txt(t))[:2000]
        if n >= 3 and sig not in seen:  # skip duplicate (e.g. mobile) copies
            seen.add(sig)
            good.append(t)
    return good


def _period_from_label(label, default):
    m = PERIOD_RX.search(label or "")
    if not m:
        return default, None
    if m.group(1):
        return int(m.group(1)), m.group(2).lower()
    if m.group(3):
        return 4 + int(m.group(4) or 1), "ot"
    return 4 + int(m.group(5)), "ot"


def _side_for(name, game_names):
    n = norm(name)
    if not n:
        return None
    for side, cand in game_names:
        if cand and (cand in n or n in cand):
            return side
    c = canonical_team(name)
    for side, cand in game_names:
        if c and canonical_team(cand) == c:
            return side
    return None


def _score_columns(raw, away_pts, home_pts):
    """Find running-score cells: a single 'A-H' column, or two columns of integers
    that never decrease through the game (jersey-number columns fail this)."""
    dash = {}
    seqs = {}
    for _, _, _, txts, t_i, *_ in raw:
        for i, x in enumerate(txts):
            if i == t_i:
                continue
            if SCORE_CELL_RX.match(x):
                dash[i] = dash.get(i, 0) + 1
            elif re.match(r"^\d{1,3}$", x):
                seqs.setdefault(i, []).append(int(x))
    if dash:
        return None, max(dash, key=dash.get)

    def monotone(v):
        if len(v) < 3:
            return False
        ok = sum(1 for a, b in zip(v, v[1:]) if b >= a)
        return ok / (len(v) - 1) >= 0.97

    cands = sorted(i for i, v in seqs.items() if monotone(v))
    if away_pts is not None and home_pts is not None:
        a = [i for i in cands if max(seqs[i]) == away_pts]
        h = [i for i in cands if max(seqs[i]) == home_pts and i not in a[:1]]
        if a and h:
            return (a[0], h[0]) if away_pts != home_pts else tuple(cands[:2]), None
    if len(cands) >= 2:
        return (cands[0], cands[1]), None
    return None, None


def _minutes(s):
    m = re.match(r"^(\d{1,3})(?::(\d{2}))?$", (s or "").strip())
    return int(m.group(1)) + (int(m.group(2)) / 60 if m.group(2) else 0) if m else None


def player_minutes(segments):
    """Reconstructed minutes per (side, player name)."""
    out = {}
    for sg in segments:
        for side in ("away", "home"):
            for n in sg.lineup[side]:
                out[(side, n)] = out.get((side, n), 0) + sg.seconds / 60
    return out


def minutes_check(game, segments, tol=1.5):
    """Players whose rebuilt minutes differ from the box score MIN by more than tol."""
    got = player_minutes(segments)
    bad = []
    for p in game.players:
        if p.minutes is None:
            continue
        mine = got.get((p.team, p.name), 0)
        if abs(mine - p.minutes) > tol:
            bad.append((p.team, p.name, p.minutes, round(mine, 1)))
    return bad


def _team_play_columns(table, raw, names):
    """Columns holding one team's plays, e.g. headers 'WWU' and 'SM' -> {1: 'away', 5: 'home'}.
    Columns headed 'Play'/'Description' (a combined copy) are ignored."""
    hdr = _header_cells(table)
    rows = [txts for *_, txts, t_i, t in raw if t is table]
    texty = {}
    for txts in rows:
        for i, x in enumerate(txts):
            if re.search(r"[A-Za-z]", x) and not SCORE_CELL_RX.match(x):
                texty[i] = texty.get(i, 0) + 1
    skip = {i for i, h in enumerate(hdr) if re.search(r"PLAY$|^PLAY|DESCRIPTION|TIME|SCORE|INDICATOR", h)}
    cols = sorted(i for i, n in texty.items() if i not in skip and n >= 3)
    if len(cols) == 2:
        return {cols[0]: "away", cols[1]: "home"}
    return {}


_LEGACY_NAME = re.compile(r"\bby\s+([A-Za-z][A-Za-z'\u2019`\-\. ]*,\s*[A-Za-z][A-Za-z'\u2019`\-\. ]*?)\s*(?:\(|$)", re.I)
_MODERN_NAME = re.compile(r"^([A-Z][A-Za-z'\u2019\-]+(?: [A-Z][A-Za-z'\u2019\-]+)+?)\s+(?:enters|substitution|subbed|"
                          r"goes to|checks|made|missed|offensive|defensive|turnover|steal|block|assist|foul)\b")


def _pbp_name(text):
    """Player name written in a play line, if any ("SUB IN by EDLEFSEN,RYLIE" -> "EDLEFSEN,RYLIE")."""
    m = _LEGACY_NAME.search(text or "") or _MODERN_NAME.search(text or "")
    if not m:
        return None
    name = m.group(1).strip(" .")
    return None if norm(name) in ("team", "tm") or norm(name).startswith("team ") else name


def _resolve_unknown_names(game, matcher, min_count=2):
    """Names that keep appearing in the play-by-play but match nobody in the box score are either
    (a) a box score player listed under another name - linked when exactly one box player on that
    team never appears in the play-by-play, or (b) missing from the box score - added to the roster.
    Returns True if anything changed."""
    import difflib
    from collections import Counter
    unknown = {"away": Counter(), "home": Counter()}
    for e in game.events:
        pl = e.play
        if pl.kind == "timeout" or pl.players or pl.sub_in or pl.sub_out or e.team not in unknown:
            continue
        name = _pbp_name(e.text)
        if name:
            unknown[e.team][norm(name)] += 1
            unknown[e.team].setdefault("__raw__" + norm(name), name)  # keep one spelling
    seen = {id(p) for e in game.events for p in e.play.players + e.play.sub_in + e.play.sub_out}
    changed = False
    for side in ("away", "home"):
        names = [(n, c) for n, c in unknown[side].items() if not n.startswith("__raw__") and c >= min_count]
        names.sort(key=lambda t: -t[1])
        unseen = [p for p in game.roster(side) if id(p) not in seen and (p.minutes is None or p.minutes > 0)]
        for n, c in names:
            raw = unknown[side]["__raw__" + n]
            pretty = ", ".join(x.strip().title() for x in raw.split(",")) if "," in raw else raw
            best = None
            if len(unseen) == 1 and len(names) == 1:
                best = unseen[0]
            elif unseen:
                score = lambda p: difflib.SequenceMatcher(None, n, " ".join(sorted(p.variants[:1]))).ratio()  # noqa: E731
                cand = max(unseen, key=score)
                if score(cand) >= 0.6:
                    best = cand
            if best is not None:
                best.add_alias(pretty)
                unseen.remove(best)
                game.warnings.append(f"{side}: play-by-play name '{pretty}' ({c} plays) linked to box score player "
                                     f"'{best.name}', who otherwise never appears in the play-by-play")
            else:
                game.players.append(Player(side, pretty))
                game.warnings.append(f"{side}: '{pretty}' appears in {c} plays but not in the box score; added to the roster")
            changed = True
    return changed


def parse_game(html: str, source: str = "") -> Game:
    soup = BeautifulSoup(html, "lxml")
    warnings = []
    boxes = _parse_box_tables(soup)
    if len(boxes) < 2:
        raise ValueError(f"found {len(boxes)} box score tables, need 2")
    (away, arows, away_tot), (home, hrows, home_tot) = boxes[0], boxes[1]
    totals = _team_totals(soup)
    if away_tot is not None and home_tot is not None:
        # the box score Totals rows are the most reliable final score
        totals = [(totals[0][0] if totals else away, away_tot), (totals[1][0] if totals else home, home_tot)]
    if totals:
        # use scoring-table names if the box tables had no usable caption
        if not away or len(away) > 60:
            away = totals[0][0]
        if not home or len(home) > 60:
            home = totals[1][0]
    players = []
    for side, rows in (("away", arows), ("home", hrows)):
        ps = [Player(side, r["name"], r["number"], r["starter"], _minutes(r["mins"])) for r in rows]
        if sum(p.starter for p in ps) != 5:
            warnings.append(f"{side}: {sum(p.starter for p in ps)} starters flagged; using first 5 listed")
            for i, p in enumerate(ps):
                p.starter = i < 5
        players += ps

    text = _txt(soup.body or soup)
    dm = (re.search(r"(?i)\bdate\b\W{0,3}(\d{1,2}/\d{1,2}/\d{2,4})", text)
          or re.search(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b", text))
    date = dm.group(1) if dm else ""

    game = Game(source, away, home, canonical_team(away) or away, canonical_team(home) or home,
                totals[0][1] if totals else None, totals[1][1] if totals else None, date, players,
                warnings=warnings)

    matcher = NameMatcher(players)
    team_names = [("away", norm(away)), ("home", norm(home))]
    period_tables = _find_pbp_tables(soup)
    if not period_tables:
        warnings.append("no play-by-play tables found")
    # pass 1: collect clock rows from every period table
    period = 0
    raw = []
    for table in period_tables:
        label = _txt(table.find("caption"))
        if not label:
            par = table.find_parent(attrs={"id": True})
            label = (par.get("id", "") + " " + (par.get("aria-label") or "")) if par else ""
            if not PERIOD_RX.search(label):
                head = table.find_previous(["h2", "h3", "h4", "button", "a", "span"])
                label = _txt(head)
        period, unit = _period_from_label(label, period + 1)
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"])
            txts = [_txt(c) for c in cells]
            if len(txts) == 1 or (txts and all(not x for x in txts[1:])):
                p2, u2 = _period_from_label(txts[0] if txts else "", None)
                if p2:
                    period, unit = p2, u2
                continue
            t_i = next((i for i, x in enumerate(txts) if TIME_RX.match(x)), None)
            if t_i is None:
                t_i = next((i for i, x in enumerate(txts[:2]) if SAME_TIME_RX.match(x)), None)
                if t_i is None or not any(re.search(r"[A-Za-z]", x) for x in txts):
                    continue
            raw.append((period, unit, cells, txts, t_i, table))

    # pass 2: work out which cells hold the running score
    score_cols, dash_col = _score_columns(raw, game.away_pts, game.home_pts)
    if score_cols is None and dash_col is None and raw:
        warnings.append("could not identify running-score columns; points computed from made shots")
    # a team-labelled score cell ("WWU 2-0 (-2)") is found row by row, since its column
    # can shift when non-scoring rows omit it; plain numeric score columns are fixed
    num_cols = set(score_cols or ())
    two_col = False
    if score_cols or dash_col is not None:
        first_score = min(num_cols) if num_cols else dash_col
        for _, _, cells, txts, t_i, _t in raw:
            if any(i > first_score and re.search(r"[A-Za-z]", x) for i, x in enumerate(txts)):
                two_col = True
                break

    team_cols = {}
    for table in period_tables:
        team_cols[id(table)] = _team_play_columns(table, raw, (away, home))
    clock_now, last_per = None, None
    for per, unit, cells, txts, t_i, table in raw:
        if per != last_per:
            clock_now, last_per = game.period_len.get(per, 600 if per <= 4 else 300), per
        if TIME_RX.match(txts[t_i]):
            clock_now = _clock(txts[t_i])
        clock = clock_now
        aw = hm = None
        row_score = [i for i, x in enumerate(txts) if i != t_i and SCORE_CELL_RX.match(x)] if dash_col is not None else []
        if row_score:
            m_ = SCORE_CELL_RX.match(txts[row_score[0]])
            aw, hm = int(m_.group(1)), int(m_.group(2))
        elif score_cols and max(score_cols) < len(txts):
            va, vh = txts[score_cols[0]], txts[score_cols[1]]
            if va.isdigit() and vh.isdigit():
                aw, hm = int(va), int(vh)
        text_idx, seen_txt = [], set()
        for i, x in enumerate(txts):
            if i == t_i or i in num_cols or i in row_score or not re.search(r"[A-Za-z]", x):
                continue
            if SCORE_CELL_RX.match(x) or norm(x) in seen_txt:
                continue  # score cell, or the same play repeated in another cell of this row
            seen_txt.add(norm(x))
            text_idx.append(i)
        side_hint = None
        for c in cells:
            img = c.find("img")
            if img and img.get("alt"):
                side_hint = _side_for(img.get("alt"), team_names) or side_hint
        for c in cells:  # row / cell classes like "home" / "visitor"
            cls = " ".join(c.get("class", []) + c.parent.get("class", [])).lower()
            if not side_hint and re.search(r"\b(home)\b", cls):
                side_hint = "home"
            elif not side_hint and re.search(r"\b(visitor|away|vis)\b", cls):
                side_hint = "away"
        tcols = team_cols.get(id(table)) or {}
        col_side = next((tcols[i] for i, x in enumerate(txts) if i in tcols and re.search(r"[A-Za-z]", x)), None)
        for k in text_idx:
            play_text = txts[k]
            hint = col_side or side_hint
            if not col_side and two_col and len(text_idx) == 1:
                ref = row_score[0] if row_score else (min(num_cols) if num_cols else dash_col)
                hint = "away" if k < ref else "home"
            pl = classify(play_text, matcher)
            if pl.players or pl.sub_in or pl.sub_out:
                team = (pl.players or pl.sub_in or pl.sub_out)[0].team
            else:
                team = hint or _side_for(play_text.split(" by ")[-1] if " by " in play_text else play_text, team_names)
            game.events.append(Event(per, clock, play_text, team, aw, hm, pl))
        if unit:
            game.period_len[per] = 1200 if unit == "half" else (300 if unit == "ot" else 600)
        else:
            game.period_len.setdefault(per, 600 if per <= 4 else 300)

    # names the play-by-play uses that aren't in the box score (e.g. a player missing from one
    # site's box score table, or listed under another name): link or add them, then re-read the plays
    if _resolve_unknown_names(game, matcher):
        matcher = NameMatcher(game.players)
        for e in game.events:
            pl = classify(e.text, matcher)
            if pl.players or pl.sub_in or pl.sub_out:
                e.team = (pl.players or pl.sub_in or pl.sub_out)[0].team
            e.play = pl

    # orient score columns: last scores must match away/home totals
    last = next((e for e in reversed(game.events) if e.away_score is not None), None)
    if last and game.away_pts is not None:
        if (last.away_score, last.home_score) == (game.home_pts, game.away_pts) and game.away_pts != game.home_pts:
            for e in game.events:
                if e.away_score is not None:
                    e.away_score, e.home_score = e.home_score, e.away_score
        elif (last.away_score, last.home_score) != (game.away_pts, game.home_pts):
            warnings.append(f"final PBP score {last.away_score}-{last.home_score} != box {game.away_pts}-{game.home_pts}")
    if not last:
        warnings.append("no running score in PBP; points computed from made shots")
    return game