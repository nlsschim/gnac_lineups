"""Read a Sidearm box score PDF (the "PDF version" link on box score pages).

The PDF is converted into the simple HTML layout the main parser already handles
(box score tables + one play-by-play table per period with columns
away play | time | score | home play), so every check works the same way.

Layout used: page 1 has "Score By Period" and one box score per team
("#  Player  GS  MIN ... PTS", a "TM TEAM" row and a "Totals" row). Play-by-play
pages are titled "1st Play By Play", "2nd ...", "1st OT Play By Play"; under the
header "VISITORS: <team>  Time  Score Margin  HOME TEAM: <team>" each play sits
left (visitor) or right (home) of the Time column. "--" repeats the previous clock
and long plays wrap onto a line just above or below.
"""

import re
from html import escape

import pdfplumber

TIME_RX = re.compile(r"^(\d{1,2}:\d{2}|--)$")
SCORE_RX = re.compile(r"^\d{1,3}-\d{1,3}$")
BOX_ROW = re.compile(r"^(?P<num>\d{1,2}|TM)\s+(?P<name>\S.*?)\s{2,}(?P<gs>\*\s+)?(?P<min>\d{1,3})\s+\d+-\d+\s")
PERIOD_TITLE = re.compile(r"^(?:(\d)(?:st|nd|rd|th)\s+(OT\s+)?|(OT\d?)\s+)Play By Play$", re.I)


def _lines(page, tol=3):
    rows = {}
    for w in page.extract_words(keep_blank_chars=False, use_text_flow=False):
        key = next((k for k in rows if abs(k - w["top"]) <= tol), w["top"])
        rows.setdefault(key, []).append(w)
    return [(top, sorted(ws, key=lambda w: w["x0"])) for top, ws in sorted(rows.items())]


def _box_scores(text):
    """Parse the two box score blocks from page-1 text (pdftotext-style layout)."""
    teams, cur = [], None
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if re.match(r"^#\s+Player\b", s):
            # team header is the closest non-empty line above: "<Team> <pts>"
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            m = re.match(r"^(.*?)\s+(\d{1,3})$", lines[j].strip()) if j >= 0 else None
            cur = dict(team=m.group(1) if m else f"Team {len(teams)+1}", rows=[], total=None)
            teams.append(cur)
            continue
        if cur is None:
            continue
        if s.startswith("Totals"):
            nums = re.findall(r"\b\d+\b", s)
            cur["total"] = int(nums[-1]) if nums else None
            cur = None
            continue
        m = BOX_ROW.match(s)
        if m and m.group("num") != "TM":
            cur["rows"].append(dict(num=m.group("num"), name=m.group("name").strip(),
                                    gs=bool(m.group("gs")), min=m.group("min")))
    return teams


def _period_scores(text):
    m = re.search(r"Score By Period", text)
    return bool(m)


def pdf_to_html(path):
    with pdfplumber.open(path) as pdf:
        pages = list(pdf.pages)
        first_text = pages[0].extract_text(layout=True) or ""
        teams = _box_scores(first_text)
        if len(teams) < 2:  # box scores can run onto page 2
            first_text += "\n" + (pages[1].extract_text(layout=True) or "")
            teams = _box_scores(first_text)
        periods = []          # list of (label, rows)
        cur = None
        time_x = home_x = None   # continuation pages don't repeat the header: keep last positions
        for page in pages:
            lines = _lines(page)
            events = []       # [top, side, [words], time, score]
            loose = []        # wrapped text lines without a clock
            for top, ws in lines:
                txt = " ".join(w["text"] for w in ws)
                mt = PERIOD_TITLE.match(txt.strip())
                if mt:
                    if mt.group(1) and mt.group(2):
                        label = f"{int(mt.group(1))} OT"
                    elif mt.group(1):
                        label = f"{mt.group(1)} quarter"
                    else:
                        label = "1 OT"
                    cur = (label, [])
                    periods.append(cur)
                    continue
                if txt.startswith("VISITORS:"):
                    for w in ws:
                        if w["text"] == "Time":
                            time_x = w["x0"]
                        if w["text"] == "HOME":
                            home_x = w["x0"]
                    continue
                if cur is None or time_x is None:
                    continue
                # clock sits around the "Time" header (it can start a little left of it)
                hx = (home_x or 9e9) - 3
                mid = [w for w in ws if time_x - 15 <= w["x0"] < hx
                       and (TIME_RX.match(w["text"]) or SCORE_RX.match(w["text"]) or w["x0"] >= time_x + 20)]
                left = [w for w in ws if w["x0"] < time_x - 15 or (w["x0"] < time_x + 20 and w not in mid)]
                right = [w for w in ws if w["x0"] >= hx]
                clock = next((w["text"] for w in mid if TIME_RX.match(w["text"])), None)
                score = next((w["text"] for w in mid if SCORE_RX.match(w["text"])), "")
                if clock is None:
                    if left or right:
                        loose.append((top, left, right))
                    continue
                events.append([top, " ".join(w["text"] for w in left), clock, score,
                               " ".join(w["text"] for w in right), cur])
            # attach wrapped lines to the nearest clock line on the same side
            for top, left, right in loose:
                if not events:
                    break
                ev = min(events, key=lambda e: abs(e[0] - top))
                if abs(ev[0] - top) > 14:
                    continue
                for idx, part in ((1, left), (4, right)):
                    if part:
                        extra = " ".join(w["text"] for w in part)
                        ev[idx] = (extra + " " + ev[idx]).strip() if top < ev[0] else (ev[idx] + " " + extra).strip()
            for ev in events:          # file each play under the period it appeared in
                ev[5][1].append(ev[:5])

    h = ["<html><body>"]
    h.append("<dl><dt>Date</dt><dd>" + escape(re.search(r"Date:\s*(\S+)", first_text).group(1)
                                             if re.search(r"Date:\s*(\S+)", first_text) else "") + "</dd></dl>")
    for t in teams[:2]:
        h.append(f"<table><caption>{escape(t['team'])}</caption><thead><tr><th>#</th><th>Player</th>"
                 "<th>GS</th><th>MIN</th><th>PTS</th></tr></thead><tbody>")
        for r in t["rows"]:
            h.append(f"<tr><td>{r['num']}</td><td>{escape(r['name'])}</td><td>{'*' if r['gs'] else ''}</td>"
                     f"<td>{r['min']}</td><td>0</td></tr>")
        h.append(f"</tbody><tfoot><tr><td></td><td>Totals</td><td></td><td>200</td><td>{t['total'] or ''}</td></tr></tfoot></table>")
    h.append("<div id='play-by-play'>")
    ordn = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    for label, rows in periods:
        n, kind = label.split(" ", 1)
        cap = f"{ordn.get(int(n), n + 'th')} Quarter" if kind == "quarter" else f"OT{n}"
        h.append(f"<table><caption>{cap}</caption><tbody>")
        for _, left, clock, score, right in rows:
            h.append(f"<tr><td>{escape(left)}</td><td>{clock}</td><td>{score}</td><td>{escape(right)}</td></tr>")
        h.append("</tbody></table>")
    h.append("</div></body></html>")
    return "".join(h)
