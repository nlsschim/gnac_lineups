"""Generate synthetic Sidearm-style box score pages with known lineup truth."""

import random
from collections import defaultdict
from html import escape

FIRST = ["Avery", "Riley", "Jordan", "Kaitlyn", "Sienna", "Harper", "Laiken", "Jada", "Mia", "Kaylee",
         "Shade", "Daeja", "Libby", "Gabrielle", "Hailey", "Micah", "Alyssa", "Karyss", "Jaylah", "Tess"]
LAST = ["Oaster", "Sanz", "Moss", "Beall", "Cherwinski", "Wagner", "Hill", "Travis", "DiPuccio", "Lawson",
        "Satica", "Hollands", "Nelson", "Brooks", "Lakey", "Wicks", "Kem", "Lacanlale", "Brown", "Ortiz"]


def roster(rng, used):
    out = []
    while len(out) < 10:
        n = (rng.choice(FIRST), rng.choice(LAST))
        if n[1] not in used:
            used.add(n[1])
            out.append(n)
    return out


def fmt_modern(first, last):
    return f"{first} {last}"


def fmt_legacy(first, last):
    return f"{last.upper()},{first.upper()}"


def simulate(seed=0, omit_break_subs=False):
    rng = random.Random(seed)
    used = set()
    teams = {"away": "Western Oregon", "home": "Saint Martin's"}
    rost = {s: roster(rng, used) for s in teams}
    on = {s: list(rost[s][:5]) for s in teams}
    starters = {s: list(on[s]) for s in teams}
    truth_secs = defaultdict(float)
    truth_pm = defaultdict(int)
    score = {"away": 0, "home": 0}
    events = []  # (period, clock, side, kind, data)
    for per in range(1, 5):
        if per > 1:
            for s in teams:
                bench = [p for p in rost[s] if p not in on[s]]
                for _ in range(rng.randint(0, 2)):
                    out_p = rng.choice(on[s]); in_p = rng.choice(bench)
                    bench.remove(in_p); on[s].remove(out_p); on[s].append(in_p)
                    if not omit_break_subs:
                        events.append((per, 600, s, "sub_out", out_p))
                        events.append((per, 600, s, "sub_in", in_p))
        clock = 600
        side = "away" if per % 2 else "home"
        while True:
            dt = rng.randint(6, 28)
            if clock - dt <= 0:
                for s in teams:
                    truth_secs[(s, tuple(sorted(on[s])))] += clock
                break
            for s in teams:
                truth_secs[(s, tuple(sorted(on[s])))] += dt
            clock -= dt
            opp = "home" if side == "away" else "away"
            shooter = rng.choice(on[side])
            r = rng.random()
            pts = 0
            if r < 0.15:
                events.append((per, clock, side, "to", shooter))
                events.append((per, clock, opp, "stl", rng.choice(on[opp])))
            elif r < 0.25:
                events.append((per, clock, opp, "foul", rng.choice(on[opp])))
                for _ in range(2):
                    made = rng.random() < 0.7
                    events.append((per, clock, side, "ft_made" if made else "ft_miss", shooter))
                    if made:
                        score[side] += 1; pts += 1
                        events[-1] = events[-1] + (dict(score),)
            else:
                three = rng.random() < 0.3
                made = rng.random() < (0.32 if three else 0.45)
                kind = ("3" if three else "2") + ("_made" if made else "_miss")
                if made:
                    score[side] += 3 if three else 2; pts += 3 if three else 2
                    events.append((per, clock, side, kind, shooter, dict(score)))
                else:
                    events.append((per, clock, side, kind, shooter))
                    if rng.random() < 0.3:
                        events.append((per, clock, side, "oreb", rng.choice(on[side])))
                        continue  # same team keeps ball
                    events.append((per, clock, opp, "dreb", rng.choice(on[opp])))
            if pts:
                for s in teams:
                    truth_pm[(s, tuple(sorted(on[s])))] += pts if s == side else -pts
            # substitutions
            if rng.random() < 0.18:
                for s in teams:
                    if rng.random() < 0.6:
                        bench = [p for p in rost[s] if p not in on[s]]
                        for _ in range(rng.randint(1, 2)):
                            out_p = rng.choice(on[s]); in_p = rng.choice(bench); bench.remove(in_p)
                            on[s].remove(out_p); on[s].append(in_p)
                            events.append((per, clock, s, "sub_out", out_p))
                            events.append((per, clock, s, "sub_in", in_p))
            side = opp
    return dict(teams=teams, rost=rost, starters=starters, events=events, score=score,
                truth_secs=truth_secs, truth_pm=truth_pm)


MODERN = {"2_made": "{p} made layup.", "2_miss": "{p} missed jump shot.", "3_made": "{p} made 3-pt. jump shot.",
          "3_miss": "{p} missed 3-pt. jump shot.", "ft_made": "{p} made free throw.", "ft_miss": "{p} missed free throw.",
          "oreb": "{p} offensive rebound.", "dreb": "{p} defensive rebound.", "to": "{p} turnover (bad pass).",
          "stl": "{p} steal.", "foul": "Foul on {p}.", "sub_in": "{p} substitution in.", "sub_out": "{p} substitution out."}
LEGACY = {"2_made": "GOOD! LAYUP by {p}(in the paint)", "2_miss": "MISSED JUMPER by {p}", "3_made": "GOOD! 3PTR by {p}",
          "3_miss": "MISSED 3 PTR by {p}", "ft_made": "GOOD! FT SHOT by {p}", "ft_miss": "MISSED FT SHOT by {p}",
          "oreb": "REBOUND OFF by {p}", "dreb": "REBOUND DEF by {p}", "to": "TURNOVR by {p}",
          "stl": "STEAL by {p}", "foul": "FOUL by {p}(P1T1)", "sub_in": "SUB IN by {p}", "sub_out": "SUB OUT by {p}"}


def true_minutes(sim):
    m = defaultdict(float)
    for (s, lu), secs in sim["truth_secs"].items():
        for p in lu:
            m[p] += secs / 60
    return {p: round(v) for p, v in m.items()}


def render(sim, style="modern", numbers=False, dup=False):
    teams, rost = sim["teams"], sim["rost"]
    mins = true_minutes(sim)
    nm = fmt_modern if style == "modern" else fmt_legacy
    box_name = lambda f, l: f"{l}, {f}"  # noqa: E731
    jersey = {p: f"{(i * 7 + 3) % 45:02d}" for s in ("away", "home") for i, p in enumerate(rost[s])}
    h = ["<html><body><h1>Box Score</h1><dl><dt>Date</dt><dd>2/14/26</dd></dl>"]
    h.append("<table><thead><tr><th>Team</th><th>1</th><th>2</th><th>3</th><th>4</th><th>T</th></tr></thead><tbody>")
    for s in ("away", "home"):
        h.append(f"<tr><th>{escape(teams[s])}</th><td>0</td><td>0</td><td>0</td><td>0</td><td>{sim['score'][s]}</td></tr>")
    h.append("</tbody></table><section id='box-score'>")
    for s in ("away", "home"):
        h.append(f"<table class='sidearm-table'><caption>{escape(teams[s])}</caption><thead><tr><th>#</th><th>Player</th><th>GS</th><th>MIN</th><th>FG</th><th>PTS</th></tr></thead><tbody>")
        for i, (f, l) in enumerate(rost[s]):
            gs = "*" if (f, l) in sim["starters"][s] else ""
            shown = f"{jersey[(f, l)]} {box_name(f, l)}" if numbers else box_name(f, l)
            h.append(f"<tr><td>{i:02d}</td><th scope='row'><a href='/roster/x'>{escape(shown)}</a></th><td>{gs}</td><td>{mins.get((f, l), 0)}</td><td>1-2</td><td>2</td></tr>")
        h.append("<tr><td>TM</td><td>Team</td><td></td><td>0</td><td>0-0</td><td>0</td></tr><tr><td></td><td>Totals</td><td></td><td>200</td><td></td><td></td></tr></tbody></table>")
    h.append("</section><section id='play-by-play'>")
    tmpl = MODERN if style == "modern" else LEGACY
    ordinal = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    for per in range(1, 5):
        h.append(f"<table class='sidearm-table play-by-play'><caption>{ordinal[per]} Quarter Play By Play</caption><tbody>")
        for ev in [e for e in sim["events"] if e[0] == per]:
            _, clock, side, kind, player = ev[:5]
            sc = ev[5] if len(ev) > 5 else None
            text = escape(tmpl[kind].format(p=nm(*player)))
            t = f"{clock//60:02d}:{clock%60:02d}"
            if style == "modern":
                logo = f"<img alt='{escape(teams[side])} logo'>"
                a = sc["away"] if sc else ""; b = sc["home"] if sc else ""
                num = f"<td>{jersey[player]}</td>" if numbers else ""
                h.append(f"<tr><th scope='row'>{t}</th>{num}<td>{logo}</td><td>{text}</td><td>{a}</td><td>{b}</td></tr>")
            elif dup:
                # WWU-style: team column + a full-width copy, score as "ABR a-h (margin)"
                abbr = "WWU" if side == "away" else "SM"
                if sc:
                    lead = sc[side] - sc["home" if side == "away" else "away"]
                    score = f"<td>{abbr} {sc['away']}-{sc['home']} ({'+' if lead > 0 else ''}{lead})</td>"
                else:
                    score = ""
                left = text if side == "away" else ""; right = text if side == "home" else ""
                h.append(f"<tr><td>{t}</td><td>{left}</td>{score}<td>{right}</td><td class='mobile'>{text}</td></tr>")
            else:
                score = f"{sc['away']}-{sc['home']}" if sc else ""
                left = text if side == "away" else ""; right = text if side == "home" else ""
                h.append(f"<tr><td>{left}</td><td>{t}</td><td>{score}</td><td>{right}</td></tr>")
        h.append("</tbody></table>")
    h.append("</section></body></html>")
    return "".join(h)


def render_wwu(sim):
    """Layout seen on smusaints.com 2025-26 (9 columns, '--' for repeated clock, duplicated play cell,
    TM TEAM row, Totals row, and a quarter-scoring table whose last column is NOT the final)."""
    teams, rost = sim["teams"], sim["rost"]
    mins = true_minutes(sim)
    ab = {"away": "WWU", "home": "SM"}
    h = ["<html><body><dl><dt>Date</dt><dd>01/29/26</dd></dl>"]
    # misleading scoring table: shows only 1st-quarter points under a 'T' column
    h.append("<table><thead><tr><th>Team</th><th>1</th><th>T</th></tr></thead><tbody>"
             f"<tr><th>{escape(teams['away'])}</th><td>9</td><td>9</td></tr>"
             f"<tr><th>{escape(teams['home'])}</th><td>12</td><td>12</td></tr></tbody></table>")
    for s in ("away", "home"):
        h.append(f"<table><caption>{escape(teams[s])}</caption><thead><tr><th>##</th><th>Player</th><th>GS</th>"
                 "<th>MIN</th><th>FG</th><th>PTS</th></tr></thead><tbody>")
        for i, (fn, ln) in enumerate(rost[s]):
            gs = "*" if (fn, ln) in sim["starters"][s] else ""
            nm = f"{ln},{fn}" if s == "away" else f"{ln}, {fn}"
            h.append(f"<tr><td>{i:02d}</td><td><a href='#'>{escape(nm)}</a></td><td>{gs}</td><td>{mins.get((fn, ln), 0)}</td><td>1-2</td><td>3</td></tr>")
        h.append("<tr><td>TM</td><td>TM TEAM</td><td></td><td></td><td></td><td>0</td></tr></tbody>"
                 f"<tfoot><tr><td></td><td>Totals</td><td></td><td>200</td><td></td><td>{sim['score'][s]}</td></tr></tfoot></table>")
    h.append("<div id='play-by-play'>")
    ordinal = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    for per in range(1, 5):
        h.append(f"<table><caption>{ordinal[per]} Quarter</caption><thead><tr><th>Time Remaining</th><th>WWU</th>"
                 "<th>Away Team Score</th><th>Play Team Indicator</th><th>Home Team Score</th><th>SM</th>"
                 "<th>Game Score</th><th>Team Indicator</th><th>Play</th></tr></thead><tbody>")
        last_clock = None
        for ev in [e for e in sim["events"] if e[0] == per]:
            _, clock, side, kind, player = ev[:5]
            sc = ev[5] if len(ev) > 5 else None
            text = escape(LEGACY[kind].format(p=fmt_legacy(*player)).replace("GOOD! ", "GOOD ").replace("MISSED", "MISS"))
            t = "--" if clock == last_clock else f"{clock//60:02d}:{clock%60:02d}"
            last_clock = clock
            if sc:
                lead = sc[side] - sc["home" if side == "away" else "away"]
                game = f"{ab[side]} {sc['away']}-{sc['home']} ({'+' if lead > 0 else ''}{lead})"
                a_sc, h_sc = f"{sc['away']} ({sc['away']-sc['home']:+d})", str(sc["home"])
            else:
                game = a_sc = h_sc = ""
            left = text if side == "away" else ""; right = text if side == "home" else ""
            h.append(f"<tr><td>{t}</td><td>{left}</td><td>{a_sc}</td><td></td><td>{h_sc}</td><td>{right}</td>"
                     f"<td>{game}</td><td></td><td>{text}</td></tr>")
        h.append("</tbody></table>")
    h.append("</div></body></html>")
    return "".join(h)
