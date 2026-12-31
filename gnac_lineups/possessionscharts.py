"""Possession-chain report: one self-contained HTML page from possessions.possession_analysis results.

Same conventions as the momentum and runs reports: values are points per 100 possessions, drawn as a dot with
its 90% range, in one color.
"""

from html import escape

from .earlycharts import CSS, EXTRA_CSS, JS, _key, _tbl
from .momentumcharts import MORE, _verdict, dot_rows

BLURB = {
    "offense after a steal": "Transition after a live-ball turnover, against the league's usual edge there.",
    "offense after a defensive rebound": "Pushing (or not) after a stop and rebound.",
    "offense after an opponent score": "Half-court offense against a set defense, after inbounding.",
    "offense after its own timeout": "Plays drawn up in a timeout (after-timeout offense).",
    "defense right after scoring": "Points conceded on the possession right after the team scores, compared with its "
                                   "defense the rest of the time. Positive = a lapse after scoring.",
}


def build_possessions_report(res, out_html, seasons, title="Possession chains: how possessions start, and whether the last one matters"):
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    mem = res["memory"].set_index("term")
    m1 = mem.loc["scored on own previous possession"]
    lg = res["league"]
    scope = "conference games" if res.get("conference_only", True) else "all games"
    stl = lg.set_index("start").vs_all.get("after a steal", float("nan"))
    callout = (f'<div class="callout"><div class="stat"><b>{m1.effect:+.1f}</b><span>points per 100 when the team scored on its '
               f'own previous possession, beyond how this one started and the game\'s level: {_verdict(m1.p)}</span></div>'
               f'<div class="stat"><b>{stl:+.0f}</b><span>points per 100 after a steal, vs the average possession</span></div>'
               f'<div class="stat"><b>{len(res["possessions"]):,}</b><span>possessions in {res["n_games"]} {scope} '
               f'(league average {res["ppp"]:.1f} per 100)</span></div></div>')

    rows = lg[lg.start != "all possessions"]
    items = [("row", r.start, r.vs_all, r.vs_all - 1.645 * r.se, r.vs_all + 1.645 * r.se,
              f"{r.start}\n{r.possessions:,} possessions ({r.share:.1f}%) · {r.per100:.1f} points per 100\n"
              f"{r.vs_all:+.1f} vs the average possession", None) for r in rows.itertuples()]
    card("How the start of a possession matters (league)",
         "Points per 100 possessions by how the possession started, compared with the average possession. "
         "The last 2 minutes of regulation and overtime are left out (fouling changes the game). A possession can be "
         "both 'after an opponent score' and 'after own timeout'.",
         _key([("dot", "vs average"), ("range", "90% range")]) + dot_rows(items, unit="points per 100 vs the average possession", aria="Points per 100 by start"),
         _tbl(lg, ["start", "possessions", "share", "per100", "vs_all", "lo90", "hi90"],
              ["Start", "Possessions", "Share %", "Per 100", "Vs average", "90% low", "90% high"]))

    items = [("row", t, r.effect, r.lo90, r.hi90,
              f"{t}\nObserved {r.observed:+.2f} per 100; shuffled copies give {r.chance:+.2f}\n"
              f"Effect {r.effect:+.2f} (90% range {r.lo90:+.2f} to {r.hi90:+.2f}), p = {r.p:.2f} → {_verdict(r.p)}", None)
             for t, r in mem.iterrows()]
    card("Does the last possession matter? (the Markov question)",
         f"A regression of each possession's points on whether the team scored on its own previous possession (and on "
         f"both of the previous two), with how this possession started, timeouts and home court held fixed. Teams have "
         f"good and bad nights, which makes possessions in the same game alike without any real sequence effect, so the "
         f"result is compared with {res['n_shuffles']} shuffled copies of the data (outcomes swapped at random among the "
         f"same team's possessions in the same game that started the same way). Near zero = a possession's outcome "
         f"doesn't carry into the next: memoryless, as a Markov chain assumes.",
         dot_rows(items, unit="points per 100", aria="Memory effects"),
         _tbl(mem.reset_index(), ["term", "observed", "chance", "effect", "lo90", "hi90", "p"],
              ["Effect", "Observed", "Shuffled", "Effect", "90% low", "90% high", "p"], nd=2))

    teams_all = set()
    for name, t in res["teams"].items():
        teams_all |= set(t.team)
        tau = res["taus"][name]
        rep = res["repeat"].get(name, {})
        items = [("row", r.team, r.shrunk, r.lo90, r.hi90,
                  f"{r.team}\nRaw {r.raw:+.1f} per 100 vs the league's usual gap ({r.n} possessions)\n"
                  f"Estimate {r.shrunk:+.1f}, pulled toward the league average", r.team) for r in t.itertuples()]
        sub = (BLURB.get(name, "") + " Each team against its own average, compared with the league's same gap, "
               "pulled toward the league average by how much teams genuinely differ. ")
        sub += ("No differences between teams beyond chance, so every team is shown at the league average. "
                if not tau or tau != tau or tau < 1e-6 else f"Teams' true differences: about ±{tau:.1f} per 100. ")
        if rep and rep.get("r") == rep.get("r"):
            sub += (f"Odd vs even games of each season: r = {rep['r']:+.2f} ({rep['n']} team-seasons, p = {rep['p']:.2f}: "
                    f"{_verdict(rep['p'])}).")
        card(name[0].upper() + name[1:], sub, dot_rows(items, unit="points per 100 vs the league's usual gap", aria=name),
             _tbl(t, ["team", "n", "gap", "league_gap", "raw", "shrunk", "lo90", "hi90"],
                  ["Team", "Possessions", "Gap vs own average", "League gap", "Raw", "Estimate", "90% low", "90% high"]))

    sections.append('<section class="card"><h2>How much could this detect?</h2><p class="sub">'
                    "On simulated seasons (3 seasons, 10 teams, conference games): a memory effect of 5 points per 100 was "
                    "found every time, and none appeared when none was planted, even with big game-to-game swings. Team "
                    "differences of ±10-15 per 100 after steals or after timeouts were estimated well, and the odd-vs-even "
                    "check caught them about half the time; differences of ±5 per 100 in defense after scoring were too "
                    "small to see. More seasons help.</p></section>")
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(', '.join(seasons))}. Possessions rebuilt from the play-by-play; values are
points per 100 possessions. Hover any mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl"><option value="">None</option>{''.join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in sorted(teams_all))}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html