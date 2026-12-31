"""Momentum report: one self-contained HTML page from momentum.momentum_analysis results.

Same conventions as the other reports. Every value is a "surprise" in points (actual margin minus expected,
from the team's side, after removing what the method produces by chance), drawn as a dot with its 90% range
around a zero line; one color throughout, since positive/negative here is a finding, not a team identity.
"""

from html import escape

import numpy as np

from .earlycharts import CSS, EXTRA_CSS, JS, _key, _tbl, _ticks

MORE = ".grp{font-size:12px;font-weight:600;fill:var(--ink-2);text-transform:uppercase;letter-spacing:.04em}"


def dot_rows(items, unit="points vs expected", aria="Effects with 90% ranges"):
    """items: list of ('group', title) or ('row', label, value, lo, hi, tip, team-or-None)."""
    vals = [x for it in items if it[0] == "row" for x in (it[3], it[4]) if x == x]
    m = max(2.0, max(abs(v) for v in vals) * 1.1) if vals else 2.0
    W, rowh, L, R, T = 860, 26, 290, 170, 6
    H = T + rowh * len(items) + 40
    sx = lambda v: L + (max(min(v, m), -m) + m) / (2 * m) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(aria)}">']
    for v in _ticks(-m, m, 6):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-34}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-20}" text-anchor="middle">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-34}"/>')
    for i, it in enumerate(items):
        y = T + i * rowh + rowh / 2
        if it[0] == "group":
            o.append(f'<text class="grp" x="8" y="{y+4:.1f}">{escape(it[1])}</text>')
            continue
        _, label, v, lo, hi, tip, team = it
        dt = f' data-team="{escape(team)}"' if team else ""
        o.append(f'<g{dt} data-tip="{escape(tip)}"><rect class="hit" x="0" y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+4:.1f}" text-anchor="end">{escape(label)}</text>'
                 f'<line class="rng" x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="dot" cx="{sx(v):.1f}" cy="{y:.1f}" r="5.5"/>'
                 f'<text x="{W-R+12}" y="{y+4:.1f}">{v:+.1f} ({lo:+.1f} to {hi:+.1f})</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">← worse than expected · {escape(unit)} · better →</text></svg>')
    return "".join(o)


def _verdict(p):
    if p != p:
        return "not enough data"
    if p < 0.05:
        return "clear"
    if p < 0.10:
        return "suggestive"
    return "no sign of an effect"


def build_momentum_report(res, out_html, seasons, title="Do GNAC teams respond to wins and losses?"):
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    rg = res["regression"].set_index("term")
    ll = rg.loc["lost last game"]
    lag, form = res["lag"], res.get("form")
    n_games = len(res["games"])
    scope = "conference games" if res.get("conference_only", True) else "all games"
    callout = (f'<div class="callout"><div class="stat"><b>{ll.effect:+.1f}</b><span>points vs expected in the game after '
               f'a loss (vs after a win): {_verdict(ll.p)}</span></div>'
               f'<div class="stat"><b>{lag["effect"]:+.3f}</b><span>correlation of one game\'s surprise with the next: '
               f'{_verdict(lag["p"])}</span></div>')
    if form:
        callout += (f'<div class="stat"><b>{"yes" if form["p"] < 0.05 else ("maybe" if form["p"] < 0.10 else "no")}</b>'
                    f'<span>evidence of hot/cold spells (hidden-state model vs none)</span></div>')
    callout += (f'<div class="stat"><b>{res["game_sd"]:.1f}</b><span>points: typical game-to-game swing around '
                f'expectation ({n_games} {scope})</span></div></div>')
    st = res["states"]
    items = []
    for grp in dict.fromkeys(st.group):
        items.append(("group", grp))
        for r in st[st.group == grp].itertuples():
            tip = (f"{r.state}\n{r.games} games · {r.adjusted:+.1f} points vs expected (90% range {r.lo90:+.1f} to "
                   f"{r.hi90:+.1f})\nWon {r.win_pct:.0f}% vs {r.expected_win_pct:.0f}% expected\n"
                   f"(raw {r.surprise:+.1f}; the method alone produces {r.chance:+.1f})")
            items.append(("row", r.state, r.adjusted, r.lo90, r.hi90, tip, None))
    card(f"How teams did after each kind of game ({escape(seasons[0])} to {escape(seasons[-1])})",
         "Each row: the average surprise (actual margin minus expected, in points) in games that followed that situation. "
         "Expected margins come from team ratings fitted on the rest of the season without the game itself, so with no "
         "response to results nothing about the previous game predicts the surprise. What the method produces on "
         "simulated seasons with no momentum at all is still subtracted (it should be close to zero). With no "
         "response to results, every row sits near zero.",
         _key([("dot", "average surprise"), ("range", "90% range")]) + dot_rows(items),
         _tbl(st, ["group", "state", "games", "adjusted", "lo90", "hi90", "win_pct", "expected_win_pct", "p"],
              ["Group", "Situation", "Games", "Surprise (pts)", "90% low", "90% high", "Won %", "Expected won %", "p"]))
    items = []
    for t, r in rg.iterrows():
        tip = f"{t}\n{r.effect:+.2f} points (90% range {r.lo90:+.2f} to {r.hi90:+.2f}), p = {r.p:.2f} → {_verdict(r.p)}"
        items.append(("row", t, r.effect, r.lo90, r.hi90, tip, None))
    card("All at once", "One regression of each game's surprise on the previous game's situation, so each effect is "
         "net of the others (e.g. losing vs how badly the last game went vs expectation). Standard errors account for "
         "games within the same team-season being related.", dot_rows(items, aria="Regression effects"),
         _tbl(rg.reset_index(), ["term", "effect", "lo90", "hi90", "p"], ["Effect", "Points", "90% low", "90% high", "p"], nd=2))
    tm = res["teams"]
    if len(tm):
        items = [("row", r.team, r.shrunk, r.lo90, r.hi90,
                  f"{r.team}\nAfter a loss {r.after_loss:+.1f}, after a win {r.after_win:+.1f} (raw difference {r.raw:+.1f})\n"
                  f"Estimate {r.shrunk:+.1f}, pulled toward the league average · {r.losses} games after losses",
                  r.team) for r in tm.itertuples()]
        tau = res["team_tau"]
        sub = ("Each team's surprise after a loss minus after a win, all seasons together, pulled toward the league "
               "average by how much teams genuinely differ. ")
        sub += ("The data show no differences between teams beyond chance, so every team is shown at the league average."
                if not tau or tau != tau or tau < 1e-6 else
                f"Teams' true differences are estimated at about ±{tau:.1f} points.")
        card("Which teams bounce back?", sub, dot_rows(items, unit="points: after a loss minus after a win", aria="Bounce-back by team"),
             _tbl(tm, ["team", "after_loss", "after_win", "raw", "shrunk", "lo90", "hi90", "losses", "wins"],
                  ["Team", "After loss", "After win", "Raw difference", "Estimate", "90% low", "90% high", "Games after L", "Games after W"]))
    if form:
        s = form["states"]
        card("Hot and cold spells",
             f"A hidden Markov model lets each team-season move between a 'cold' and a 'hot' state (mean surprises "
             f"{s['m'][0]:+.1f} and {s['m'][1]:+.1f} points, staying in a state from one game to the next "
             f"{100 * s['stay']:.0f}% of the time). It's compared with no states at all on team-seasons left out of the fit: "
             f"held-out fit improved by {form['effect']:+.4f} per game beyond what the method gets by chance "
             f"(p = {form['p']:.2f}: {_verdict(form['p'])}). The correlation of consecutive surprises is "
             f"{lag['effect']:+.3f} (90% range {lag['lo90']:+.3f} to {lag['hi90']:+.3f}). If neither shows anything, "
             "game-to-game swings around expectation look like noise.", "")
    sections.append('<section class="card"><h2>How much could this detect?</h2><p class="sub">'
                    "On simulated seasons the size of this data (8 seasons, 10 teams), a real bounce-back of 4 points after "
                    "losses was found every time and one of 2 points about two times in three; smaller effects can hide "
                    "in the noise. Hot/cold drifting strength of a few points was caught only some of the time. So "
                    "\"no sign of an effect\" rules out large effects, not small ones. On simulated seasons with no "
                    "momentum, about 1 measure in 10 looks suggestive by chance.</p></section>")
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(', '.join(seasons))}. {n_games} {scope} by GNAC teams. Every result is
compared with simulated seasons that have the same schedule and no momentum, run {res['n_sims']} times. Hover any
mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl"><option value="">None</option>{''.join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in sorted(res['teams'].team) if len(res['teams']))}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html


__all__ = ["build_momentum_report", "np"]