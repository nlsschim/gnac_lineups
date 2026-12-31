"""Coach report: one self-contained HTML page from coach.coach_analysis results.

Conventions as in the other reports. The focus team is the single colored series; the rest of the GNAC is
drawn in muted gray as context. In the fingerprint chart each row is put on a common scale (shift divided
by the spread of the placebo shifts) so measures in different units line up; the real units are in the text.
"""

from html import escape

import numpy as np
import pandas as pd

from .earlycharts import CSS, EXTRA_CSS, JS, _key, _tbl, _ticks, fmt

MORE = """
.ctx{fill:none;stroke:var(--muted);stroke-width:1.2;opacity:.55}.ctxd{fill:var(--muted);opacity:.6}
.focus{fill:none;stroke:var(--s1);stroke-width:3}.era{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:5 4}
.ptick{stroke:var(--muted);stroke-width:2;opacity:.8}.vclear{font-weight:600}
.grp{font-size:12px;font-weight:600;fill:var(--ink-2);text-transform:uppercase;letter-spacing:.04em}
"""
VERDICT_TEXT = {"clear": "clear", "suggestive": "suggestive", "can't tell": "can't tell"}


def strength_lines(strength, focus, start):
    e = strength
    seasons = sorted(e.season.unique())
    W, H, L, R, T, B = 820, 320, 50, 150, 14, 34
    y0, y1 = e.net.min() - 3, e.net.max() + 3
    n = len(seasons)
    sx = lambda i: L + (i / max(n - 1, 1)) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Net rating by season">']
    for v in _ticks(y0, y1, 5):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-6}" y="{sy(v)+4:.1f}" text-anchor="end">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
    for i, s in enumerate(seasons):
        o.append(f'<g class="tick"><text x="{sx(i):.1f}" y="{H-12}" text-anchor="middle">{escape(s)}</text></g>')
    if start in seasons:
        i0 = seasons.index(start) - 0.5
        o.append(f'<line class="era" x1="{sx(i0):.1f}" x2="{sx(i0):.1f}" y1="{T}" y2="{H-B}"/>'
                 f'<text x="{sx(i0)+6:.1f}" y="{T+10}" class="muted">new coach →</text>')
    for t, d in e.groupby("team"):
        d = d.set_index("season").reindex(seasons)
        pts = [(sx(i), sy(v)) for i, v in enumerate(d.net) if v == v]
        cls = "focus" if t == focus else "ctx"
        if len(pts) > 1:
            o.append(f'<polyline class="{cls}" data-team="{escape(t)}" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
        for i, (v, rk) in enumerate(zip(d.net, d["rank"])):
            if v == v:
                tip = f"{t} {seasons[i]}\nNet {v:+.1f} per 100 vs an average GNAC team\nRank {int(rk)} in the GNAC"
                dc = "dot" if t == focus else "ctxd"
                o.append(f'<g data-team="{escape(t)}" data-tip="{escape(tip)}"><circle class="hit" cx="{sx(i):.1f}" '
                         f'cy="{sy(v):.1f}" r="8"/><circle class="{dc}" cx="{sx(i):.1f}" cy="{sy(v):.1f}" '
                         f'r="{5 if t == focus else 2.5}"/></g>')
    f = e[e.team == focus].sort_values("season")
    if len(f):
        last = f.iloc[-1]
        o.append(f'<text x="{sx(seasons.index(last.season)) + 10:.1f}" y="{sy(last.net)+4:.1f}" class="lbl">'
                 f'{escape(focus)} (rank {int(last["rank"])})</text>')
    o.append("</svg>")
    return "".join(o)


def fingerprint(v):
    groups = ["results", "results vs talent", "offense", "defense", "tempo", "rotation", "game management", "players"]
    d = v.copy()
    d["z"] = d.did / d.placebo_sd.replace(0, np.nan)
    d = d[d.z.notna()]
    rows = []
    for g in groups:
        sub = d[d.group == g].sort_values("z", key=lambda s: -s.abs())
        if len(sub):
            rows.append(("group", g))
            rows += [("row", r) for _, r in sub.iterrows()]
    W, rowh, L, R, T = 860, 24, 290, 230, 6
    H = T + rowh * len(rows) + 40
    m = max(4.0, float(np.nanmax(np.abs(np.r_[d.z.to_numpy(), [p / s for ps, s in zip(d.placebo, d.placebo_sd)
                                                               for p in ps.values() if s and s == s]]))) * 1.1)
    sx = lambda z: L + (max(min(z, m), -m) + m) / (2 * m) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Shifts with the new coach vs placebo teams">']
    for z in range(-int(m), int(m) + 1):
        o.append(f'<line class="grid" x1="{sx(z):.1f}" x2="{sx(z):.1f}" y1="{T}" y2="{H-34}"/>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-34}"/>')
    for z in (-2, -1, 1, 2):
        if abs(z) <= m:
            o.append(f'<g class="tick"><text x="{sx(z):.1f}" y="{H-20}" text-anchor="middle">{z:+d}</text></g>')
    for i, (kind, r) in enumerate(rows):
        y = T + i * rowh + rowh / 2
        if kind == "group":
            o.append(f'<text class="grp" x="8" y="{y+4:.1f}">{escape(r)}</text>')
            continue
        for p in r.placebo.values():
            o.append(f'<line class="ptick" x1="{sx(p / r.placebo_sd):.1f}" x2="{sx(p / r.placebo_sd):.1f}" '
                     f'y1="{y-6:.1f}" y2="{y+6:.1f}"/>')
        better = {1: "higher is better", -1: "lower is better", 0: "neither direction is better"}[int(r.better)]
        tip = (f"{r.label}\nWith the coach: {r.focus_shift:+.2f} vs before; rest of the GNAC {r.others_shift:+.2f}\n"
               f"Difference {r.did:+.2f} ({better})\nBigger than {r.beats_placebo:.0%} of the {len(r.placebo)} placebo "
               f"teams → {r.verdict}")
        cls = ' class="lbl vclear"' if r.verdict == "clear" else ' class="lbl"'
        rad = 4.5 if r.verdict == "can't tell" else 6
        o.append(f'<g data-tip="{escape(tip)}"><rect class="hit" x="0" y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text{cls} x="{L-10}" y="{y+4:.1f}" text-anchor="end">{escape(r.label)}</text>'
                 f'<circle class="dot" cx="{sx(r.z):.1f}" cy="{y:.1f}" r="{rad}"/>'
                 f'<text x="{W-R+12}" y="{y+4:.1f}">{r.did:+.1f} · {VERDICT_TEXT[r.verdict]}</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'← lower than the league\'s shift · shift ÷ spread of placebo shifts · higher →</text></svg>')
    return "".join(o)


def talent_strip(t, focus, start):
    seasons = sorted(t.season.unique())
    W, H, L, R, T, B = 820, 300, 50, 30, 14, 34
    y0, y1 = t.talent_resid.min() - 2, t.talent_resid.max() + 2
    n = len(seasons)
    sx = lambda i: L + ((i + 0.5) / n) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Net rating minus roster projection, every team-season">']
    for v in _ticks(y0, y1, 5):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-6}" y="{sy(v)+4:.1f}" text-anchor="end">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
    o.append(f'<line class="axis" x1="{L}" x2="{W-R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    rng = np.random.default_rng(1)
    for i, s in enumerate(seasons):
        o.append(f'<g class="tick"><text x="{sx(i):.1f}" y="{H-12}" text-anchor="middle">{escape(s)}</text></g>')
        for r in t[t.season == s].itertuples():
            x = sx(i) + (0 if r.team == focus else rng.uniform(-14, 14))
            tip = f"{r.team} {s}\nNet {r.net:+.1f}, roster projection {r.proj_net:+.1f}\n→ {r.talent_resid:+.1f} vs projection"
            if r.team == focus:
                cls = "dot" if s >= start else "ring"
                o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}"><circle class="hit" cx="{x:.1f}" '
                         f'cy="{sy(r.talent_resid):.1f}" r="9"/><circle class="{cls}" cx="{x:.1f}" '
                         f'cy="{sy(r.talent_resid):.1f}" r="6"/></g>')
            else:
                o.append(f'<circle class="ctxd" cx="{x:.1f}" cy="{sy(r.talent_resid):.1f}" r="3" '
                         f'data-team="{escape(r.team)}" data-tip="{escape(tip)}"/>')
    o.append("</svg>")
    return "".join(o)


def build_coach_report(res, out_html, coach_name=None, title=None):
    focus, start = res["focus"], res["start"]
    who = coach_name or "the new coach"
    title = title or f"{focus}: before and with {who}"
    v = res["verdicts"]
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    st = res["strength"]
    f = st[st.team == focus]
    pre_net = f[f.season.isin(res["pre"])].net.mean()
    post_net = f[f.season.isin(res["post"])].net.mean()
    n_clear = int((v.verdict == "clear").sum())
    n_sugg = int((v.verdict == "suggestive").sum())
    callout = (f'<div class="callout"><div class="stat"><b>{pre_net:+.1f}</b><span>net rating before '
               f'({escape(res["pre"][0])} to {escape(res["pre"][-1])}, per 100 vs average GNAC team)</span></div>'
               f'<div class="stat"><b>{post_net:+.1f}</b><span>net rating with {escape(who)} '
               f'({escape(res["post"][0])} to {escape(res["post"][-1])})</span></div>'
               f'<div class="stat"><b>{n_clear}</b><span>measures with a clear change of the {len(v)} compared</span></div>'
               f'<div class="stat"><b>{n_sugg}</b><span>suggestive changes</span></div></div>')
    card("Team strength by season",
         f"Opponent-adjusted net rating (points per 100 possessions vs an average GNAC team). {escape(focus)} in color; the "
         "rest of the GNAC in gray for context.", strength_lines(st, focus, start),
         _tbl(f.sort_values("season"), ["season", "off", "def", "net", "rank", "games"],
              ["Season", "Offense", "Defense (+ = allows more)", "Net", "GNAC rank", "Games"]))
    card(f"What changed with {escape(who)}",
         f"Each row: how much {escape(focus)} moved from the seasons before to the seasons with {escape(who)}, minus how much "
         "the rest of the GNAC moved over the same years (so league-wide trends don't count). Gray ticks: the same "
         "calculation for every other GNAC team as if it had changed coaches that year (placebos). Rows are put on a "
         "common scale (shift ÷ spread of the placebo shifts); the real change is in the text. Clear = bigger than every "
         "placebo and at least 2.5 spreads; suggestive = bigger than 75% of placebos and at least 1.5 spreads. In "
         f"simulated seasons with no real change, about 2% of measures came out clear and about 15% suggestive by chance, "
         f"so with {len(v)} measures expect roughly {max(round(0.02 * len(v)), 0)} clear and {round(0.15 * len(v))} "
         "suggestive from noise alone. Style, offense and defense are opponent-adjusted; rotation and game management "
         "are raw. Hover for details.",
         _key([("dot", f"{focus} shift beyond the league's")]) +
         '<div class="key"><span><svg width="14" height="14"><line class="ptick" x1="7" x2="7" y1="1" y2="13"/></svg>'
         'placebo teams</span></div>' + fingerprint(v),
         _tbl(v.sort_values(["group", "verdict"]), ["group", "label", "focus_shift", "others_shift", "did", "placebo_sd",
                                                    "beats_placebo", "verdict"],
              ["Group", "Measure", f"{focus} change", "Rest of GNAC change", "Difference", "Placebo spread",
               "Share of placebos beaten", "Verdict"], nd=2))
    inh = res["inherited"]
    if len(inh):
        ip = res["inherited_players"]
        cols = [c for c in ("floor_pct", "usage", "three_share", "rim_share", "pts100", "ast100") if f"{c}_chg" in ip]
        card(f"Same players, new coach ({escape(res['start'])})",
             f"Players who played for {escape(focus)} both the season before {escape(who)} arrived and her first season. "
             "Their change in each measure is compared with the change for returning players on the other GNAC teams over "
             "the same two seasons. Changes in how the same players are used point to coaching rather than new personnel.",
             _tbl(inh, ["label", "focus_change", "others_change", "did", "se", "n_focus", "verdict"],
                  ["Measure", f"{focus} returners", "Other GNAC returners", "Difference", "SE", "Players", "Verdict"]),
             _tbl(ip, ["player"] + [x for c in cols for x in (f"{c}_before", f"{c}_after")],
                  ["Player"] + [x for c in cols for x in (f"{c} before", f"{c} after")], summary="Each player (table)"))
    t = res["talent"]
    if len(t):
        card("Results compared with roster talent",
             "Each dot is one GNAC team-season: opponent-adjusted net rating minus what the roster was projected to be "
             "worth before the season (from players' previous ratings and typical newcomers). Above zero = better than "
             f"the talent suggested. {escape(focus)}: rings = before, filled = with {escape(who)}.",
             _key([("ring", "before"), ("dot", f"with {who}")]) + talent_strip(t, focus, start),
             _tbl(t[t.team == focus].sort_values("season"), ["season", "net", "proj_net", "talent_resid"],
                  ["Season", "Net (centered)", "Roster projection", "Difference"]))
    tp = res["team_players"]
    if len(tp):
        fp = tp[tp.team == focus].sort_values("season")
        league = tp.groupby("season")[["dev_resid", "newcomer_resid", "returning_share"]].mean().add_prefix("gnac_")
        fp = fp.merge(league, left_on="season", right_index=True, how="left")
        card("Player development and roster building",
             "Returning players: how much better (or worse) they were than their projection from the season before, "
             "averaged by possessions. Newcomers and transfers: same, compared with what typical GNAC newcomers produce. "
             "Returning share: share of possessions played by players back from the season before. GNAC columns are the "
             "league average that season.",
             _tbl(fp, ["season", "dev_resid", "gnac_dev_resid", "newcomer_resid", "gnac_newcomer_resid", "returning_share",
                       "gnac_returning_share"],
                  ["Season", "Returners vs proj.", "GNAC returners", "Newcomers vs proj.", "GNAC newcomers",
                   "Returning share %", "GNAC returning share %"]))
    sections.append('<section class="card"><h2>Reading this fairly</h2><p class="sub">'
                    "A few seasons per era is a small sample: most measures will say “can't tell”, and that is an honest "
                    "answer, not a verdict on the coach. The first season usually mixes a new system with an inherited "
                    "roster. Teams that also changed coaches in these years sit among the placebos and make the bar "
                    "higher, not lower. Results-vs-talent separates coaching from recruiting only as well as the "
                    "projections capture talent; injuries, transfers out mid-season and schedule changes all show up "
                    "there too.</p></section>")
    opts = '<option value="">None</option>' + "".join(
        f'<option value="{escape(t)}">{escape(t)}</option>' for t in sorted(st.team.unique()))
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">Seasons before: {escape(', '.join(res['pre']))}. With {escape(who)}:
{escape(', '.join(res['post']))}. Every comparison is against the rest of the GNAC over the same seasons. Hover any mark
for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl">{opts}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_html


__all__ = ["build_coach_report", "fmt", "pd"]
