"""Team trends report: one self-contained HTML page from the `teamtrends` tables.

Conventions as in the other reports: inline SVG, hover tooltips, highlight-a-team selector, table view under
every chart, light/dark. Blue/red only where a value is better/worse (points allowed, points per 100);
shot mix, pace and fouling tendencies are neither, so they get a one-hue scale for size with the sign in
the text, and stay unshaded when the estimate is within noise.
"""

from html import escape

import numpy as np

from .earlycharts import CSS, EXTRA_CSS, JS, _key, _seq_class, _tbl, _ticks, fmt, short
from .teamtrends import FACTOR_NAME, FACTORS, LABEL

MORE_CSS = """
.gdot{fill:var(--muted);opacity:.55}
.l2{fill:none;stroke:var(--s2);stroke-width:2}.d2{fill:var(--s2);stroke:var(--surface-1);stroke-width:1.5}
.barm{fill:var(--s1)}
"""


def _div_good(v, scale):
    """Diverging class where negative = good (fewer points allowed)."""
    if v is None or v != v:
        return "d0"
    k = int(min(5, np.ceil(abs(v) / scale))) if abs(v) >= scale / 2 else 0
    return "d0" if k == 0 else ("dp" if v < 0 else "dn") + str(k)


def defense_strip(bd, games, season):
    """Each GNAC defense: dots = single games (opponent's offensive rating minus that opponent's usual),
    big dot + line = the estimate and its 90% range."""
    d = bd[bd.gnac].sort_values("def_rtg_effect")
    g = games[games.season == season]
    W, rowh, L, R, T = 820, 34, 170, 200, 8
    H = T + rowh * len(d) + 44
    vals = g[g.opponent.isin(d.team)].vs_usual
    lo = min(vals.quantile(0.02) if len(vals) else -20, (d.def_rtg_effect - 1.645 * d.def_rtg_se).min()) - 2
    hi = max(vals.quantile(0.98) if len(vals) else 20, (d.def_rtg_effect + 1.645 * d.def_rtg_se).max()) + 2
    sx = lambda v: L + (min(max(v, lo), hi) - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Each defense: opponents vs their usual offensive rating">']
    for v in _ticks(lo, hi):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v:+g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-36}"/>')
    rng = np.random.default_rng(0)
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + rowh / 2
        gg = g[g.opponent == r.team]
        o.append(f'<g data-team="{escape(r.team)}"><text class="lbl" x="{L-12}" y="{y+4:.1f}" text-anchor="end">'
                 f'{escape(r.team)}</text>')
        for q in gg.itertuples():
            jy = y + rng.uniform(-7, 7)
            tip = (f"{r.team} defense vs {q.team} ({q.date})\n{q.team} scored {q.off_rtg:.0f} per 100; "
                   f"usually {q.expected:.0f}\n→ {q.vs_usual:+.1f} vs usual")
            o.append(f'<circle class="gdot" cx="{sx(q.vs_usual):.1f}" cy="{jy:.1f}" r="3" data-tip="{escape(tip)}"/>')
        lo90, hi90 = r.def_rtg_effect - 1.645 * r.def_rtg_se, r.def_rtg_effect + 1.645 * r.def_rtg_se
        tip = (f"{r.team} defense\nOpponents score {abs(r.def_rtg_effect):.1f} {'fewer' if r.def_rtg_effect < 0 else 'more'} "
               f"points per 100 than usual\n90% range {lo90:+.1f} to {hi90:+.1f} · {r.games} games")
        o.append(f'<g data-tip="{escape(tip)}"><rect class="hit" x="{L}" y="{y-rowh/2:.1f}" width="{W-L}" height="{rowh}"/>'
                 f'<line class="rng" x1="{sx(lo90):.1f}" x2="{sx(hi90):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="dot" cx="{sx(r.def_rtg_effect):.1f}" cy="{y:.1f}" r="6.5"/>'
                 f'<text x="{W-R+12}" y="{y+4:.1f}">{r.def_rtg_effect:+.1f} per 100 vs usual</text></g></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'← opponents score less than usual · points per 100 vs that opponent\'s usual · more than usual →</text></svg>')
    return "".join(o)


def _heat(rows, cols, labels, val, se=None, mode="good", scale=1.5, nd=1, W_col=86):
    """rows: list of (team, {col: value}); mode 'good' = diverging, negative is better (blue);
    'size' = one-hue shading by size where clear (|v| > 1.645 se)."""
    L, T, rh = 170, 70, 26
    W, H = L + W_col * len(cols) + 10, T + rh * len(rows) + 6
    o = [f'<svg viewBox="0 0 {W} {H}" style="max-width:{W * 1.2:.0f}px" role="img">']
    for j, c in enumerate(cols):
        x = L + j * W_col + W_col / 2
        o.append(f'<text transform="translate({x:.0f} {T-8}) rotate(-30)" class="lbl">{escape(labels[c])}</text>')
    for i, (t, r) in enumerate(rows):
        y = T + i * rh
        o.append(f'<g data-team="{escape(t)}"><text class="lbl" x="{L-10}" y="{y+17}" text-anchor="end">{escape(t)}</text>')
        for j, c in enumerate(cols):
            v = r.get(c, np.nan)
            s = (se or {}).get((t, c), np.nan)
            if v != v:
                continue
            if mode == "good":
                cls = _div_good(v, scale)
            else:
                clear = s == s and abs(v) > 1.645 * s
                cls = _seq_class(v / scale) if clear else "dz"
            ink = ("sqt" if cls.startswith("sq") else "cd") if cls[-1:] in ("4", "5") else "cl"
            tip = f"{t}: {labels[c]} {v:+.{nd}f}" + (f" (±{1.645 * s:.{nd}f})" if s == s else "")
            o.append(f'<g data-tip="{escape(tip)}"><rect class="{cls}" x="{L + j*W_col + 1}" y="{y+1}" width="{W_col-2}" '
                     f'height="{rh-2}" rx="3"/><text class="{ink}" x="{L + j*W_col + W_col/2:.0f}" y="{y+17}" '
                     f'text-anchor="middle">{v:+.{nd}f}</text></g>')
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


def team_season_lines(effects, teams):
    """Per team: offense effect and points prevented (−defense effect) on offensive rating, by season."""
    e = effects[(effects.stat == "off_rtg") & effects.team.isin(teams)]
    seasons = sorted(e.season.unique())
    y0 = min(e.off.min(), (-e["def"]).min()) - 2
    y1 = max(e.off.max(), (-e["def"]).max()) + 2
    panels = []
    W, H, L, R, T, B = 200, 140, 30, 8, 20, 20
    n = len(seasons)
    sx = lambda i: L + (i / max(n - 1, 1)) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    for t in teams:
        d = e[e.team == t].set_index("season").reindex(seasons)
        o = [f'<svg viewBox="0 0 {W} {H}" role="img" data-team="{escape(t)}"><text class="ttl" x="{L}" y="12">{escape(short(t))}</text>']
        for v in _ticks(y0, y1, 4):
            o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                     f'<g class="tick"><text x="{L-4}" y="{sy(v)+3:.1f}" text-anchor="end">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
        for vals, line_cls, dot_cls, name in ((d.off, "ln", "dot", "offense"), (-d["def"], "l2", "d2", "defense")):
            pts = [(sx(i), sy(v)) for i, v in enumerate(vals) if v == v]
            if len(pts) > 1:
                o.append(f'<polyline class="{line_cls}" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
            for i, v in enumerate(vals):
                if v == v:
                    tip = f"{t} {seasons[i]}\n{name}: {v:+.1f} per 100 vs average"
                    o.append(f'<g data-tip="{escape(tip)}"><circle class="hit" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="8"/>'
                             f'<circle class="{dot_cls}" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="3"/></g>')
        o.append(f'<text x="{L}" y="{H-4}">{escape(seasons[0][2:])}</text><text x="{W-R}" y="{H-4}" '
                 f'text-anchor="end">{escape(seasons[-1][2:])}</text></svg>')
        panels.append("".join(o))
    return '<div class="sm">' + "".join(panels) + "</div>"


def league_lines(trends):
    stats = list(dict.fromkeys(trends.stat))
    panels = []
    for c in stats:
        d = trends[trends.stat == c].sort_values("season")
        seasons, ys = d.season.tolist(), d.level.tolist()
        pad = max((max(ys) - min(ys)) * 0.25, 0.5)
        W, H, L, R, T, B = 200, 130, 36, 8, 20, 20
        y0, y1 = min(ys) - pad, max(ys) + pad
        n = len(ys)
        sx = lambda i: L + (i / max(n - 1, 1)) * (W - L - R)  # noqa: E731
        sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
        o = [f'<svg viewBox="0 0 {W} {H}" role="img"><text class="ttl" x="4" y="12">{escape(LABEL[c][:30])}</text>']
        for v in _ticks(y0, y1, 4):
            o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                     f'<g class="tick"><text x="{L-4}" y="{sy(v)+3:.1f}" text-anchor="end">{v:g}</text></g>')
        if n > 1:
            o.append('<polyline class="ln" points="' + " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys)) + '"/>')
        for i, (s, v) in enumerate(zip(seasons, ys)):
            o.append(f'<g data-tip="{escape(f"{LABEL[c]}, {s}: {v:.1f} (average GNAC team)")}">'
                     f'<circle class="hit" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="8"/><circle class="dot" cx="{sx(i):.1f}" '
                     f'cy="{sy(v):.1f}" r="3"/></g>')
        o.append(f'<text x="{L}" y="{H-4}">{escape(seasons[0][2:])}</text><text x="{W-R}" y="{H-4}" '
                 f'text-anchor="end">{escape(seasons[-1][2:])}</text></svg>')
        panels.append("".join(o))
    return '<div class="sm">' + "".join(panels) + "</div>"


def stability_bars(stab):
    d = stab.sort_values("lasting_share", ascending=False)
    W, rowh, L, R, T = 820, 24, 300, 70, 6
    H = T + rowh * len(d) + 40
    sx = lambda v: L + v * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of team differences that last across seasons">']
    for v in (0, .25, .5, .75, 1):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-34}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-20}" text-anchor="middle">{v:.0%}</text></g>')
    side_name = {"off": "offense", "def": "defense allowed", "tempo": "tempo"}
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + 3
        lab = f"{r.label} · {side_name[r.side]}"
        tip = (f"{lab}\nProgram spread {r.program_sd:.2f}, year-to-year spread {r.season_sd:.2f}\n"
               f"{r.lasting_share:.0%} of the differences between teams last from season to season")
        o.append(f'<g data-tip="{escape(tip)}"><rect class="hit" x="0" y="{y-3}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+12}" text-anchor="end">{escape(lab)}</text>'
                 f'<rect class="barm" x="{L}" y="{y}" width="{max(sx(r.lasting_share) - L, 1):.1f}" height="{rowh-8}" rx="3"/>'
                 f'<text x="{sx(r.lasting_share) + 6:.1f}" y="{y+12}">{r.lasting_share:.0%}</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'share of team-to-team differences that are a lasting program trait →</text></svg>')
    return "".join(o)


def build_trends_report(res, out_html, season, title="GNAC team trends"):
    bd, eff, games = res["breakdown"], res["effects"], res["games"]
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    gbd = bd[bd.gnac]
    best = gbd.iloc[0]
    n_games = int(games[games.season == season].game.nunique())
    seasons = sorted(eff.season.unique())
    callout = (f'<div class="callout"><div class="stat"><b>{len(seasons)}</b><span>seasons ({escape(seasons[0])} to '
               f'{escape(seasons[-1])})</span></div><div class="stat"><b>{n_games}</b><span>games in {escape(season)}</span></div>'
               f'<div class="stat"><b>{escape(short(best.team))} {best.def_rtg_effect:+.1f}</b><span>best defense: opponents '
               f'vs their usual, per 100</span></div><div class="stat"><b>{res["factor_r2"]:.0%}</b><span>of game-to-game '
               f'offensive rating explained by the four factors</span></div></div>')
    card(f"Defense: how far each team holds opponents below their usual ({escape(season)})",
         "Each small dot is one game: the opponent's offensive rating minus what that opponent usually scores (its own "
         "offense level this season, adjusted for its schedule and home court). The large dot is the estimate for the "
         "defense, combining those games with the program's history; the line is its 90% range. Negative = opponents "
         "score less than usual against this team.",
         _key([("dot", "defense estimate"), ("range", "90% range")]) + defense_strip(bd, games, season),
         _tbl(gbd, ["team", "def_rtg_effect", "def_rtg_se", "games"], ["Team", "vs usual (per 100)", "SE", "Games"]))
    parts = [FACTOR_NAME[f] for f in FACTORS if FACTOR_NAME[f] in bd]
    rows = [(r.team, {c: getattr(r, c) for c in parts + ["factors_total", "def_rtg_effect"]}) for r in gbd.itertuples()]
    labels = {**{p: p.capitalize() for p in parts}, "factors_total": "Four factors total", "def_rtg_effect": "Measured directly"}
    w = res["factor_weights"]
    card("Where each defense's effect comes from",
         "Points per 100 that each defense takes away (blue) or gives up (red) through opponents' shooting (eFG%), "
         "turnovers, offensive rebounds and free-throw trips, compared with what those opponents usually do. Each "
         "factor's effect is converted to points with weights from past games (+1 eFG point ≈ "
         f"{w['exec_efg']:.2f} pts/100, +1 turnover % ≈ {w['exec_tov_pct']:.2f}, +1 off. rebound % ≈ "
         f"{w['oreb_pct']:.2f}, +1 FTA per 100 FGA ≈ {w['ft_rate']:.2f}). The total of the four should be close to "
         "the effect measured directly.",
         _heat(rows, parts + ["factors_total", "def_rtg_effect"], labels, None, mode="good", scale=1.5),
         _tbl(gbd, ["team"] + parts + ["factors_total", "def_rtg_effect"], ["Team"] + [labels[p] for p in parts] +
              ["Four factors total", "Measured directly"]))
    e = eff[(eff.season == season) & eff.gnac]
    mix = [c for c in ("three_rate_n", "rim_rate_n", "mid_rate_n", "fouls100", "ft_rate", "oreb_pct") if c in set(e.stat)]
    if mix:
        teams = list(gbd.team)
        for side, h, sub in (("def", "What each defense allows vs opponents' usual",
                              "How opponents' shot mix, free throws, fouls and offensive rebounding change against each "
                              "defense, compared with what those opponents usually do. Shaded = clear (beyond the 90% "
                              "range); darker = bigger. Neither direction is good or bad in itself for shot mix."),
                             ("off", "What each offense does vs an average defense",
                              "Each offense's tendencies compared with an average GNAC team, adjusted for the defenses it "
                              "faced (fouls: drawn by this offense). Shaded = clear; darker = bigger.")):
            piv = e[e.stat.isin(mix)].pivot_table(index="team", columns="stat", values=side)
            sep = e[e.stat.isin(mix)].set_index(["team", "stat"])[f"{side}_se"].to_dict()
            rows = [(t, piv.loc[t].to_dict()) for t in teams if t in piv.index]
            card(h, sub, _shade_note() + _heat(rows, mix, LABEL, None, se=sep, mode="size", scale=1.5),
                 _tbl(piv.reindex(teams).reset_index(), ["team"] + mix, ["Team"] + [LABEL[c] for c in mix]))
    pace = eff[(eff.stat == "pace_n") & (eff.season == season) & eff.gnac]
    if len(pace):
        rows = [(r.team, {"tempo": r.tempo}) for r in pace.sort_values("tempo", ascending=False).itertuples()]
        card("Tempo", "Each team's effect on the pace of its games (possessions per 40 minutes in close-game minutes), "
             "adjusted for opponents. Faster is not better or worse.",
             _heat(rows, ["tempo"], {"tempo": "Tempo effect"}, None,
                   se={(r.team, "tempo"): r.tempo_se for r in pace.itertuples()}, mode="size", scale=1.0),
             _tbl(pace.sort_values("tempo", ascending=False), ["team", "tempo", "tempo_se", "games"], ["Team", "Tempo", "SE", "Games"]))
    if len(seasons) > 1:
        gteams = sorted(eff[eff.gnac & (eff.stat == "off_rtg")].groupby("team").season.nunique().loc[lambda s: s > 1].index)
        card("Offense and defense over the seasons",
             "Each team's offense (points per 100 above an average GNAC team) and defense (points per 100 prevented, "
             "so up is better for both), adjusted for opponents, season by season. One scale for all panels.",
             '<div class="key"><span><svg width="22" height="14"><line class="ln" x1="1" x2="21" y1="7" y2="7"/>'
             '<circle class="dot" cx="11" cy="7" r="3"/></svg>offense</span><span><svg width="22" height="14">'
             '<line class="l2" x1="1" x2="21" y1="7" y2="7"/><circle class="d2" cx="11" cy="7" r="3"/></svg>'
             'defense (points prevented)</span></div>' + team_season_lines(eff, gteams),
             _tbl(eff[(eff.stat == "off_rtg") & eff.gnac].pivot_table(index="team", columns="season", values="off").reset_index(),
                  ["team"] + seasons, ["Team (offense)"] + seasons) +
             _tbl(eff[(eff.stat == "off_rtg") & eff.gnac].pivot_table(index="team", columns="season", values="def").reset_index(),
                  ["team"] + seasons, ["Team (defense, + allows more)"] + seasons, summary="Table view (defense)"))
        card("League-wide trends", "The average GNAC team each season, after adjusting for home court. Seasons with no "
             "conference games yet share the previous season's level.", league_lines(res["trends"]),
             _tbl(res["trends"].pivot_table(index="label", columns="season", values="level").reset_index(),
                  ["label"] + seasons, ["Measure"] + seasons))
        card("Which team traits last?", "Share of the differences between teams that are a lasting program trait "
             "(the rest changes from season to season). High = history is a good guide to this season; low = each "
             "season is mostly new. Estimated from all seasons; with ten programs these shares are rough.",
             stability_bars(res["stability"]),
             _tbl(res["stability"], ["label", "side", "program_sd", "season_sd", "lasting_share"],
                  ["Measure", "Side", "Program spread", "Year-to-year spread", "Lasting share"], nd=2))
    opts = '<option value="">None</option>' + "".join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in gbd.team)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE_CSS}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">Focus season {escape(season)}. Every number is adjusted for opponents and home
court, using every built season: each team-season is pulled toward its program's history by an amount
learned from the data. Hover any mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl">{opts}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html


def _shade_note():
    sw = lambda c: f'<svg width="22" height="14"><rect class="{c}" x="1" y="1" width="20" height="12" rx="3"/></svg>'  # noqa: E731
    return ('<div class="key">' + f"<span>{sw('dz')}within the 90% range of zero</span>"
            f"<span>{sw('sq2')}clear, small</span><span>{sw('sq5')}clear, large</span></div>")


__all__ = ["build_trends_report", "fmt"]
