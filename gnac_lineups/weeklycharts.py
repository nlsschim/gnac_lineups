"""Weekly page: projected standings, odds by week, team power rankings, player rankings with movement.

One self-contained HTML page (same conventions as the other reports: inline SVG, hover tooltips, table views,
light/dark, highlight-a-team). The focus series is one color; the second line in the odds panels uses the
second categorical color with a legend; movement up/down is better/worse so it uses blue/red text with ▲/▼
(never color alone).
"""

from html import escape

import numpy as np
import pandas as pd

from .earlycharts import CSS, EXTRA_CSS, JS, _tbl, _ticks, fmt, short

MORE = """
.up{fill:var(--dp5);font-weight:600}.down{fill:var(--dn5);font-weight:600}.flat{fill:var(--muted)}
.oddbar{fill:var(--s1);opacity:.85}.oddbg{fill:var(--grid);opacity:.5}
.l2{fill:none;stroke:var(--s2);stroke-width:2}.d2{fill:var(--s2)}
.spark{fill:none;stroke:var(--s1);stroke-width:1.6}
.rk{font-variant-numeric:tabular-nums;font-weight:600;fill:var(--ink)}
"""


def player_rankings(player_weekly, min_poss=100, top=25):
    """Rank GNAC players by rating each week (those with min_poss possessions by then); movement vs the
    previous week. Returns (latest table with ranks, long table of every week's ranks)."""
    pw = player_weekly.copy()
    pw = pw[pw.possessions >= min_poss]
    pw["rank"] = pw.groupby("week").rapm.rank(ascending=False, method="first").astype(int)
    weeks = sorted(pw.week.unique())
    if not weeks:
        return pd.DataFrame(), pw
    last = pw[pw.week == weeks[-1]].sort_values("rank")
    if len(weeks) > 1:
        prev = pw[pw.week == weeks[-2]].set_index("player_key")["rank"]
        last["prev_rank"] = last.player_key.map(prev)
    else:
        last["prev_rank"] = np.nan
    last["change"] = last.prev_rank - last["rank"]
    return last.head(top).reset_index(drop=True), pw


def team_power(team_weekly):
    tw = team_weekly[team_weekly.gnac].copy()
    tw["rank"] = tw.groupby("week").net.rank(ascending=False, method="first").astype(int)
    weeks = sorted(tw.week.unique())
    last = tw[tw.week == weeks[-1]].sort_values("rank")
    if len(weeks) > 1:
        prev = tw[tw.week == weeks[-2]].set_index("team")["rank"]
        last["prev_rank"] = last.team.map(prev)
    else:
        last["prev_rank"] = np.nan
    last["change"] = last.prev_rank - last["rank"]
    return last.reset_index(drop=True), tw


def _move(change):
    if change != change:
        return '<tspan class="flat">new</tspan>'
    c = int(change)
    if c > 0:
        return f'<tspan class="up">▲{c}</tspan>'
    if c < 0:
        return f'<tspan class="down">▼{-c}</tspan>'
    return '<tspan class="flat">–</tspan>'


def _spark(xs_vals, x0, y0, w, h, lo, hi):
    vals = [v for v in xs_vals]
    pts = []
    n = len(vals)
    for i, v in enumerate(vals):
        if v == v:
            x = x0 + (i / max(n - 1, 1)) * w
            y = y0 + h - (v - lo) / (hi - lo if hi > lo else 1) * h
            pts.append(f"{x:.1f},{y:.1f}")
    if len(pts) < 2:
        return ""
    return f'<polyline class="spark" points="{" ".join(pts)}"/><circle class="dot" cx="{pts[-1].split(",")[0]}" cy="{pts[-1].split(",")[1]}" r="2.5"/>'


def standings_chart(st, info):
    d = st.reset_index(drop=True)
    total = int((d.wins + d.losses + d.games_left).max()) if len(d) else 18
    W, rowh, L, T = 900, 32, 190, 30
    plotw = 300
    H = T + rowh * len(d) + 40
    sx = lambda v: L + v / max(total, 1) * plotw  # noqa: E731
    cols = [("Now", 70), ("1st", 70), ("Bye", 70), ("Tourney", 70)]
    cx0 = L + plotw + 40
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Projected conference standings">']
    o.append(f'<text class="muted" x="{L}" y="{T-12}">projected conference wins (dot) · 80% range (bar)</text>')
    for j, (c, wd) in enumerate(cols):
        xc = cx0 + 35 if j == 0 else cx0 + 70 + (j - 1) * 100 + 38
        o.append(f'<text class="lbl" x="{xc:.0f}" y="{T-12}" text-anchor="middle">{c}</text>')
    for v in range(0, total + 1, 3 if total > 12 else 2):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v}</text></g>')
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + rowh / 2
        tip = (f"{r.team}\nConference record now {r.wins}-{r.losses}, {r.games_left} left\n"
               f"Projected {r.proj_wins:.1f}-{r.proj_losses:.1f} (80% range {r.wins_lo:.0f} to {r.wins_hi:.0f} wins)\n"
               f"Rating {r.rating:+.1f} per 100 (±{1.645 * r.rating_se:.1f})\n1st {r.p_first:.0f}% · top {info['bye_teams']} "
               f"(bye) {r.p_bye:.0f}% · top {info['tourney_teams']} (tournament) {r.p_tourney:.0f}%")
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}"><rect class="hit" x="0" y="{y-rowh/2:.1f}" '
                 f'width="{W}" height="{rowh}"/><text class="lbl" x="{L-12}" y="{y+4:.1f}" text-anchor="end">'
                 f'<tspan class="rk">{i+1}.</tspan> {escape(r.team)}</text>'
                 f'<line class="rng" x1="{sx(r.wins_lo):.1f}" x2="{sx(r.wins_hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="dot" cx="{sx(r.proj_wins):.1f}" cy="{y:.1f}" r="6"/>'
                 f'<text x="{sx(r.proj_wins):.1f}" y="{y-9:.1f}" text-anchor="middle" class="muted" '
                 f'style="font-size:10px">{r.proj_wins:.1f}</text>'
                 f'<text x="{cx0 + 35:.0f}" y="{y+4:.1f}" text-anchor="middle">{r.wins}-{r.losses}</text>')
        for j, v in enumerate((r.p_first, r.p_bye, r.p_tourney)):
            x = cx0 + 70 + j * 100
            o.append(f'<rect class="oddbg" x="{x}" y="{y-7:.1f}" width="50" height="14" rx="3"/>'
                     f'<rect class="oddbar" x="{x}" y="{y-7:.1f}" width="{max(0.5 * v, 0.5):.1f}" height="14" rx="3"/>'
                     f'<text x="{x + 56}" y="{y+4:.1f}" style="font-size:11px">{v:.0f}%</text>')
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


def odds_panels(hist, teams):
    weeks = sorted(hist.week.unique())
    panels = []
    W, H, L, R, T, B = 200, 130, 30, 8, 20, 20
    n = len(weeks)
    sx = lambda i: L + (i / max(n - 1, 1)) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (100 - v) / 100 * (H - T - B)  # noqa: E731
    for t in teams:
        d = hist[hist.team == t].set_index("week").reindex(weeks)
        o = [f'<svg viewBox="0 0 {W} {H}" role="img" data-team="{escape(t)}"><text class="ttl" x="{L}" y="12">'
             f'{escape(short(t))}  {d.p_tourney.iloc[-1]:.0f}%</text>']
        for v in (0, 50, 100):
            o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                     f'<g class="tick"><text x="{L-4}" y="{sy(v)+3:.1f}" text-anchor="end">{v}%</text></g>')
        for col, lc, dc, name in (("p_tourney", "ln", "dot", "makes tournament"), ("p_first", "l2", "d2", "finishes 1st")):
            vals = d[col].tolist()
            pts = [(sx(i), sy(v)) for i, v in enumerate(vals) if v == v]
            if len(pts) > 1:
                o.append(f'<polyline class="{lc}" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
            for i, v in enumerate(vals):
                if v == v:
                    o.append(f'<g data-tip="{escape(f"{t}, through {weeks[i]}: {name} {v:.0f}%")}"><circle class="hit" '
                             f'cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="7"/><circle class="{dc}" cx="{sx(i):.1f}" '
                             f'cy="{sy(v):.1f}" r="2.5"/></g>')
        o.append(f'<text x="{L}" y="{H-4}">{escape(weeks[0][5:])}</text><text x="{W-R}" y="{H-4}" '
                 f'text-anchor="end">{escape(weeks[-1][5:])}</text></svg>')
        panels.append("".join(o))
    return '<div class="sm">' + "".join(panels) + "</div>"


def ranking_rows(last, long, key, label_fn, tip_fn, value="rapm", lo_col=None, hi_col=None, min_span=4.0):
    """Ranked rows: rank, movement, name, value with range, sparkline of value by week (each row on its own
    scale, at least min_span points tall, so direction shows without exaggerating small wiggles)."""
    weeks = sorted(long.week.unique())
    W, rowh, T = 900, 28, 26
    L = 300
    plot_x, plot_w = L + 10, 300
    sp_x, sp_w = plot_x + plot_w + 70, 140
    H = T + rowh * len(last) + 30
    lo = (last[lo_col].min() if lo_col else last[value].min()) - 1
    hi = (last[hi_col].max() if hi_col else last[value].max()) + 1
    sx = lambda v: plot_x + (v - lo) / (hi - lo) * plot_w  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">'
         f'<text class="muted" x="{plot_x}" y="{T-10}">rating, per 100 possessions (90% range)</text>'
         f'<text class="muted" x="{sp_x}" y="{T-10}">week by week (each row its own scale)</text>']
    for v in _ticks(lo, hi, 5):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-26}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-12}" text-anchor="middle">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
    for i, r in enumerate(last.itertuples()):
        y = T + i * rowh + rowh / 2
        series = long[long[key] == getattr(r, key)].set_index("week").reindex(weeks)[value].tolist()
        rng_line = ""
        if lo_col and hi_col:
            rng_line = (f'<line class="rng" x1="{sx(getattr(r, lo_col)):.1f}" x2="{sx(getattr(r, hi_col)):.1f}" '
                        f'y1="{y:.1f}" y2="{y:.1f}"/>')
        sv = [v for v in series if v == v]
        mid = (max(sv) + min(sv)) / 2 if sv else 0
        span = max((max(sv) - min(sv)) if sv else 0, min_span)
        slo, shi = mid - span / 2, mid + span / 2
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip_fn(r))}"><rect class="hit" x="0" '
                 f'y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text x="8" y="{y+4:.1f}"><tspan class="rk">{int(r.rank)}</tspan></text>'
                 f'<text x="40" y="{y+4:.1f}" style="font-size:11px">{_move(r.change)}</text>'
                 f'<text class="lbl" x="{L}" y="{y+4:.1f}" text-anchor="end">{escape(label_fn(r))}</text>'
                 f'{rng_line}<circle class="dot" cx="{sx(getattr(r, value)):.1f}" cy="{y:.1f}" r="5.5"/>'
                 f'<text x="{plot_x + plot_w + 10}" y="{y+4:.1f}">{getattr(r, value):+.1f}</text>'
                 f'{_spark(series, sp_x, y - 9, sp_w, 18, slo, shi)}</g>')
    o.append("</svg>")
    return "".join(o)


def build_weekly_page(out_html, season, through, standings, odds_hist, power, power_long, players, players_long,
                      info, group, n_games, early_link="early_report.html", title="GNAC women's basketball: weekly"):
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    top_team = standings.iloc[0]
    callout = '<div class="callout">'
    callout += (f'<div class="stat"><b>{escape(short(top_team.team))} {top_team.p_first:.0f}%</b><span>most likely '
                f'regular-season champion</span></div>')
    if len(power):
        p1 = power.iloc[0]
        callout += f'<div class="stat"><b>{escape(short(p1.team))} {p1.net:+.1f}</b><span>#1 in the power rankings</span></div>'
    if len(players):
        pl = players.iloc[0]
        callout += f'<div class="stat"><b>{escape(pl.player)}</b><span>#1 player ({escape(short(pl.team))}, {pl.rapm:+.1f})</span></div>'
    callout += (f'<div class="stat"><b>{info["conference_games"]}</b><span>conference games played; '
                f'{n_games} games in all</span></div></div>')
    conf_note = ("No conference games yet, so these odds come from preseason projections and non-conference games. "
                 if info["conference_games"] == 0 else "")
    card("Projected conference standings",
         f"{conf_note}The rest of the conference schedule ({escape(info['schedule'])}) played out 10,000 times from each "
         f"team's current rating and its uncertainty. Dot = average projected conference wins, bar = 80% range. "
         f"1st = regular-season title; Bye = top {info['bye_teams']}; Tourney = top {info['tourney_teams']} (GNAC "
         "championship field). Ties are broken at random, not by the real tiebreakers.",
         standings_chart(standings, info),
         _tbl(standings, ["team", "wins", "losses", "games_left", "proj_wins", "proj_losses", "wins_lo", "wins_hi", "p_first",
                          "p_bye", "p_tourney", "rating"],
              ["Team", "W", "L", "Left", "Proj. W", "Proj. L", "W (10%)", "W (90%)", "1st %", "Bye %", "Tourney %", "Rating"]))
    if odds_hist.week.nunique() > 1:
        card("Odds week by week", "Chance to make the GNAC tournament and to finish first, recomputed with games through "
             "each Sunday.",
             '<div class="key"><span><svg width="22" height="14"><line class="ln" x1="1" x2="21" y1="7" y2="7"/></svg>'
             'makes tournament</span><span><svg width="22" height="14"><line class="l2" x1="1" x2="21" y1="7" y2="7"/>'
             '</svg>finishes 1st</span></div>' + odds_panels(odds_hist, list(standings.team)),
             _tbl(odds_hist.pivot(index="team", columns="week", values="p_tourney").reset_index(),
                  ["team"] + sorted(odds_hist.week.unique()), ["Team (tournament %)"] + sorted(odds_hist.week.unique()), nd=0))
    if len(power):
        card("Power rankings", f"Opponent-adjusted net rating (points per 100 vs an average GNAC team; average "
             f"non-conference opponent {group['group_net']:+.1f}). ▲/▼ = places moved since last week.",
             ranking_rows(power, power_long, "team", lambda r: r.team,
                          lambda r: f"{r.team}\nRating {r.net:+.1f} (90% range {r.net - 1.645 * r.se_net:+.1f} to "
                                    f"{r.net + 1.645 * r.se_net:+.1f})\nOffense {r.o:+.1f}, defense {r.d:+.1f} · {r.games} games",
                          value="net", lo_col="lo", hi_col="hi"),
             _tbl(power, ["rank", "prev_rank", "team", "net", "o", "d", "games"],
                  ["Rank", "Last week", "Team", "Rating", "Offense", "Defense", "Games"]))
    if len(players):
        card("Player rankings", "Each player's rating: her preseason projection updated with this season's lineups and "
             "box scores (points per 100 possessions vs an average GNAC player). Players with at least "
             f"{int(info.get('min_poss', 100))} possessions. ▲/▼ = places moved since last week; “new” = first week on the list.",
             ranking_rows(players, players_long, "player_key", lambda r: f"{r.player} · {short(r.team)}",
                          lambda r: f"{r.player} ({r.team})\nRating {r.rapm:+.1f} (90% range {r.rapm_lo90:+.1f} to "
                                    f"{r.rapm_hi90:+.1f})\nProjected before the season {r.proj:+.1f}\n"
                                    f"{r.possessions:.0f} possessions",
                          value="rapm", lo_col="rapm_lo90", hi_col="rapm_hi90"),
             _tbl(players, ["rank", "prev_rank", "player", "team", "rapm", "rapm_lo90", "rapm_hi90", "proj", "possessions"],
                  ["Rank", "Last week", "Player", "Team", "Rating", "90% low", "90% high", "Projection", "Poss."]))
    opts = '<option value="">None</option>' + "".join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in standings.team)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(season)}, games through {escape(through)}. Ratings adjust for opponents and
start from preseason projections built on past GNAC seasons. <a href="{escape(early_link)}">Full early-season report →</a>
Hover any mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl">{opts}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html


__all__ = ["build_weekly_page", "fmt"]
