"""Stability report: when do BPM, bpm_raw and RAPM become trustworthy? One self-contained HTML page."""

from html import escape

import numpy as np

from .earlycharts import CSS, EXTRA_CSS, JS, _tbl

NAMES = {"bpm": "BPM", "bpm_raw": "bpm_raw", "rapm": "RAPM", "o_bpm": "Offensive BPM", "d_bpm": "Defensive BPM",
         "o_rapm": "Offensive RAPM", "d_rapm": "Defensive RAPM"}
SERIES = {"bpm": "s1", "bpm_raw": "s2", "rapm": "s3"}
MORE_CSS = """.ln1{fill:none;stroke:var(--s1);stroke-width:2}.ln2{fill:none;stroke:var(--s2);stroke-width:2}
.ln3{fill:none;stroke:var(--s3);stroke-width:2}.pt1{fill:var(--s1)}.pt2{fill:var(--s2)}.pt3{fill:var(--s3)}
.pt1,.pt2,.pt3{stroke:var(--surface-1);stroke-width:2}.ref{stroke:var(--axis);stroke-dasharray:3 3}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
.callout{display:flex;gap:14px;flex-wrap:wrap;margin:0 0 18px}.stat{background:var(--surface-1);border:1px solid var(--border);
border-radius:10px;padding:12px 16px;flex:1 1 200px}.stat b{display:block;font-size:24px;font-variant-numeric:tabular-nums}
.stat span{font-size:12px;color:var(--ink-2)}"""


def _legend(metrics):
    return '<div class="legend">' + "".join(
        f'<span><i class="sw" style="background:var(--{SERIES[m]})"></i>{escape(NAMES[m])}</span>' for m in metrics) + "</div>"


def line_chart(curve, ycol, metrics, fits=None, y0=0.0, y1=1.0, refs=(0.5, 0.7), ylabel="", W=720, H=320, aria=""):
    """Points per possession bin (log x), one line per metric; optional fitted n/(n+M) curves."""
    L, R, T, B = 46, 90, 14, 40
    c = curve[curve.metric.isin(metrics)]
    if c.empty:
        return ""
    x0, x1 = 50, max(2000, float(c.n.max()) * 1.1)
    sx = lambda v: L + (np.log(v) - np.log(x0)) / (np.log(x1) - np.log(x0)) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(aria)}">']
    step = 0.1 if (y1 - y0) <= 0.8 else 0.2
    for v in np.arange(np.ceil(y0 / step - 1e-9) * step, y1 + 1e-9, step):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-6}" y="{sy(v)+3:.1f}" text-anchor="end">{v:.1f}</text></g>')
    for r in refs:
        o.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{sy(r):.1f}" y2="{sy(r):.1f}"/>')
    for v in (50, 100, 250, 500, 1000, 2000, 4000):
        if x0 <= v <= x1:
            o.append(f'<g class="tick"><text x="{sx(v):.1f}" y="{H-B+16}" text-anchor="middle">{v:,}</text></g>')
    o.append(f'<line class="axis" x1="{L}" x2="{W-R}" y1="{H-B}" y2="{H-B}"/>'
             f'<text x="{(L+W-R)/2:.0f}" y="{H-6}" text-anchor="middle">possessions per player in each set of games</text>'
             f'<text x="{L}" y="{T-2}" class="muted">{escape(ylabel)}</text>')
    ends = []
    for i, m in enumerate(metrics, 1):
        d = c[c.metric == m].sort_values("n")
        k = list(SERIES).index(m) + 1 if m in SERIES else i
        if fits is not None and m in fits and fits[m] == fits[m]:
            M = fits[m]
            xs = np.exp(np.linspace(np.log(x0), np.log(x1), 60))
            o.append(f'<polyline class="ln{k}" points="' + " ".join(f"{sx(x):.1f},{sy(min(max(x/(x+M), y0), y1)):.1f}" for x in xs) + '"/>')
            ends.append((sy(min(max(x1 / (x1 + M), y0), y1)), m, k))
        elif len(d) > 1:
            o.append(f'<polyline class="ln{k}" points="' + " ".join(f"{sx(x):.1f},{sy(min(max(v, y0), y1)):.1f}" for x, v in zip(d.n, d[ycol])) + '"/>')
            ends.append((sy(min(max(d[ycol].iloc[-1], y0), y1)), m, k))
        for r in d.itertuples():
            v = getattr(r, ycol)
            tip = f"{NAMES[m]} · {r.bin} possessions per set (avg {r.n:.0f})\n{ycol.replace('_', ' ')} = {v:.2f} · {r.players} players"
            o.append(f'<g data-tip="{escape(tip)}"><circle class="hit" cx="{sx(r.n):.1f}" cy="{sy(min(max(v, y0), y1)):.1f}" r="9"/>'
                     f'<circle class="pt{k}" cx="{sx(r.n):.1f}" cy="{sy(min(max(v, y0), y1)):.1f}" r="4"/></g>')
    ends.sort()
    last = -99
    for y, m, k in ends:            # direct labels at the right edge, nudged apart
        y = max(y, last + 13)
        last = y
        o.append(f'<text class="lbl" x="{W-R+6}" y="{y+4:.1f}">{escape(NAMES[m])}</text>')
    o.append("</svg>")
    return "".join(o)


def build_stability_report(res, out_html, title="When do player ratings become stable?"):
    s = res["summary"].set_index("metric")
    c = res["curve"]
    ctx = res["context"]
    spg = ctx.get("starter_per_game", np.nan)
    fits = s.M.to_dict()
    main = [m for m in ("bpm", "bpm_raw", "rapm") if m in s.index]

    def games(n):
        return n / spg if spg and spg == spg else np.nan

    stats = "".join(
        f'<div class="stat"><b>{s.M[m]:,.0f}</b><span>possessions until {NAMES[m]} is half signal, half noise '
        f'(≈ {games(s.M[m]):.0f} games for a starter)</span></div>' for m in main)
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    card("How consistent is each rating?",
         "Each season's games split into two separate sets; every player rated on each set separately; the correlation "
         "between her two ratings, among players with about the same playing time. Dots are the data, lines the fitted "
         "curve n / (n + M). Dashed lines mark 0.5 (half signal) and 0.7.",
         _legend(main) + line_chart(c, "r", main, fits, ylabel="consistency between the two sets (correlation)", aria="Consistency by possessions"),
         _tbl(c[c.metric.isin(main)], ["metric", "bin", "n", "players", "r", "skill_sd", "sd"],
              ["Rating", "Possessions per set", "Average", "Players", "Consistency", "Skill spread", "Total spread"], nd=2))

    card("Which rating predicts on-court impact best?",
         "Consistent isn't the same as right: box score ratings can be consistent partly because they measure a "
         "player's style. Here each rating from one set of games is compared with the player's lineup RAPM in the "
         "<em>other</em> set. That RAPM is noisy, so every value is low; what matters is which rating is highest at "
         "each amount of playing time.",
         _legend(main) + line_chart(c, "predicts_rapm", main, None, y0=-0.1, y1=0.7, refs=(0,),
                                    ylabel="correlation with RAPM in the other games", aria="Prediction of other games' RAPM"))

    rows = s.reset_index()
    rows["name"] = rows.metric.map(NAMES)
    rows["games_half"] = rows.M.map(games)
    rows["games_r70"] = rows.poss_r70.map(games)
    note = ""
    over = rows[rows.M > rows.max_n]
    if len(over):
        note = ('<p class="note">' + ", ".join(escape(x) for x in over.name) + ": half-signal point is beyond the playing time "
                "in the data (sets are at most half a season), so it's extrapolated from the curve.</p>")
    card("The numbers",
         f"M = possessions at which a rating is half signal, half noise (90% range from resampling seasons). A starter plays "
         f"about {spg:.0f} possessions a game (offense + defense) and about {ctx.get('starter', np.nan):,.0f} in a full season; "
         f"a typical rotation player about {ctx.get('rotation_per_game', np.nan):.0f} a game. M is also a guide to the "
         f"prior weight K in <code>players --history</code>, <code>early</code> and <code>weekly</code>: how many "
         f"possessions of this season the preseason projection should count as.",
         "", _tbl(rows, ["name", "M", "M_lo90", "M_hi90", "games_half", "poss_r70", "games_r70", "r_at_500", "r_at_1000",
                          "predicts_rapm_150", "predicts_rapm_400", "predicts_rapm_1000"],
                  ["Rating", "M", "90% low", "90% high", "Games (starter)", "Poss. for 0.7", "Games for 0.7", "At 500", "At 1,000",
                   "Predicts RAPM (150-400)", "(400-1,000)", "(1,000+)"], summary="Show table") + note)

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE_CSS}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(', '.join(res['seasons']))}. Sets of {', '.join(f'{int(f*100)}%' for f in res['fractions'])} of each
season's games, {res['reps']} shuffles each; GNAC players only. Hover any point for details; every chart has a table view.</p>
<div class="callout">{stats}</div>
<div class="bar"><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html