"""Team comparison charts: one self-contained HTML report built from data/teams.csv.

No plotting library needed: charts are inline SVG with hover tooltips, a "highlight a team"
selector, a table view under every chart, and light/dark themes.

Color use:
  * teams are nominal entities and there are 10, more than a categorical palette can carry,
    so every team shares one color, each mark is labelled with the team name, and the
    selector highlights one team at a time;
  * better/worse than the GNAC average is polarity, shown with a diverging blue (better) /
    red (worse) pair around a neutral gray;
  * shot mix uses four categorical slots (rim, paint, mid, three), validated for color-blind
    separation in both themes.
"""

import json
from html import escape

import numpy as np
import pandas as pd

from .teams import HIGHER_IS_BETTER

SHORT = {"Western Washington": "WWU", "Saint Martin's": "SMU", "Central Washington": "CWU",
         "Northwest Nazarene": "NNU", "MSU Billings": "MSUB", "Alaska Anchorage": "UAA",
         "Western Oregon": "WOU", "Simon Fraser": "SFU", "Seattle Pacific": "SPU", "Alaska": "UAF"}

LABELS = {
    "pace": "Pace (poss/40)", "off_rtg": "Offensive rating", "def_rtg": "Defensive rating", "net_rtg": "Net rating",
    "efg": "eFG%", "tov_pct": "Turnover %", "oreb_pct": "Off. rebound %", "ft_rate": "FT rate",
    "opp_efg": "Opp. eFG%", "opp_tov_pct": "Opp. turnover %", "dreb_pct": "Def. rebound %", "opp_ft_rate": "Opp. FT rate",
    "rim_share": "Rim share", "paint_share": "Paint share", "mid_share": "Midrange share", "three_share": "Three share",
    "rim_fg": "Rim FG%", "mid_fg": "Midrange FG%", "three_fg": "3P%", "ft_pct": "FT%",
    "opp_three_share": "Opp. three share", "opp_rim_share": "Opp. rim share",
    "ast_rate": "Assist rate", "stl_pct": "Steal %", "blk_pct": "Block %",
    "paint_pts": "Paint pts/g", "fb_pts": "Fast-break pts/g", "sc_pts": "2nd-chance pts/g", "pot_pts": "Pts off TO/g",
    "bench_pts": "Bench pts/g", "bench_share": "Bench share of pts",
    "rotation_10mpg": "Players 10+ mpg", "top5_min_share": "Top-5 minutes share", "lineups_pg": "Lineups per game",
    "top_lineup_share": "Top lineup share", "clutch_net_rtg": "Close games",
    "runs_8_made_pg": "8-0 runs made/g", "runs_8_allowed_pg": "8-0 runs allowed/g",
    "q1_net_pg": "Q1", "q2_net_pg": "Q2", "q3_net_pg": "Q3", "q4_net_pg": "Q4",
}

CSS = """
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink-2:#52514e;--muted:#898781;
 --grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;
 --s4-ink:#0b0b0b;--good:#2a78d6;--bad:#e34948;--mid:#f0efec;
 --dp1:#d7e6f8;--dp2:#a9c8ee;--dp3:#78a9e4;--dp4:#4b8cdb;--dp5:#2a78d6;
 --dn1:#f5dcd9;--dn2:#efb5b1;--dn3:#ea8f8b;--dn4:#e66b69;--dn5:#e34948;--cell-ink-light:#0b0b0b;--cell-ink-dark:#ffffff}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#1a1a19;
 --page:#0d0d0d;--ink:#f0efec;--ink-2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
 --s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s4-ink:#0b0b0b;--good:#3987e5;--bad:#e66767;--mid:#383835;
 --dp1:#36465a;--dp2:#36557e;--dp3:#3765a2;--dp4:#3876c3;--dp5:#3987e5;
 --dn1:#4a3a39;--dn2:#6a4645;--dn3:#8b5251;--dn4:#ab5e5d;--dn5:#e66767;--cell-ink-light:#f0efec;--cell-ink-dark:#ffffff}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--page:#0d0d0d;--ink:#f0efec;--ink-2:#c3c2b7;
 --muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;
 --s4:#c98500;--s4-ink:#0b0b0b;--good:#3987e5;--bad:#e66767;--mid:#383835;
 --dp1:#36465a;--dp2:#36557e;--dp3:#3765a2;--dp4:#3876c3;--dp5:#3987e5;
 --dn1:#4a3a39;--dn2:#6a4645;--dn3:#8b5251;--dn4:#ab5e5d;--dn5:#e66767;--cell-ink-light:#f0efec;--cell-ink-dark:#ffffff}
body{margin:0;background:var(--page)}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--page);padding:24px;
 max-width:1040px;margin:0 auto}
h1{font-size:22px;font-weight:600;margin:0 0 4px}h2{font-size:16px;font-weight:600;margin:0 0 2px}
.sub{color:var(--ink-2);font-size:13px;margin:0 0 14px;line-height:1.45}
.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:16px 0 20px;font-size:13px;color:var(--ink-2)}
select,button{font:inherit;color:var(--ink);background:var(--surface-1);border:1px solid var(--border);border-radius:6px;padding:5px 8px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:18px 18px 12px;margin:0 0 18px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:inherit;fill:var(--ink-2);font-size:11px}
svg .lbl{fill:var(--ink);font-size:11px}svg .ttl{fill:var(--ink);font-size:12px;font-weight:600}
svg .muted{fill:var(--muted)}.tick text{font-variant-numeric:tabular-nums}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.dot{fill:var(--s1);stroke:var(--surface-1);stroke-width:2}.barp{fill:var(--good)}.barn{fill:var(--bad)}
.mono{fill:var(--s1)}.z1{fill:var(--s1)}.z2{fill:var(--s2)}.z3{fill:var(--s3)}.z4{fill:var(--s4)}
.zl{fill:#fff;font-size:10px}.zl4{fill:var(--s4-ink);font-size:10px}
.dp1{fill:var(--dp1)}.dp2{fill:var(--dp2)}.dp3{fill:var(--dp3)}.dp4{fill:var(--dp4)}.dp5{fill:var(--dp5)}
.dn1{fill:var(--dn1)}.dn2{fill:var(--dn2)}.dn3{fill:var(--dn3)}.dn4{fill:var(--dn4)}.dn5{fill:var(--dn5)}.d0{fill:var(--mid)}
.cl{fill:var(--cell-ink-light);font-size:11px;font-variant-numeric:tabular-nums}.cd{fill:var(--cell-ink-dark);font-size:11px;font-variant-numeric:tabular-nums}
.hit{fill:transparent;cursor:default}
[data-team]{transition:opacity .15s}.dim{opacity:.18}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--ink-2);margin:4px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
details{margin-top:8px;font-size:12px;color:var(--ink-2)}summary{cursor:pointer}
table{border-collapse:collapse;margin-top:8px;font-variant-numeric:tabular-nums}
th,td{padding:3px 9px;border-bottom:1px solid var(--grid);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--ink);font-weight:600}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--ink);border:1px solid var(--border);
 border-radius:6px;padding:6px 9px;font-size:12px;line-height:1.4;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:9;white-space:pre}
.note{font-size:12px;color:var(--muted);margin:6px 0 0}
.grid2{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px 18px}
@media (max-width:760px){.grid2{grid-template-columns:repeat(2,minmax(0,1fr))}}
"""

JS = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');
 if(!t){tip.style.display='none';return}tip.textContent=t.getAttribute('data-tip');tip.style.display='block';
 const x=Math.min(e.clientX+14,window.innerWidth-tip.offsetWidth-8);tip.style.left=x+'px';tip.style.top=(e.clientY+14)+'px'});
document.getElementById('hl').addEventListener('change',e=>{const v=e.target.value;
 document.querySelectorAll('[data-team]').forEach(el=>{el.classList.toggle('dim',!!v&&el.getAttribute('data-team')!==v)})});
document.getElementById('theme').addEventListener('click',()=>{const r=document.documentElement;
 const dark=r.getAttribute('data-theme')==='dark'||(!r.getAttribute('data-theme')&&matchMedia('(prefers-color-scheme: dark)').matches);
 r.setAttribute('data-theme',dark?'light':'dark')});
const trait=document.getElementById('trait');if(trait){trait.addEventListener('change',e=>{
 document.querySelectorAll('.trait-plot').forEach(p=>p.style.display=p.dataset.trait===e.target.value?'block':'none')})}
"""


def short(t):
    if t in SHORT:
        return SHORT[t]
    return "".join(w[0] for w in t.replace("-", " ").split() if w[0].isalpha()).upper()[:5]


def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{nd}f}"


def _ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = np.ceil(lo / step) * step
    return [round(v, 6) for v in np.arange(start, hi + step * 0.001, step)]


def _place_labels(points, W, R, char_w=6.6, h=12):
    """points: list of (cx, cy, text). Returns list of (x, y, anchor) avoiding overlaps where possible."""
    placed = [(cx - 8, cy - 8, cx + 8, cy + 8) for cx, cy, _ in points]   # dots are obstacles too
    out = []
    for cx, cy, txt in points:
        w = char_w * len(txt)
        cands = [(cx + 10, cy + 4, "start"), (cx - 10, cy + 4, "end"), (cx + 10, cy - 9, "start"),
                 (cx + 10, cy + 17, "start"), (cx - 10, cy - 9, "end"), (cx - 10, cy + 17, "end")]
        best = None
        for x, y, anc in cands:
            x0 = x if anc == "start" else x - w
            box = (x0, y - h + 2, x0 + w, y + 2)
            if box[2] > W - R + 20:
                continue
            own = (cx - 8, cy - 8, cx + 8, cy + 8)
            hit = any(b != own and not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed)
            if not hit:
                best = (x, y, anc, box)
                break
        if best is None:
            x, y, anc = cands[0]
            best = (x, y, anc, (x, y - h + 2, x + w, y + 2))
        placed.append(best[3])
        out.append(best[:3])
    return out


def _table(df, cols, nd=1):
    head = "<tr><th>Team</th>" + "".join(f"<th>{escape(LABELS.get(c, c))}</th>" for c in cols) + "</tr>"
    body = "".join("<tr><td>" + escape(t) + "</td>" + "".join(f"<td>{fmt(r[c], nd)}</td>" for c in cols) + "</tr>"
                   for t, r in df.iterrows())
    return f"<details><summary>Table view</summary><table>{head}{body}</table></details>"


def _div_class(z):
    """Diverging step for a standardized 'goodness' score (positive = better)."""
    if z is None or np.isnan(z):
        return "d0"
    k = int(min(5, np.ceil(abs(z) / 0.4))) if abs(z) >= 0.2 else 0
    return "d0" if k == 0 else ("dp" if z > 0 else "dn") + str(k)


def _cell_ink(cls):
    return "cd" if cls in ("dp4", "dp5", "dn4", "dn5") else "cl"


# ------------------------------------------------------------------ chart builders

def scatter_off_def(prof, avg):
    W, H, L, R, T, B = 760, 440, 56, 24, 20, 46
    x, y = prof.off_rtg, prof.def_rtg
    pad = 3
    x0, x1 = x.min() - pad, x.max() + pad
    y0, y1 = y.min() - pad, y.max() + pad   # lower defensive rating is better: drawn at the top
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (v - y0) / (y1 - y0) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Offensive vs defensive rating by team">']
    for v in _ticks(x0, x1):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-B}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-B+16}" text-anchor="middle">{v:g}</text></g>')
    for v in _ticks(y0, y1):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v:g}</text></g>')
    # GNAC average cross-hairs
    o.append(f'<line class="axis" x1="{sx(avg.off_rtg):.1f}" x2="{sx(avg.off_rtg):.1f}" y1="{T}" y2="{H-B}"/>'
             f'<line class="axis" x1="{L}" x2="{W-R}" y1="{sy(avg.def_rtg):.1f}" y2="{sy(avg.def_rtg):.1f}"/>')
    o.append(f'<text class="muted" x="{W-R-4}" y="{T-6}" text-anchor="end">better offense, better defense ↗</text>'
             f'<text class="muted" x="{L+6}" y="{H-B-8}">worse offense, worse defense</text>'
             f'<text class="muted" x="{sx(avg.off_rtg)+5:.1f}" y="{H-B-8}">GNAC avg</text>')
    o.append(f'<text x="{(L+W-R)/2}" y="{H-8}" text-anchor="middle">Offensive rating (points scored per 100 possessions) →</text>'
             f'<text transform="translate(14 {(T+H-B)/2}) rotate(-90)" text-anchor="middle">'
             f'← Defensive rating (points allowed per 100; lower is better, so up)</text>')
    pts = [(sx(r.off_rtg), sy(r.def_rtg), short(t)) for t, r in prof.iterrows()]
    for (t, r), (cx, cy, s), (lx, ly, anc) in zip(prof.iterrows(), pts, _place_labels(pts, W, R)):
        tip = f"{t}\nOffense {fmt(r.off_rtg)}  Defense {fmt(r.def_rtg)}\nNet {r.net_rtg:+.1f} per 100"
        o.append(f'<g data-team="{escape(t)}" data-tip="{escape(tip)}"><circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="14"/>'
                 f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="6"/>'
                 f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}">{escape(s)}</text></g>')
    o.append("</svg>")
    return "".join(o)


def ranked_bars(prof, col, title_unit, signed=True, nd=1):
    """Horizontal bars, teams sorted by `col`, diverging around 0 (blue above, red below)."""
    d = prof.sort_values(col, ascending=False)
    W, rowh, L, R, T = 760, 26, 150, 60, 8
    H = T + rowh * len(d) + 24
    lo, hi = min(0, d[col].min()), max(0, d[col].max())
    span0 = (hi - lo) or 1
    lo_plot = lo - 0.12 * span0 if lo < 0 else lo      # leave room for value labels left of negative bars
    span = (hi - lo_plot) or 1
    sx = lambda v: L + (v - lo_plot) / span * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for v in _ticks(lo, hi):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-22}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-8}" text-anchor="middle">{v:g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-22}"/>')
    for i, (t, r) in enumerate(d.iterrows()):
        v = r[col]
        y = T + i * rowh + 4
        x_a, x_b = sorted((sx(0), sx(v)))
        cls = "barp" if v >= 0 else "barn"
        w = max(x_b - x_a, 1)
        lab_x = x_b + 6 if v >= 0 else x_a - 6
        anchor = "start" if v >= 0 else "end"
        o.append(f'<g data-team="{escape(t)}" data-tip="{escape(t)}: {v:+.{nd}f} {title_unit}">'
                 f'<rect class="hit" x="{L-150}" y="{y-3}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+13}" text-anchor="end">{escape(t)}</text>'
                 f'<rect class="{cls}" x="{x_a:.1f}" y="{y}" width="{w:.1f}" height="{rowh-8}" rx="3"/>'
                 f'<text x="{lab_x:.1f}" y="{y+13}" text-anchor="{anchor}">{v:+.{nd}f}</text></g>')
    o.append("</svg>")
    return "".join(o)


def report_card(prof, ranks, cols):
    n = len(prof)
    W, L, T, R = 760, 150, 64, 70
    cw = (W - L - R) / len(cols)
    rh = 26
    H = T + rh * n + 6
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Rank of each team on each metric">']
    for j, c in enumerate(cols):
        x = L + j * cw + cw / 2
        o.append(f'<text transform="translate({x:.1f} {T-8}) rotate(-38)" class="lbl">{escape(LABELS.get(c, c))}</text>')
    mid = (n + 1) / 2
    for i, (t, r) in enumerate(prof.iterrows()):
        y = T + i * rh
        o.append(f'<g data-team="{escape(t)}"><text class="lbl" x="{L-10}" y="{y+17}" text-anchor="end">{escape(t)}</text>')
        for j, c in enumerate(cols):
            rk = ranks.loc[t, c] if c in ranks.columns else None
            if rk is None or pd.isna(rk):
                cls, txt = "d0", "–"
            else:
                cls, txt = _div_class((mid - rk) / (n / 2) * 2.0), str(int(rk))
            x = L + j * cw
            tip = f"{t}\n{LABELS.get(c, c)}: {fmt(r[c])}  (rank {txt} of {n})"
            o.append(f'<g data-tip="{escape(tip)}"><rect class="{cls}" x="{x+1:.1f}" y="{y+1}" width="{cw-2:.1f}" '
                     f'height="{rh-2}" rx="3"/><text class="{_cell_ink(cls)}" x="{x+cw/2:.1f}" y="{y+17}" '
                     f'text-anchor="middle">{txt}</text></g>')
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


def factor_panels(prof, avg, cols):
    """Small multiples: each team's difference from the GNAC average, colored better/worse."""
    panels = []
    teams = list(prof.index)
    for c in cols:
        hib = HIGHER_IS_BETTER.get(c, True)
        diff = prof[c] - avg[c]
        m = max(diff.abs().max(), 0.5)
        W, rowh, L, R, T = 240, 19, 46, 12, 30
        H = T + rowh * len(teams) + 6
        cx = L + (W - L - R) / 2
        sx = lambda v: cx + v / m * (W - L - R) / 2  # noqa: E731
        better = "higher is better" if hib else "lower is better"
        o = [f'<svg viewBox="0 0 {W} {H}" role="img"><text class="ttl" x="0" y="13">{escape(LABELS.get(c, c))}</text>'
             f'<text class="muted" x="0" y="26">GNAC avg {fmt(avg[c])} · {better}</text>'
             f'<line class="axis" x1="{cx:.1f}" x2="{cx:.1f}" y1="{T}" y2="{H-4}"/>']
        for i, t in enumerate(teams):
            v = diff[t]
            y = T + i * rowh + 2
            good = (v >= 0) == hib
            x_a, x_b = sorted((cx, sx(v)))
            o.append(f'<g data-team="{escape(t)}" data-tip="{escape(t)}\n{LABELS.get(c, c)} {fmt(prof.loc[t, c])} '
                     f'({v:+.1f} vs avg)"><rect class="hit" x="0" y="{y-2}" width="{W}" height="{rowh}"/>'
                     f'<text class="lbl" x="{L-6}" y="{y+11}" text-anchor="end">{escape(short(t))}</text>'
                     f'<rect class="{"barp" if good else "barn"}" x="{x_a:.1f}" y="{y}" width="{max(x_b-x_a,1):.1f}" '
                     f'height="{rowh-6}" rx="3"/></g>')
        o.append("</svg>")
        panels.append("".join(o))
    return '<div class="grid2">' + "".join(f"<div>{p}</div>" for p in panels) + "</div>"


def shot_mix(prof):
    zones = [("rim_share", "Rim", "z1", "zl"), ("paint_share", "Paint (non-rim)", "z2", "zl"),
             ("mid_share", "Midrange", "z3", "zl"), ("three_share", "Three", "z4", "zl4")]
    W, rowh, L, R, T = 760, 28, 150, 10, 6
    H = T + rowh * len(prof) + 20
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    sx = lambda v: L + v / 100 * (W - L - R)  # noqa: E731
    for v in (0, 25, 50, 75, 100):
        o.append(f'<g class="tick"><text x="{sx(v):.1f}" y="{H-4}" text-anchor="middle">{v}%</text></g>')
    for i, (t, r) in enumerate(prof.iterrows()):
        y = T + i * rowh
        vals = [max(r[z[0]], 0) for z in zones]
        tot = sum(vals) or 1
        x = L
        o.append(f'<g data-team="{escape(t)}"><text class="lbl" x="{L-10}" y="{y+15}" text-anchor="end">{escape(t)}</text>')
        tip = f"{t}\n" + "\n".join(f"{z[1]}: {fmt(r[z[0]])}% of shots" for z in zones)
        tip += f"\nFG%: rim {fmt(r.rim_fg)}, mid {fmt(r.mid_fg)}, three {fmt(r.three_fg)}"
        for (col, name, cls, lcls), v in zip(zones, vals):
            w = (W - L - R) * v / tot
            o.append(f'<rect data-tip="{escape(tip)}" class="{cls}" x="{x:.1f}" y="{y}" width="{max(w-2,0):.1f}" height="{rowh-8}" rx="3"/>')
            if w > 34:
                o.append(f'<text class="{lcls}" x="{x+w/2-1:.1f}" y="{y+14}" text-anchor="middle" pointer-events="none">{v:.0f}%</text>')
            x += w
        o.append("</g>")
    o.append("</svg>")
    legend = '<div class="legend">' + "".join(
        f'<span><i style="background:var(--s{k})"></i>{name}</span>' for k, (_, name, _, _) in enumerate(zones, 1)) + "</div>"
    return legend + "".join(o)


def heat_vs_avg(prof, avg, cols, nd=1, signed_values=False, sequential=False):
    """Heatmap of values; color = better/worse than GNAC average (standardized). With sequential=True,
    one hue light -> dark by size within each column (for traits that aren't better or worse)."""
    W, L, T = 760, 150, 30
    cw = (W - L) / len(cols)
    rh = 26
    H = T + rh * len(prof) + 4
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for j, c in enumerate(cols):
        o.append(f'<text class="lbl" x="{L + j*cw + cw/2:.1f}" y="{T-10}" text-anchor="middle">{escape(LABELS.get(c, c))}</text>')
    sd = {c: (prof[c].std() or 1) for c in cols}
    for i, (t, r) in enumerate(prof.iterrows()):
        y = T + i * rh
        o.append(f'<g data-team="{escape(t)}"><text class="lbl" x="{L-10}" y="{y+17}" text-anchor="end">{escape(t)}</text>')
        for j, c in enumerate(cols):
            v = r[c]
            hib = HIGHER_IS_BETTER.get(c, True)
            if sequential:
                lo, hi = prof[c].min(), prof[c].max()
                k = 1 if pd.isna(v) or hi == lo else 1 + int(round((v - lo) / (hi - lo) * 4))
                cls = f"dp{k}"
            else:
                z = np.nan if pd.isna(v) else (v - avg[c]) / sd[c] * (1 if hib else -1)
                cls = _div_class(z)
            x = L + j * cw
            txt = "–" if pd.isna(v) else (f"{v:+.{nd}f}" if signed_values else f"{v:.{nd}f}")
            tip = f"{t}\n{LABELS.get(c, c)}: {txt} (GNAC avg {fmt(avg[c], nd)})"
            o.append(f'<g data-tip="{escape(tip)}"><rect class="{cls}" x="{x+1:.1f}" y="{y+1}" width="{cw-2:.1f}" height="{rh-2}" rx="3"/>'
                     f'<text class="{_cell_ink(cls)}" x="{x+cw/2:.1f}" y="{y+17}" text-anchor="middle">{txt}</text></g>')
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


def trait_scatter(prof, col):
    W, H, L, R, T, B = 760, 380, 56, 30, 36, 44
    d = prof[[col, "net_rtg"]].dropna()
    x, y = d[col], d.net_rtg
    px = (x.max() - x.min()) * 0.08 or 1
    py = (y.max() - y.min()) * 0.08 or 1
    x0, x1, y0, y1 = x.min() - px, x.max() + px, y.min() - py, y.max() + py
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: H - B - (v - y0) / (y1 - y0) * (H - T - B)  # noqa: E731
    r = np.corrcoef(x, y)[0, 1] if len(d) > 2 and x.std() > 0 else np.nan
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for v in _ticks(x0, x1):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-B}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-B+16}" text-anchor="middle">{v:g}</text></g>')
    for v in _ticks(y0, y1):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v:g}</text></g>')
    if y0 < 0 < y1:
        o.append(f'<line class="axis" x1="{L}" x2="{W-R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    if not np.isnan(r):
        b1, b0 = np.polyfit(x, y, 1)
        o.append(f'<line class="axis" x1="{sx(x0):.1f}" y1="{sy(b0+b1*x0):.1f}" x2="{sx(x1):.1f}" y2="{sy(b0+b1*x1):.1f}" '
                 f'style="stroke:var(--muted);stroke-width:1.5"/>')
    o.append(f'<text x="{(L+W-R)/2}" y="{H-8}" text-anchor="middle">{escape(LABELS.get(col, col))} →</text>'
             f'<text transform="translate(14 {(T+H-B)/2}) rotate(-90)" text-anchor="middle">Net rating per 100 →</text>'
             f'<text class="ttl" x="{L}" y="14">correlation r = {fmt(r, 2)} across {len(d)} teams</text>')
    pts = [(sx(rr[col]), sy(rr.net_rtg), short(t)) for t, rr in d.iterrows()]
    for (t, rr), (cx, cy, s), (lx, ly, anc) in zip(d.iterrows(), pts, _place_labels(pts, W, R)):
        o.append(f'<g data-team="{escape(t)}" data-tip="{escape(t)}\n{LABELS.get(col, col)} {fmt(rr[col])}\nNet {rr.net_rtg:+.1f}">'
                 f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="14"/><circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="6"/>'
                 f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}">{escape(s)}</text></g>')
    o.append("</svg>")
    return "".join(o), r


def correlation_bars(prof, traits):
    rows = []
    for c in traits:
        d = prof[[c, "net_rtg"]].dropna()
        if len(d) > 2 and d[c].std() > 0:
            rows.append((c, float(np.corrcoef(d[c], d.net_rtg)[0, 1])))
    rows.sort(key=lambda t: t[1], reverse=True)
    W, rowh, L, R, T = 760, 21, 190, 50, 6
    H = T + rowh * len(rows) + 24
    sx = lambda v: L + (v + 1) / 2 * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for v in (-1, -0.5, 0, 0.5, 1):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-22}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-8}" text-anchor="middle">{v:g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-22}"/>')
    for i, (c, r) in enumerate(rows):
        y = T + i * rowh + 3
        x_a, x_b = sorted((sx(0), sx(r)))
        o.append(f'<g data-tip="{escape(LABELS.get(c, c))}: r = {r:+.2f} with net rating">'
                 f'<rect class="hit" x="0" y="{y-3}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+11}" text-anchor="end">{escape(LABELS.get(c, c))}</text>'
                 f'<rect class="mono" x="{x_a:.1f}" y="{y}" width="{max(x_b-x_a,1):.1f}" height="{rowh-7}" rx="3"/>'
                 f'<text x="{(x_b+6) if r >= 0 else (x_a-6):.1f}" y="{y+11}" text-anchor="{"start" if r >= 0 else "end"}">{r:+.2f}</text></g>')
    o.append("</svg>")
    return "".join(o), rows


# ------------------------------------------------------------------ report

def build_report(teams_csv, ranks_csv, out_html, title="GNAC team comparison", season=""):
    allp = pd.read_csv(teams_csv, index_col=0)
    avg = allp.loc["GNAC average"] if "GNAC average" in allp.index else allp.mean(numeric_only=True)
    prof = allp.drop(index="GNAC average", errors="ignore").sort_values("net_rtg", ascending=False)
    ranks = pd.read_csv(ranks_csv, index_col=0) if ranks_csv else pd.DataFrame(index=prof.index)
    n = len(prof)

    card_cols = [c for c in ["off_rtg", "def_rtg", "efg", "tov_pct", "oreb_pct", "ft_rate", "opp_efg", "opp_tov_pct",
                             "dreb_pct", "opp_ft_rate", "three_fg", "rim_fg", "ast_rate", "stl_pct", "blk_pct",
                             "clutch_net_rtg"] if c in prof.columns]
    factors = [c for c in ["efg", "tov_pct", "oreb_pct", "ft_rate", "opp_efg", "opp_tov_pct", "dreb_pct", "opp_ft_rate"]
               if c in prof.columns]
    traits = [c for c in ["pace", "three_share", "rim_share", "mid_share", "efg", "tov_pct", "oreb_pct", "ft_rate",
                          "opp_efg", "opp_tov_pct", "dreb_pct", "ast_rate", "stl_pct", "blk_pct", "fb_pts",
                          "sc_pts", "pot_pts", "bench_share", "rotation_10mpg", "top5_min_share", "lineups_pg"]
              if c in prof.columns]

    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    card("Offense vs defense", "Each dot is a team. Right = scores more per 100 possessions; up = allows fewer. "
         "Lines mark the GNAC average, so the top-right quadrant is better than average at both ends.",
         scatter_off_def(prof, avg), _table(prof, ["off_rtg", "def_rtg", "net_rtg", "pace"]))
    card("Net rating", "Points scored minus points allowed per 100 possessions in conference games. "
         "Blue = outscores opponents, red = outscored.",
         ranked_bars(prof, "net_rtg", "per 100 possessions"), _table(prof, ["net_rtg", "ppg", "opp_ppg", "games"]))
    if card_cols and len(ranks.columns):
        card("Report card: rank in the GNAC", f"1 = best of {n} on each measure (for defensive and turnover stats, "
             "lowest is best). Blue cells are top of the league, red bottom.",
             report_card(prof, ranks, card_cols), _table(prof, card_cols))
    if factors:
        card("Four factors vs the GNAC average", "How each team differs from the league average on the four things "
             "that decide most possessions: shooting (eFG%), turnovers, offensive rebounding and getting to the line. "
             "Top row = offense, bottom row = what opponents do. Blue = better than average, red = worse.",
             factor_panels(prof, avg, factors), _table(prof, factors))
    if "rim_share" in prof.columns:
        card("Shot mix", "Share of each team's shots by type. The play-by-play records shot type, not location: rim = "
             "layups, dunks, tip-ins and putbacks; paint = other two-pointers tagged in the paint; midrange = other "
             "two-point jumpers.", shot_mix(prof),
             _table(prof, ["rim_share", "paint_share", "mid_share", "three_share", "rim_fg", "mid_fg", "three_fg", "ft_pct"]))
        card("Shooting accuracy by shot type", "Field-goal percentage on each shot type. Color shows better (blue) or "
             "worse (red) than the GNAC average.",
             heat_vs_avg(prof, avg, [c for c in ["rim_fg", "mid_fg", "three_fg", "ft_pct", "efg"] if c in prof.columns]),
             _table(prof, [c for c in ["rim_fg", "mid_fg", "three_fg", "ft_pct", "efg"] if c in prof.columns]))
    src = [c for c in ["paint_pts", "fb_pts", "sc_pts", "pot_pts"] if c in prof.columns]
    if src:
        diff = pd.DataFrame({c: prof[c] - prof["opp_" + c] for c in src}, index=prof.index)
        diff_avg = diff.mean()
        card("Where the scoring edge comes from", "Points per game scored minus allowed from each source. Blue = this team "
             "wins that battle on average, red = loses it.",
             heat_vs_avg(diff, diff_avg * 0, src, signed_values=True),
             _table(pd.concat([prof[src + ["opp_" + c for c in src] + ["bench_pts", "bench_share"]]], axis=1),
                    src + ["opp_" + c for c in src] + ["bench_pts", "bench_share"]))
    qs = [c for c in ["q1_net_pg", "q2_net_pg", "q3_net_pg", "q4_net_pg"] if c in prof.columns]
    if qs:
        card("Results by quarter", "Average point margin per game in each quarter.",
             heat_vs_avg(prof, avg * 0, qs, signed_values=True), _table(prof, qs))
    if "clutch_net_rtg" in prof.columns:
        cl = prof.dropna(subset=["clutch_net_rtg"])
        card("Close games", "Net rating in the last 5 minutes of the 4th quarter or overtime with the score within 5. "
             "Samples are small (see possessions in the table), so treat big numbers with caution.",
             ranked_bars(cl, "clutch_net_rtg", "per 100 in close-game minutes"),
             _table(prof, ["clutch_net_rtg", "clutch_poss", "runs_8_made_pg", "runs_8_allowed_pg"]))
    rot = [c for c in ["rotation_10mpg", "top5_min_share", "lineups_pg", "top_lineup_share", "bench_share"] if c in prof.columns]
    if rot:
        card("Rotation", "How widely each coach spreads minutes. Higher = more players playing real minutes and more "
             "lineup variety; lower = a tight rotation built around the starters. Darker = larger value in that "
             "column; none of these is better or worse in itself.",
             heat_vs_avg(prof, avg, rot, sequential=True), _table(prof, rot))
    if traits and n >= 5:
        plots = []
        for k, c in enumerate(traits):
            svg, _ = trait_scatter(prof, c)
            plots.append(f'<div class="trait-plot" data-trait="{c}" style="display:{"block" if k == 0 else "none"}">{svg}</div>')
        sel = "".join(f'<option value="{c}">{escape(LABELS.get(c, c))}</option>' for c in traits)
        card("Does a style go with winning?", f'Pick a team trait to plot against net rating. <select id="trait">{sel}</select>',
             "".join(plots))
        bars, rows = correlation_bars(prof, traits)
        card("Every trait vs net rating", f"Correlation between each trait and net rating across {n} teams. With only {n} "
             "teams, these are hints worth checking, not findings: one team can swing a correlation, and traits are "
             "tangled together (good teams shoot well and also turn it over less). Bars to the right go with "
             "winning, bars to the left with losing; neither direction is good or bad in itself (fewer "
             "turnovers going with winning shows up as a bar to the left).", bars,
             "<details><summary>Table view</summary><table><tr><th>Trait</th><th>r</th></tr>" +
             "".join(f"<tr><td>{escape(LABELS.get(c, c))}</td><td>{r:+.2f}</td></tr>" for c, r in rows) + "</table></details>")

    opts = '<option value="">None</option>' + "".join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in prof.index)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(season)} Conference games only. Built from play-by-play by gnac_lineups.
Hover any mark for details; every chart has a table view.</p>
<div class="bar"><label>Highlight a team <select id="hl">{opts}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
