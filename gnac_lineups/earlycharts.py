"""Early-season report: one self-contained HTML page from the tables `early` writes.

Same conventions as charts.py (teams_report.html): inline SVG, hover tooltips, a highlight-a-team
selector, a table view under every chart, light/dark themes.

Color use:
  * a single series (a team's rating, a player's rating) uses one color; the preseason projection
    is drawn as a hollow/dashed neutral mark so it never competes with the current estimate;
  * above vs below projection is better/worse, shown with the diverging blue/red pair;
  * style changes are neither good nor bad, so cells use a one-hue sequential scale for size and
    the sign is in the text; cells stay unshaded when a change is within early-season noise.
"""

from html import escape

import numpy as np
import pandas as pd

# styles and helpers shared with charts.py, copied here so this report doesn't depend on that file's version
SHORT = {"Western Washington": "WWU", "Saint Martin's": "SMU", "Central Washington": "CWU",
         "Northwest Nazarene": "NNU", "MSU Billings": "MSUB", "Alaska Anchorage": "UAA",
         "Western Oregon": "WOU", "Simon Fraser": "SFU", "Seattle Pacific": "SPU", "Alaska": "UAF"}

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


EXTRA_CSS = """
.ring{fill:var(--surface-1);stroke:var(--ink-2);stroke-width:2}
.rng{stroke:var(--s1);stroke-width:2;stroke-linecap:round;opacity:.55}
.band{fill:var(--s1);opacity:.14}.ln{fill:none;stroke:var(--s1);stroke-width:2}
.pj{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:4 3}
.prev{fill:var(--muted)}
.dz{fill:transparent;stroke:var(--grid);stroke-width:1}.sq1{fill:color-mix(in srgb,var(--ink-2) 22%,var(--surface-1))}.sq2{fill:color-mix(in srgb,var(--ink-2) 30%,var(--surface-1))}
.sq3{fill:color-mix(in srgb,var(--ink-2) 48%,var(--surface-1))}.sq4{fill:color-mix(in srgb,var(--ink-2) 68%,var(--surface-1))}
.sq5{fill:color-mix(in srgb,var(--ink-2) 88%,var(--surface-1))}.sqt{fill:var(--surface-1);font-size:11px;font-variant-numeric:tabular-nums}.link{stroke:var(--axis);stroke-width:2}
.sm{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px 14px}
@media (max-width:900px){.sm{grid-template-columns:repeat(2,minmax(0,1fr))}}
.sm4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px 14px}
@media (max-width:900px){.sm4{grid-template-columns:repeat(2,minmax(0,1fr))}}
.key{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--ink-2);margin:2px 0 8px;align-items:center}
.key span{display:inline-flex;align-items:center;gap:5px}.key svg{width:auto!important;height:14px;flex:none}
.callout{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:4px 0 18px}
@media (max-width:760px){.callout{grid-template-columns:repeat(2,minmax(0,1fr))}}
.stat{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:12px 16px}
.stat b{display:block;font-size:24px;font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums}
.stat span{font-size:12px;color:var(--ink-2)}
"""


def _key(items):
    sv = {"dot": '<svg width="14" height="14"><circle class="dot" cx="7" cy="7" r="5"/></svg>',
          "ring": '<svg width="14" height="14"><circle class="ring" cx="7" cy="7" r="4.5"/></svg>',
          "range": '<svg width="22" height="14"><line class="rng" x1="2" x2="20" y1="7" y2="7"/></svg>',
          "band": '<svg width="22" height="14"><rect class="band" x="1" y="2" width="20" height="10" rx="2"/>'
                  '<line class="ln" x1="1" x2="21" y1="7" y2="7"/></svg>',
          "proj": '<svg width="22" height="14"><line class="pj" x1="1" x2="21" y1="7" y2="7"/></svg>',
          "prev": '<svg width="14" height="14"><circle class="prev" cx="7" cy="7" r="4.5"/></svg>'}
    return '<div class="key">' + "".join(f"<span>{sv[k]}{escape(t)}</span>" for k, t in items) + "</div>"


def _shade_key():
    sw = lambda c: f'<svg width="22" height="14"><rect class="{c}" x="1" y="1" width="20" height="12" rx="3"/></svg>'  # noqa: E731
    return ('<div class="key">' + f"<span>{sw('dz')}within early-season noise</span>"
            f"<span>{sw('sq2')}beyond noise, about a normal year's change</span>"
            f"<span>{sw('sq5')}beyond noise, 2.5× a normal year's change or more</span></div>")


def _tbl(df, cols, heads, nd=1, summary="Table view"):
    head = "".join(f"<th>{escape(h)}</th>" for h in heads)
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"<td>{escape(str(v))}</td>" if isinstance(v, str) else f"<td>{fmt(v, nd)}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<details><summary>{escape(summary)}</summary><table><tr>{head}</tr>{body}</table></details>"


# ------------------------------------------------------------------ team strength

def strength_chart(st):
    d = st.sort_values("net", ascending=False)
    W, rowh, L, R, T = 820, 30, 160, 210, 10
    H = T + rowh * len(d) + 44
    lo = min(d.lo90.min(), d.proj_net.min(), 0) - 2
    hi = max(d.hi90.max(), d.proj_net.max(), 0) + 2
    sx = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Team ratings now vs preseason projection">']
    for v in _ticks(lo, hi):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v:+g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-36}"/>')
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + rowh / 2
        tip = (f"{r.team}\nNow {r.net:+.1f} per 100 (90% range {r.lo90:+.1f} to {r.hi90:+.1f})\n"
               f"Preseason projection {r.proj_net:+.1f}\nOffense {r.o:+.1f}, defense {r.d:+.1f}\n"
               f"Raw net so far {r.raw_net:+.1f}, schedule {r.sos:+.1f}\n{r.games} games")
        sign = "+" if r.vs_proj >= 0 else "−"
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}">'
                 f'<rect class="hit" x="0" y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-12}" y="{y+4:.1f}" text-anchor="end">{escape(r.team)}</text>'
                 f'<line class="rng" x1="{sx(r.lo90):.1f}" x2="{sx(r.hi90):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="ring" cx="{sx(r.proj_net):.1f}" cy="{y:.1f}" r="5"/>'
                 f'<circle class="dot" cx="{sx(r.net):.1f}" cy="{y:.1f}" r="6"/>'
                 f'<text x="{W-R+14}" y="{y+4:.1f}">{sign}{abs(r.vs_proj):.1f} vs projection · '
                 f'{r.p_above_proj:.0f}% likely above</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'points per 100 possessions vs an average GNAC team →</text></svg>')
    return "".join(o)


def _small_line(xs, ys, lo, hi, ref, y0, y1, title, team, tips, W=200, H=130):
    L, R, T, B = 30, 6, 20, 18
    n = len(xs)
    sx = lambda i: L + (i / max(n - 1, 1)) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" data-team="{escape(team)}">'
         f'<text class="ttl" x="{L}" y="12">{escape(title)}</text>']
    for v in _ticks(y0, y1, 4):
        o.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                 f'<g class="tick"><text x="{L-4}" y="{sy(v)+3:.1f}" text-anchor="end">{(v if abs(v) > 1e-9 else 0):+g}</text></g>')
    if lo is not None and n > 1:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(hi)) + " " + \
              " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in reversed(list(enumerate(lo))))
        o.append(f'<polygon class="band" points="{pts}"/>')
    if ref is not None:
        o.append(f'<line class="pj" x1="{L}" x2="{W-R}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}"/>')
    if n > 1:
        o.append('<polyline class="ln" points="' + " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys)) + '"/>')
    for i, (v, tp) in enumerate(zip(ys, tips)):
        o.append(f'<g data-tip="{escape(tp)}"><circle class="hit" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="9"/>'
                 f'<circle class="dot" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="{4 if i == n - 1 else 2.5}"/></g>')
    o.append(f'<text x="{L}" y="{H-4}">{escape(xs[0][5:])}</text>'
             f'<text x="{W-R}" y="{H-4}" text-anchor="end">{escape(xs[-1][5:])}</text></svg>')
    return "".join(o)


def team_trajectories(tw, st):
    tw = tw[tw.gnac]
    weeks = sorted(tw.week.unique())
    y0 = min((tw.net - 1.645 * tw.se_net).min(), st.proj_net.min()) - 2
    y1 = max((tw.net + 1.645 * tw.se_net).max(), st.proj_net.max()) + 2
    panels = []
    for t in st.sort_values("net", ascending=False).team:
        d = tw[tw.team == t].set_index("week").reindex(weeks)
        pr = float(st.set_index("team").proj_net[t])
        ys = d.net.ffill().fillna(pr).tolist()
        se = d.se_net.ffill().fillna(0).tolist()
        tips = [f"{t}, through {w}\n{v:+.1f} per 100 (±{1.645*s:.1f})\nprojection {pr:+.1f}" for w, v, s in zip(weeks, ys, se)]
        panels.append(_small_line(weeks, ys, [v - 1.645 * s for v, s in zip(ys, se)],
                                  [v + 1.645 * s for v, s in zip(ys, se)], pr, y0, y1, short(t) + f"  {ys[-1]:+.1f}", t, tips))
    return '<div class="sm">' + "".join(panels) + "</div>"


def schedule_chart(st):
    """Raw net (scoreboard) -> adjusted rating, per team, with the schedule strength as text."""
    d = st.sort_values("sos", ascending=False)
    W, rowh, L, R, T = 820, 28, 160, 170, 8
    H = T + rowh * len(d) + 44
    lo = min(d.raw_net.min(), d.net.min(), 0) - 3
    hi = max(d.raw_net.max(), d.net.max(), 0) + 3
    sx = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Raw net rating vs adjusted rating by team">']
    for v in _ticks(lo, hi):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v:+g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-36}"/>')
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + rowh / 2
        tip = f"{r.team}\nScoreboard (raw net) {r.raw_net:+.1f}\nAverage opponent {r.sos:+.1f}\nAdjusted {r.net:+.1f}"
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}">'
                 f'<rect class="hit" x="0" y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-12}" y="{y+4:.1f}" text-anchor="end">{escape(r.team)}</text>'
                 f'<line class="link" x1="{sx(r.raw_net):.1f}" x2="{sx(r.net):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="prev" cx="{sx(r.raw_net):.1f}" cy="{y:.1f}" r="4.5"/>'
                 f'<circle class="dot" cx="{sx(r.net):.1f}" cy="{y:.1f}" r="5.5"/>'
                 f'<text x="{W-R+12}" y="{y+4:.1f}">schedule {r.sos:+.1f}</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'points per 100 possessions (teams sorted toughest schedule first) →</text></svg>')
    return "".join(o)


# ------------------------------------------------------------------ players

def breakout_bars(b, n=10):
    up = b.head(n)
    down = b.tail(n).iloc[::-1]
    d = pd.concat([up, down[~down.player_key.isin(up.player_key)]])
    W, rowh, L, R, T = 820, 24, 230, 150, 8
    H = T + rowh * len(d) + 44
    m = max(abs(d.vs_proj).max(), 1) * 1.1
    sx = lambda v: L + (v + m) / (2 * m) * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Players vs their preseason projection">']
    for v in _ticks(-m, m):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v:+g}</text></g>')
    o.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{H-36}"/>')
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + 3
        v = r.vs_proj
        x_a, x_b = sorted((sx(0), sx(v)))
        cls = "barp" if v >= 0 else "barn"
        tip = (f"{r.player} ({r.team})\nNow {r.rapm:+.1f}, projected {r.proj:+.1f} ({r.kind})\n"
               f"Box score this season {fmt(r.box_now)}\n{r.possessions:.0f} possessions · "
               f"{r.p_above_proj:.0f}% likely above projection")
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}">'
                 f'<rect class="hit" x="0" y="{y-3}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+12}" text-anchor="end">{escape(r.player)} · {escape(short(r.team))}</text>'
                 f'<rect class="{cls}" x="{x_a:.1f}" y="{y}" width="{max(x_b-x_a, 1):.1f}" height="{rowh-8}" rx="3"/>'
                 f'<text x="{W-R+10}" y="{y+12}">{v:+.1f} · {r.p_above_proj:.0f}%</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'← below projection · rating now minus preseason projection (per 100) · above projection →</text></svg>')
    return "".join(o)


def player_trajectories(pw, b, n=8):
    movers = b.reindex(b.vs_proj.abs().sort_values(ascending=False).index).head(n)
    weeks = sorted(pw.week.unique())
    sub = pw[pw.player_key.isin(movers.player_key)]
    lo = sub.rapm - 1.645 * sub.rapm_se
    hi = sub.rapm + 1.645 * sub.rapm_se
    y0 = min(lo.min(), movers.proj.min()) - 1
    y1 = max(hi.max(), movers.proj.max()) + 1
    panels = []
    for r in movers.itertuples():
        d = pw[pw.player_key == r.player_key].set_index("week").reindex(weeks)
        ys = d.rapm.ffill().fillna(r.proj).tolist()
        se = d.rapm_se.ffill().fillna(0).tolist()
        tips = [f"{r.player}, through {w}\n{v:+.1f} (±{1.645*s:.1f}), projected {r.proj:+.1f}" for w, v, s in zip(weeks, ys, se)]
        panels.append(_small_line(weeks, ys, [v - 1.645 * s for v, s in zip(ys, se)], [v + 1.645 * s for v, s in zip(ys, se)],
                                  r.proj, y0, y1, f"{r.player[:20]} · {short(r.team)}", r.team, tips))
    return '<div class="sm4">' + "".join(panels) + "</div>"


def role_dumbbell(rc, n=14):
    d = rc.reindex(rc.floor_pct_chg.abs().sort_values(ascending=False).index).head(n)
    d = d.sort_values("floor_pct_chg", ascending=False)
    W, rowh, L, R, T = 820, 24, 230, 170, 8
    H = T + rowh * len(d) + 44
    sx = lambda v: L + v / 100 * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of team possessions on the floor, last season vs now">']
    for v in range(0, 101, 20):
        o.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H-36}"/>'
                 f'<g class="tick"><text x="{sx(v):.1f}" y="{H-22}" text-anchor="middle">{v}%</text></g>')
    for i, r in enumerate(d.itertuples()):
        y = T + i * rowh + rowh / 2
        tip = (f"{r.player} ({r.team}; last season {r.last_season})\nOn the floor {r.floor_pct_prev:.0f}% → {r.floor_pct:.0f}%\n"
               f"Usage {r.usage_prev:.1f} → {r.usage:.1f}\nPoints/100 {r.pts100_prev:.1f} → {r.pts100:.1f}\n"
               f"3PA share {fmt(r.three_share_prev, 0)}% → {fmt(r.three_share, 0)}%")
        o.append(f'<g data-team="{escape(r.team)}" data-tip="{escape(tip)}">'
                 f'<rect class="hit" x="0" y="{y-rowh/2:.1f}" width="{W}" height="{rowh}"/>'
                 f'<text class="lbl" x="{L-10}" y="{y+4:.1f}" text-anchor="end">{escape(r.player)} · {escape(short(r.team))}</text>'
                 f'<line class="link" x1="{sx(r.floor_pct_prev):.1f}" x2="{sx(r.floor_pct):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<circle class="prev" cx="{sx(r.floor_pct_prev):.1f}" cy="{y:.1f}" r="4.5"/>'
                 f'<circle class="dot" cx="{sx(r.floor_pct):.1f}" cy="{y:.1f}" r="5.5"/>'
                 f'<text x="{W-R+10}" y="{y+4:.1f}">{r.floor_pct_chg:+.0f} pts · usage {r.usage_chg:+.1f}</text></g>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-2}" text-anchor="middle" class="muted">'
             f'share of her team\'s possessions on the floor →</text></svg>')
    return "".join(o)


# ------------------------------------------------------------------ style

def _seq_class(size):
    if size is None or size != size:
        return "dz"
    k = int(min(5, max(1, np.ceil(abs(size) / 0.5))))
    return f"sq{k}"


def style_heat(sc, kinds=("style", "rotation")):
    d = sc[sc.kind.isin(kinds)]
    metrics = list(dict.fromkeys(d.metric))
    labels = d.drop_duplicates("metric").set_index("metric").label
    teams = ["GNAC"] + sorted(t for t in d.team.unique() if t != "GNAC")
    cw, rh, L, T = 64, 26, 150, 92
    W, H = L + cw * len(metrics) + 10, T + rh * len(teams) + 6
    o = [f'<svg viewBox="0 0 {W} {H}" style="max-width:{W * 1.25:.0f}px" role="img" aria-label="Style changes vs last season">']
    for j, m in enumerate(metrics):
        x = L + j * cw + cw / 2
        o.append(f'<text transform="translate({x:.0f} {T-8}) rotate(-40)" class="lbl">{escape(labels[m])}</text>')
    t_idx = d.set_index(["team", "metric"])
    for i, t in enumerate(teams):
        y = T + i * rh
        o.append(f'<g data-team="{escape(t)}"><text class="lbl" x="{L-10}" y="{y+17}" text-anchor="end"'
                 f'{" style=&quot;font-weight:600&quot;" if t == "GNAC" else ""}>{escape(short(t) if t != "GNAC" else "GNAC (all)")}</text>')
        for j, m in enumerate(metrics):
            if (t, m) not in t_idx.index:
                continue
            r = t_idx.loc[(t, m)]
            beyond = r.z == r.z and abs(r.z) >= 1.645
            cls = _seq_class(r.size_vs_typical) if beyond else "dz"
            ink = "sqt" if cls in ("sq4", "sq5") else "cl"
            tip = (f"{t}: {r.label}\nNow {fmt(r.current)}, last season {fmt(r.last_season)} ({r.change:+.1f})\n"
                   f"Early-season noise ±{1.645 * r.se:.1f} → {'beyond noise' if beyond else 'within noise'}\n"
                   f"Typical year-to-year change ±{fmt(r.typical_change)}\n{r.games} games so far")
            o.append(f'<g data-tip="{escape(tip)}"><rect class="{cls}" x="{L + j*cw + 1}" y="{y+1}" width="{cw-2}" '
                     f'height="{rh-2}" rx="3"/><text class="{ink}" x="{L + j*cw + cw/2:.0f}" y="{y+17}" '
                     f'text-anchor="middle">{r.change:+.1f}</text></g>')
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


# ------------------------------------------------------------------ report

def build_early_report(res, out_html, season, through, style=None, title="GNAC early-season trends"):
    st = res["strength"]
    sections = []

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    g = res["group"]
    n_games = int(res["team_weekly"].games_so_far.max())
    top = st.iloc[0]
    over = st.sort_values("vs_proj", ascending=False).iloc[0]
    callout = (f'<div class="callout"><div class="stat"><b>{n_games}</b><span>games built so far</span></div>'
               f'<div class="stat"><b>{g["group_net"]:+.1f}</b><span>average non-conference opponent vs an average '
               f'GNAC team (per 100, ±{1.645 * g["group_se"]:.1f})</span></div>'
               f'<div class="stat"><b>{escape(short(top.team))} {top.net:+.1f}</b><span>strongest so far '
               f'(adjusted)</span></div><div class="stat"><b>{escape(short(over.team))} {over.vs_proj:+.1f}</b>'
               f'<span>furthest above its preseason projection</span></div></div>')
    card("Team strength now vs preseason",
         "Points per 100 possessions better or worse than an average GNAC team, adjusted for who each team has played "
         "and where. Early on, each rating leans on its preseason projection and moves toward the games as they "
         "accumulate, so a team far from its projection this early has earned it. “% likely above” is the chance the "
         "team is better than projected.",
         _key([("dot", "now (adjusted)"), ("ring", "preseason projection"), ("range", "90% range")]) + strength_chart(st),
         _tbl(st, ["team", "net", "lo90", "hi90", "proj_net", "vs_proj", "p_above_proj", "o", "d", "raw_net", "sos", "games"],
              ["Team", "Now", "90% low", "90% high", "Projection", "vs proj.", "% likely above", "Offense", "Defense",
               "Raw net", "Schedule", "Games"]))
    if res["team_weekly"].week.nunique() > 1:
        card("Week by week", "Each team's adjusted rating with games through each Sunday. The band is the 90% range; "
             "the dashed line is the preseason projection. All panels share one scale.",
             _key([("band", "rating and 90% range"), ("proj", "preseason projection")]) +
             team_trajectories(res["team_weekly"], st),
             _tbl(res["team_weekly"][res["team_weekly"].gnac].pivot(index="team", columns="week", values="net")
                  .reset_index(), ["team"] + sorted(res["team_weekly"].week.unique()),
                  ["Team"] + sorted(res["team_weekly"].week.unique())))
    sched = st[["team", "raw_net", "sos", "net"]].sort_values("sos", ascending=False)
    opp = res["opponents"]
    card("Schedule so far", "Gray = the scoreboard so far (points per 100 for minus against); blue = the adjusted "
         "rating. Schedule is the average opponent faced, on the same scale (vs an average GNAC team). A big "
         "scoreboard number against weak opponents shrinks once adjusted. Opponents seen only once or twice are "
         "estimated mostly from the average opponent level, since there is little to go on.",
         _key([("prev", "scoreboard (raw net)"), ("dot", "adjusted rating")]) + schedule_chart(st),
         _tbl(sched, ["team", "raw_net", "sos", "net"], ["Team", "Raw net", "Schedule", "Adjusted"]) +
         _tbl(opp.head(40), ["team", "net", "games"], ["Opponent", "Estimated rating", "Games"],
              summary="Non-conference opponents' estimated ratings"))
    b = res["breakouts"]
    if len(b):
        card("Player breakouts", "Rating now (projection updated with this season's lineups and box score) minus the "
             "preseason projection, for players with enough possessions. Blue = above projection, red = below. "
             "The percentage is the chance she is truly above her projection.",
             breakout_bars(b),
             _tbl(b.head(60), ["player", "team", "kind", "possessions", "rapm", "proj", "vs_proj", "p_above_proj", "box_now"],
                  ["Player", "Team", "Last season", "Poss.", "Now", "Projection", "vs proj.", "% likely above", "Box score now"]))
        if res["player_weekly"].week.nunique() > 1:
            card("Biggest movers, week by week", "The players furthest from their projection, with games through each "
                 "Sunday. Band = 90% range; dashed line = projection.",
                 _key([("band", "rating and 90% range"), ("proj", "preseason projection")]) +
                 player_trajectories(res["player_weekly"], b))
    rc = res["role_changes"]
    if len(rc):
        card("Role changes", "Share of her team's possessions she has been on the floor for, last season vs this season "
             "(players with a GNAC record last season). Hover for usage, scoring and shot-mix changes.",
             _key([("prev", "last season"), ("dot", "this season")]) + role_dumbbell(rc),
             _tbl(rc.sort_values("floor_pct_chg", ascending=False),
                  ["player", "team", "last_season", "floor_pct_prev", "floor_pct", "usage_prev", "usage", "pts100_prev",
                   "pts100", "three_share_prev", "three_share"],
                  ["Player", "Team", "Last season", "Floor % before", "Floor % now", "Usage before", "Usage now",
                   "Pts/100 before", "Pts/100 now", "3PA% before", "3PA% now"]))
    if style is not None and len(style):
        cols = ["team", "label", "current", "last_season", "change", "se", "typical_change", "games"]
        heads = ["Team", "Measure", "Now", "Last season", "Change", "Noise (SE)", "Typical yearly change", "Games"]
        card("Style changes vs last season",
             "Change in each team's style from last season (numbers in cells). A cell is shaded only when the change is "
             "bigger than early-season noise (90% level); darker = bigger compared with how much this measure "
             "usually moves from one season to the next. Neither direction is better or worse. Measured in close-game "
             "minutes where possible, but non-conference opponents still differ from GNAC ones; the GNAC row shows "
             "how much the whole conference shifted, which is partly the schedule.",
             _shade_key() + style_heat(style), _tbl(style[style.kind != "results"], cols, heads))
        if (style.kind == "results").any():
            card("Shooting and turnovers vs last season",
                 "Same layout for results. These depend heavily on opponent quality, so expect most GNAC teams to look "
                 "better than last season against non-conference schedules; compare a team with the GNAC row.",
                 _shade_key() + style_heat(style, kinds=("results",)), _tbl(style[style.kind == "results"], cols, heads))

    opts = '<option value="">None</option>' + "".join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in st.team)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(season)}, games through {escape(through)}. Built from play-by-play by
gnac_lineups. Before conference play every game is non-conference, so ratings are adjusted for opponents and lean on
preseason projections from past GNAC seasons. Hover any mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl">{opts}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
