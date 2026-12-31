"""Possession chains: how a possession starts, and whether the last one matters.

A game is a chain of possessions. Each possession's *state* is how it started:
    after the opponent scored · after a defensive rebound · after a steal · after a dead-ball turnover ·
    start of a period
plus whether a timeout came just before it (called by the offense, the defense, or neither/unknown).

1. Possessions from play-by-play: a possession is a stretch of offensive actions (shots, free throws,
   turnovers, offensive rebounds) by one team; it ends when the other team takes over (their defensive
   rebound or their next offensive action) or the period ends. Points = everything scored in it. The last
   2 minutes of regulation and overtime are left out (fouling changes the game).
2. League table: points per 100 possessions by how the possession started.
3. Teams: each possession is measured against the league average for possessions that started the same
   way; then each team against its own average (so team strength, schedule and its mix of starts cancel)
   and against the league's same gap, then pulled toward the league average by how much teams genuinely differ:
     offense after a steal, after a defensive rebound, after an opponent score, after its own timeout;
     defense right after scoring (does the team concede more than usual on the possession after it scores?).
   Each measure is also split into odd and even games of each team-season: a real trait repeats.
4. Memory (the Markov question): once you know how a possession started, does the team's own previous
   possession (scored or not) still predict this one? Games differ (hot shooting nights, injuries), which
   makes possessions in the same game alike without any sequence effect, so the answer is compared with the
   same data shuffled: possessions of the same team, game and start type swap outcomes at random, which keeps
   every game's level and start mix but breaks the order.
"""

import numpy as np
import pandas as pd

from .momentum import _cluster_se, _phi
from .runs import _corr, shrink

REG_END = 2400
CRUNCH = 120              # seconds at the end of regulation left out

STARTS = ["after opponent score", "after defensive rebound", "after a steal", "after dead-ball turnover",
          "start of period"]


def is_gnac_default(team):
    from .config import canonical_team
    return canonical_team(team) is not None


def _truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


# ------------------------------------------------------------------ possessions

def build_possessions(ev):
    """One row per possession: season, game, date, period, start time, offense, defense, home, points, how it
    started, how it ended, and any timeout just before (or during) it."""
    e = ev[ev.team.notna() | (ev.kind == "timeout")].copy()      # media timeouts have no team
    e["order"] = np.arange(len(e))
    e["made"] = _truthy(e.made)
    e["is_home"] = _truthy(e.home)
    rows = []
    for gid, g in e.groupby("game", sort=False):
        g = g.sort_values(["period", "elapsed", "order"])
        teams = list(dict.fromkeys(g.team.dropna().tolist() + g.opp.dropna().tolist()))
        if len(teams) != 2:
            continue
        other = {teams[0]: teams[1], teams[1]: teams[0]}
        home_team = g[g.is_home].team
        home_team = home_team.iloc[0] if len(home_team) else None
        steals = set(zip(g[g.kind == "stl"].team, g[g.kind == "stl"].elapsed.round(0)))
        season, date = g.season.iloc[0], g.date.iloc[0]
        cur = None
        pending_to = None
        for per, gp in g.groupby("period", sort=True):
            cur = None
            last_end = None
            pending_to = None
            for r in gp.itertuples():
                k = r.kind
                if k == "timeout":
                    pending_to = r.team if r.team in other else "unknown"
                    continue
                if k in ("shot", "ft", "to") or (k == "reb" and r.reb == "off"):
                    owner = r.team
                elif k == "reb" and r.reb == "def":
                    owner = r.team
                else:
                    continue
                if owner not in other:
                    continue
                if cur is None or owner != cur["offense"]:
                    if cur is not None:
                        last_end = cur["end"]
                        rows.append(cur)
                    start = "start of period" if cur is None else {"score": "after opponent score", "miss": "after defensive rebound",
                                                                    "steal": "after a steal", "turnover": "after dead-ball turnover",
                                                                    "other": "after defensive rebound"}[last_end]
                    cur = dict(season=season, game=gid, date=date, period=per, start_time=float(r.elapsed), offense=owner,
                               defense=other[owner], home=float(owner == home_team), points=0.0, start=start, end="other",
                               timeout=pending_to or "")
                    pending_to = None
                elif pending_to is not None:
                    cur["timeout"] = cur["timeout"] or pending_to     # timeout during the possession (e.g. after an offensive rebound)
                    pending_to = None
                if k in ("shot", "ft"):
                    if r.made:
                        cur["points"] += 0.0 if r.pts != r.pts else float(r.pts or 0)
                        cur["end"] = "score"
                    elif k == "shot" or cur["end"] != "score":
                        cur["end"] = "miss"
                elif k == "to":
                    cur["end"] = "steal" if (other[owner], round(float(r.elapsed))) in steals or \
                        (other[owner], round(float(r.elapsed)) - 1) in steals or (other[owner], round(float(r.elapsed)) + 1) in steals else "turnover"
            if cur is not None:
                rows.append(cur)
                cur = None
    p = pd.DataFrame(rows)
    if p.empty:
        return p
    p["timeout_by"] = np.select([p.timeout == p.offense, p.timeout == p.defense, p.timeout == "unknown"],
                                ["offense", "defense", "unknown"], "none")
    p = p.drop(columns="timeout")
    p["crunch"] = (p.period > 4) | ((p.period == 4) & (p.start_time >= REG_END - CRUNCH))
    p["seq"] = p.groupby(["game", "offense"]).cumcount()
    return p


# ------------------------------------------------------------------ league and teams

def league_table(p):
    rows = []
    base = float(p.points.mean())
    for name, m in [(s, p.start == s) for s in STARTS] + [("after own timeout", p.timeout_by == "offense"),
                                                          ("after opponent's timeout", p.timeout_by == "defense"),
                                                          ("all possessions", p.points.notna())]:
        d = p[m]
        if len(d) < 15:
            continue
        rows.append(dict(start=name, possessions=len(d), share=100 * len(d) / len(p), per100=100 * float(d.points.mean()),
                         se=100 * _cluster_se(d.points, d.game), vs_all=100 * (float(d.points.mean()) - base)))
    t = pd.DataFrame(rows)
    t["lo90"] = t.per100 - 1.645 * t.se
    t["hi90"] = t.per100 + 1.645 * t.se
    return t


MEASURES = {
    # name: (side, mask) - side "offense": the team's offense; "defense": the team's defense
    "offense after a steal": ("offense", lambda p: p.start == "after a steal"),
    "offense after a defensive rebound": ("offense", lambda p: p.start == "after defensive rebound"),
    "offense after an opponent score": ("offense", lambda p: p.start == "after opponent score"),
    "offense after its own timeout": ("offense", lambda p: p.timeout_by == "offense"),
    "defense right after scoring": ("defense", lambda p: p.start == "after opponent score"),
}


def add_residuals(p):
    """Points minus the league average for possessions that started the same way. Comparing a team with
    itself on these residuals takes out its start mix (a good defense gives its offense more possessions after
    defensive rebounds, which would otherwise shift its average)."""
    p = p.copy()
    p["resid"] = p.points - p.groupby("start").points.transform("mean")
    return p


def _gap(d, m, min_n=10):
    """Mean residual (per 100) in the masked possessions minus all of this team's possessions (same side)."""
    a = d[m]
    if len(a) < min_n:
        return None
    return 100 * (float(a.resid.mean()) - float(d.resid.mean())), 100 * _cluster_se(a.resid, a.game), len(a)


def team_measures(p, is_gnac=is_gnac_default, min_n=10):
    """For each measure: per team (all seasons), the gap vs its own average minus the league's gap, shrunk."""
    out, taus = {}, {}
    for name, (side, mask) in MEASURES.items():
        lg = _gap(p, mask(p), min_n=1)
        rows = []
        for t, d in p[p[side].map(is_gnac)].groupby(side):
            g = _gap(d, mask(d), min_n)
            if g:
                rows.append(dict(team=t, gap=g[0], league_gap=lg[0], raw=g[0] - lg[0], se=g[1], n=g[2]))
        if len(rows) >= 2:
            t, tau = shrink(pd.DataFrame(rows))
            out[name], taus[name] = t, tau
    return out, taus


def measure_repeatability(p, is_gnac=is_gnac_default, min_n=15):
    """Odd vs even games of each team-season, for each measure."""
    res = {}
    for name, (side, mask) in MEASURES.items():
        pairs = []
        for (s, t), d in p[p[side].map(is_gnac)].groupby(["season", side]):
            order = {g: i for i, g in enumerate(d.drop_duplicates("game").sort_values(["date", "game"]).game)}
            par = d.game.map(order) % 2
            a, b = _gap(d[par == 0], mask(d[par == 0]), min_n), _gap(d[par == 1], mask(d[par == 1]), min_n)
            if a and b:
                pairs.append((a[0], b[0]))
        h = np.array(pairs) if pairs else np.zeros((0, 2))
        c = _corr(h[:, 0], h[:, 1]) if len(h) else _corr([], [])
        r = c["r"]
        c["full_season"] = 2 * r / (1 + r) if r == r and r > -1 else np.nan
        res[name] = c
    return res


# ------------------------------------------------------------------ memory

def _memory_design(p, pts):
    """Regressors: own previous possession scored, own previous two both scored, start type, timeout, home."""
    key = p.game.astype(str) + "|" + p.offense.astype(str)
    scored = (pts > 0).astype(float)
    s = pd.Series(scored, index=p.index)
    prev1 = s.groupby(key).shift(1)
    prev2 = s.groupby(key).shift(2)
    X = pd.DataFrame({"intercept": 1.0, "scored on own previous possession": prev1,
                      "scored on both of the previous two": prev1 * prev2}, index=p.index)
    for st in STARTS[1:]:
        X[st] = (p.start == st).astype(float)
    X["after own timeout"] = (p.timeout_by == "offense").astype(float)
    X["home"] = p.home
    ok = X.notna().all(axis=1).to_numpy()
    return X, ok


def _ols(X, y):
    Xm = X.to_numpy(float)
    return np.linalg.lstsq(Xm, y, rcond=None)[0]


def memory_test(p, n_shuffles=100, seed=0):
    """Observed coefficients of the previous-possession terms vs the same regression on shuffled data."""
    rng = np.random.default_rng(seed)
    p = p.sort_values(["game", "offense", "seq"]).reset_index(drop=True)
    pts = p.points.to_numpy(float)
    X, ok = _memory_design(p, pts)
    terms = ["scored on own previous possession", "scored on both of the previous two"]
    idx = [list(X.columns).index(t) for t in terms]
    b = _ols(X[ok], pts[ok])
    obs = b[idx]
    # clustered (game) se of the observed fit, as a floor for the uncertainty
    Xm = X[ok].to_numpy(float)
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    resid = pts[ok] - Xm @ b
    S = pd.DataFrame(Xm * resid[:, None]).groupby(p.game[ok].to_numpy()).sum().to_numpy()
    data_se = np.sqrt(np.diag(XtX_inv @ (S.T @ S) @ XtX_inv))[idx]
    grp = p.groupby(["game", "offense", "start", "timeout_by"]).ngroup().to_numpy()
    order0 = np.argsort(grp, kind="stable")
    sims = []
    for _ in range(n_shuffles):
        key = grp * 1.0 + rng.random(len(grp))
        perm_sorted = np.argsort(key, kind="stable")          # positions grouped, random within group
        new = np.empty_like(pts)
        new[order0] = pts[perm_sorted]                        # each group's outcomes reassigned at random within it
        Xs, oks = _memory_design(p, new)
        sims.append(_ols(Xs[oks], new[oks])[idx])
    sims = np.array(sims)
    out = []
    for i, t in enumerate(terms):
        chance, csd = float(sims[:, i].mean()), float(sims[:, i].std())
        se = max(csd, float(data_se[i]))
        eff = float(obs[i] - chance)
        out.append(dict(term=t, observed=100 * obs[i], chance=100 * chance, effect=100 * eff, se=100 * se,
                        lo90=100 * (eff - 1.645 * se), hi90=100 * (eff + 1.645 * se),
                        p=float(2 * (1 - _phi(abs(eff / se)))) if se > 0 else np.nan))
    return pd.DataFrame(out), int(ok.sum())


# ------------------------------------------------------------------ everything

def possession_analysis(ev, is_gnac=is_gnac_default, conference_only=True, n_shuffles=100, log=print, seed=0):
    log("  building possessions from the play-by-play...")
    p = build_possessions(ev)
    if p.empty:
        raise ValueError("no possessions found")
    if conference_only:
        p = p[p.offense.map(is_gnac) & p.defense.map(is_gnac)]
    p = add_residuals(p[~p.crunch].reset_index(drop=True))
    log(f"  {len(p)} possessions in {p.game.nunique()} games; league and team tables...")
    teams, taus = team_measures(p, is_gnac)
    log(f"  does the previous possession matter? ({n_shuffles} shuffled copies for comparison)...")
    mem, n_mem = memory_test(p, n_shuffles=n_shuffles, seed=seed)
    return dict(possessions=p, league=league_table(p), teams=teams, taus=taus, repeat=measure_repeatability(p, is_gnac),
                memory=mem, n_memory=n_mem, n_games=int(p.game.nunique()), conference_only=conference_only,
                n_shuffles=n_shuffles, ppp=100 * float(p.points.mean()))