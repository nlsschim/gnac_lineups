"""How do teams respond to runs? Within-game resilience from play-by-play.

1. Scoring moments. Every time a team is scored on, note how many points the opponent has scored since the
   team last scored ("unanswered points"), the score margin, and the time. A *run* is the moment unanswered
   points first reach the threshold (8 by default); later points of the same run are left out.
2. Response = the team's net points over the next 4 minutes of game time (only moments with at least that
   much regulation time left), minus what the teams' season ratings expect for that stretch. Ratings come from
   the rest of the season without this game (as in `momentum`), so the game's own result can't leak in.
3. League effect: a regression of the response on the run (and smaller 4-5 and 6-7 point spurts), the score
   margin, how the game has gone so far against expectation, the half, home court and timeouts. A run is
   partly a sign a team is having an off night (which its season rating can't know, and which lasts), so
   without the "so far" term even pure chance makes teams look worse after runs. Every team plays better when trailing (the leader eases off and
   changes lineups), so comparing after-run moments with moments at the *same margin and time* is what
   separates a response to the run from plain score effects. Standard errors are clustered by game.
4. Team effects: each team's response after runs minus its response at other moments (so a team that's just
   generally better than its rating in these windows doesn't count as resilient), pulled toward the league
   average by how much teams genuinely differ.
5. Is it a trait? The team measure is computed separately on odd and even games of each team-season, and on
   consecutive seasons of the same team. A real trait correlates between halves and carries from year to
   year; noise doesn't.
6. Timeouts after runs vs no timeout, with the caveat that coaches choose when to call them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .momentum import SeasonModel, _cluster_se, _phi, choose_lambda, finish_table

REG_END = 2400            # women's college: 4 x 10-minute quarters


def is_gnac_default(team):
    from .config import canonical_team
    return canonical_team(team) is not None


def _poss(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.44 * fta


# ------------------------------------------------------------------ data

EV_COLS = ["game", "date", "period", "clock", "elapsed", "team", "opp", "home", "kind", "made", "value", "reb", "pts"]


def load_events(root, seasons):
    parts = []
    for s in seasons:
        f = Path(root) / s / "events.csv"
        if not f.exists():
            continue
        ev = pd.read_csv(f, low_memory=False, usecols=lambda c: c in EV_COLS)
        ev["season"] = s
        parts.append(ev)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EV_COLS + ["season"])


def games_from_events(ev, is_gnac=is_gnac_default):
    """One row per team per game (momentum.finish_table form) from events: points and possessions."""
    e = ev[ev.team.notna() & ev.opp.notna()]
    sh = e.kind == "shot"
    c = pd.DataFrame({"season": e.season, "game": e.game, "team": e.team, "opponent": e.opp,
                      "home": np.where(e.home.astype(str).str.lower() == "true", 1.0, -1.0),
                      "pts": e.pts.fillna(0), "fga": sh, "fta": e.kind == "ft",
                      "oreb": (e.kind == "reb") & (e.reb == "off"), "tov": e.kind == "to"})
    g = c.groupby(["season", "game", "team", "opponent"]).agg(home=("home", "first"), pts=("pts", "sum"), fga=("fga", "sum"),
                                                              fta=("fta", "sum"), oreb=("oreb", "sum"), tov=("tov", "sum")).reset_index()
    g["poss"] = _poss(g.fga, g.oreb, g.tov, g.fta).clip(lower=1)
    opp = g.rename(columns={"team": "opponent", "opponent": "team", "pts": "pts_against", "poss": "poss_against"})
    m = g.merge(opp[["season", "game", "team", "pts_against", "poss_against"]], on=["season", "game", "team"])
    dates = pd.to_datetime(ev.drop_duplicates("game").set_index("game").date, errors="coerce", format="mixed")
    m["date"] = m.game.map(dates)
    m = m[m.groupby("game").team.transform("size") == 2]
    return finish_table(m[["season", "game", "date", "team", "opponent", "home", "pts", "pts_against", "poss",
                           "poss_against"]], is_gnac)


def expected_rates(games, lam, is_gnac=is_gnac_default):
    """Expected margin per minute for each (game, team), from that season's ratings fitted without the game."""
    out = {}
    for s, d in games.groupby("season"):
        m = SeasonModel(d, lam, is_gnac)
        for r in d.itertuples():
            c = m.coef_without([r.game])
            e100 = m.expected100(c, r.team, r.opponent, r.home)
            out[(r.game, r.team)] = e100 * r.poss_game / 100 / (REG_END / 60)
    return out


# ------------------------------------------------------------------ scoring moments

def scoring_moments(ev, rates, run=8, window=240):
    """One row per moment a team is scored on (with at least `window` seconds of regulation left)."""
    rows = []
    e = ev[ev.team.notna() & ev.opp.notna()].copy()
    e["order"] = np.arange(len(e))
    for gid, g in e.groupby("game", sort=False):
        teams = list(dict.fromkeys(g.team.tolist() + g.opp.tolist()))
        if len(teams) != 2 or (gid, teams[0]) not in rates or (gid, teams[1]) not in rates:
            continue
        g = g.sort_values(["elapsed", "order"])
        sc = g[g.pts.fillna(0) > 0]
        if sc.empty:
            continue
        # merge points by the same team at the same second (a basket and its and-one free throw) into one moment
        sc = sc.groupby(["elapsed", "team"], sort=False).agg(pts=("pts", "sum"), order=("order", "min")).reset_index()
        sc = sc.sort_values(["elapsed", "order"]).reset_index(drop=True)
        t = sc.elapsed.to_numpy(float)
        a = teams[0]
        net_a = np.cumsum(np.where(sc.team == a, sc.pts, -sc.pts))        # team a's margin after each moment
        home_team = g[g.home.astype(str).str.lower() == "true"].team
        home_team = home_team.iloc[0] if len(home_team) else None
        tos = g[g.kind == "timeout"][["elapsed", "team"]]
        season, date = g.season.iloc[0], g.date.iloc[0]
        unans = {teams[0]: 0.0, teams[1]: 0.0}       # points the opponent has scored since this team last scored
        for i in range(len(sc)):
            scorer = sc.team[i]
            victim = teams[1] if scorer == teams[0] else teams[0]
            unans[scorer] = 0.0
            prev = unans[victim]
            unans[victim] += sc.pts[i]
            ti = t[i]
            if ti + window > REG_END:
                continue
            k = unans[victim]
            if prev >= run:          # inside a run that already counted
                continue
            sign = 1.0 if victim == a else -1.0
            margin = sign * net_a[i]
            j = np.searchsorted(t, ti + window, side="right") - 1          # last moment inside the window
            net = sign * (net_a[j] - net_a[i])
            nxt = t[i + 1] if i + 1 < len(t) else np.inf
            to = tos[(tos.team == victim) & (tos.elapsed >= ti) & (tos.elapsed <= min(ti + 60, nxt))]
            rows.append(dict(season=season, game=gid, date=date, team=victim, opponent=scorer, elapsed=ti,
                             unanswered=k, run=float(k >= run), margin=margin, net=net,
                             expected=rates[(gid, victim)] * window / 60,
                             so_far=margin - rates[(gid, victim)] * ti / 60, home=float(victim == home_team),
                             second_half=float(ti >= REG_END / 2), timeout=float(len(to) > 0)))
    df = pd.DataFrame(rows)
    if len(df):
        df["response"] = df.net - df.expected
        df["spurt"] = np.select([df.run == 1, df.unanswered >= 6, df.unanswered >= 4],
                                [f"run ({run}+ unanswered)", "6-7 unanswered", "4-5 unanswered"], "0-3 unanswered")
    return df


# ------------------------------------------------------------------ league model

MARGIN_BINS = [(-99, -15, "down 15+"), (-14, -8, "down 8-14"), (-7, -3, "down 3-7"), (-2, 2, "within 2"),
               (3, 7, "up 3-7"), (8, 14, "up 8-14"), (15, 99, "up 15+")]


def margin_bin(m):
    for lo, hi, name in MARGIN_BINS:
        if lo <= m <= hi:
            return name
    return "within 2"


def design(df, run=8):
    X = pd.DataFrame({"intercept": np.ones(len(df))}, index=df.index)
    X[f"run ({run}+ unanswered)"] = df.run
    X["6-7 unanswered"] = ((df.unanswered >= 6) & (df.run == 0)).astype(float)
    X["4-5 unanswered"] = ((df.unanswered >= 4) & (df.unanswered < 6) & (df.run == 0)).astype(float)
    X["timeout after a run"] = df.run * df.timeout
    X["timeout, no run"] = (1 - df.run) * df.timeout
    mb = df.margin.map(margin_bin)
    for _, _, name in MARGIN_BINS:
        if name != "within 2":
            X[f"margin: {name}"] = (mb == name).astype(float)
    # how the game has gone so far vs expectation: a run is partly a sign the team is having an off night,
    # which the season ratings can't know and which carries into the next minutes; this takes that out
    X["game so far vs expected (per 10 pts)"] = df.so_far.clip(-40, 40) / 10
    X["second half"] = df.second_half
    X["home"] = df.home
    return X


def clustered_ols(X, y, cluster):
    Xm = X.to_numpy(float)
    y = np.asarray(y, float)
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    beta = XtX_inv @ Xm.T @ y
    resid = y - Xm @ beta
    cl = np.asarray(cluster)
    S = pd.DataFrame(Xm * resid[:, None]).groupby(cl).sum().to_numpy()
    G = len(S)
    adj = G / max(G - 1, 1) * (len(y) - 1) / max(len(y) - Xm.shape[1], 1)
    se = np.sqrt(np.diag(XtX_inv @ (S.T @ S) @ XtX_inv) * adj)
    out = pd.DataFrame({"term": X.columns, "effect": beta, "se": se, "n": (X != 0).sum().to_numpy()})
    out["lo90"] = out.effect - 1.645 * out.se
    out["hi90"] = out.effect + 1.645 * out.se
    out["p"] = [2 * (1 - _phi(abs(e / s))) if s > 0 else np.nan for e, s in zip(out.effect, out.se)]
    return out, beta, resid


def league_model(df, run=8):
    X = design(df, run)
    keep = X.columns[(X != 0).sum() >= 15]
    X = X[keep]
    tab, beta, resid = clustered_ols(X, df.response, df.game)
    return tab[tab.term != "intercept"].reset_index(drop=True), resid


def spurt_table(df, resid):
    """Average response by size of the opponent's spurt: raw, and after the margin/time/home adjustment
    (residual from the league model with the spurt terms put back)."""
    rows = []
    for name in ["0-3 unanswered", "4-5 unanswered", "6-7 unanswered"] + sorted(set(df.spurt) - {"0-3 unanswered", "4-5 unanswered", "6-7 unanswered"}):
        m = (df.spurt == name).to_numpy()
        if m.sum() < 15:
            continue
        rows.append(dict(spurt=name, moments=int(m.sum()), response=float(df.response[m].mean()),
                         se=_cluster_se(df.response[m], df.game[m]), win_net=float(df.net[m].mean()),
                         expected=float(df.expected[m].mean())))
    t = pd.DataFrame(rows)
    if len(t):
        t["lo90"] = t.response - 1.645 * t.se
        t["hi90"] = t.response + 1.645 * t.se
    return t


# ------------------------------------------------------------------ teams

def _team_measure(d):
    """Run response minus other-moment response, with a game-clustered standard error."""
    r, o = d[d.run == 1], d[(d.run == 0) & (d.unanswered < 4)]
    if len(r) < 3 or len(o) < 10:
        return None
    se_r, se_o = _cluster_se(r.adj, r.game), _cluster_se(o.adj, o.game)
    if not (se_r == se_r and se_r > 0):
        se_r = float(r.adj.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else np.nan
    return dict(after_runs=float(r.adj.mean()), other=float(o.adj.mean()), raw=float(r.adj.mean() - o.adj.mean()),
                se=float(np.sqrt(se_r ** 2 + se_o ** 2)), runs=len(r), games=d.game.nunique())


def shrink(t, col="raw"):
    """Empirical Bayes: pull each estimate toward the precision-weighted mean by how much they truly differ."""
    t = t.copy()
    w = 1 / t.se ** 2
    mu = float(np.sum(w * t[col]) / np.sum(w))
    tau2 = max(float(np.var(t[col], ddof=1) - np.mean(t.se ** 2)), 0.0) if len(t) > 1 else 0.0
    if tau2 > 0:
        t["shrunk"] = mu + tau2 / (tau2 + t.se ** 2) * (t[col] - mu)
        t["shrunk_se"] = np.sqrt(1 / (1 / tau2 + 1 / t.se ** 2))
    else:
        t["shrunk"] = mu
        t["shrunk_se"] = float(np.sqrt(1 / np.sum(w)))
    t["lo90"] = t.shrunk - 1.645 * t.shrunk_se
    t["hi90"] = t.shrunk + 1.645 * t.shrunk_se
    return t.sort_values("shrunk", ascending=False).reset_index(drop=True), float(np.sqrt(tau2))


def team_table(df, is_gnac=is_gnac_default):
    rows = []
    for t, d in df[df.team.map(is_gnac)].groupby("team"):
        m = _team_measure(d)
        if m:
            rows.append(dict(team=t, **m))
    if not rows:
        return pd.DataFrame(), np.nan
    return shrink(pd.DataFrame(rows))


def _corr(x, y, n_eff=None):
    """Pearson r with a Fisher-z 90% range; n_eff < n when pairs share team-seasons."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    ne = n if n_eff is None else n_eff
    if n < 5 or x.std() == 0 or y.std() == 0:
        return dict(r=np.nan, n=n, lo90=np.nan, hi90=np.nan, p=np.nan)
    r = float(np.corrcoef(x, y)[0, 1])
    z, s = np.arctanh(np.clip(r, -0.999, 0.999)), 1 / np.sqrt(max(ne - 3, 1))
    return dict(r=r, n=n, lo90=float(np.tanh(z - 1.645 * s)), hi90=float(np.tanh(z + 1.645 * s)),
                p=float(2 * (1 - _phi(abs(z) / s))))


def repeatability(df, is_gnac=is_gnac_default):
    """Does the team measure repeat? (a) odd vs even games within each team-season (with the Spearman-Brown
    step-up to a full season), (b) one season vs the next for the same team."""
    halves, full = [], {}
    d0 = df[df.team.map(is_gnac)]
    for (s, t), d in d0.groupby(["season", "team"]):
        order = {g: i for i, g in enumerate(d.sort_values("elapsed").drop_duplicates("game").sort_values("date").game)}
        par = d.game.map(order) % 2
        a, b = _team_measure(d[par == 0]), _team_measure(d[par == 1])
        if a and b:
            halves.append((a["raw"], b["raw"]))
        f = _team_measure(d)
        if f:
            full[(s, t)] = f["raw"]
    out = {}
    h = np.array(halves) if halves else np.zeros((0, 2))
    out["split_half"] = _corr(h[:, 0], h[:, 1]) if len(h) else _corr([], [])
    r = out["split_half"]["r"]
    out["split_half"]["full_season"] = 2 * r / (1 + r) if r == r and r > -1 else np.nan
    seasons = sorted({s for s, _ in full})
    nxt = {s: seasons[i + 1] for i, s in enumerate(seasons[:-1])}
    pairs = [(v, full[(nxt[s], t)]) for (s, t), v in full.items() if s in nxt and (nxt[s], t) in full]
    p = np.array(pairs) if pairs else np.zeros((0, 2))
    # a middle season appears in two pairs, so the pairs aren't independent: count them as 2/3 as many
    out["year_to_year"] = _corr(p[:, 0], p[:, 1], n_eff=2 * len(p) / 3) if len(p) else _corr([], [])
    return out


def timeout_table(df):
    """After runs: response with a timeout within a minute (before the next score) vs without."""
    r = df[df.run == 1]
    rows = []
    for name, m in (("timeout within a minute", r.timeout == 1), ("no timeout", r.timeout == 0)):
        d = r[m]
        if len(d) >= 10:
            rows.append(dict(after_run=name, moments=len(d), response=float(d.adj.mean()), se=_cluster_se(d.adj, d.game)))
    t = pd.DataFrame(rows)
    if len(t):
        t["lo90"] = t.response - 1.645 * t.se
        t["hi90"] = t.response + 1.645 * t.se
    return t


# ------------------------------------------------------------------ everything

def runs_analysis(ev, is_gnac=is_gnac_default, run=8, window=240, lam=None, conference_only=True, log=print):
    games = games_from_events(ev, is_gnac)
    if lam is None:
        log("  choosing how much to trust each season's games for team ratings...")
        lam = choose_lambda(games, is_gnac=is_gnac)
    log(f"  expected margins per minute (penalty {lam:g} possessions), leaving out each game...")
    rates = expected_rates(games, lam, is_gnac)
    e = ev
    if conference_only:
        e = ev[ev.team.map(is_gnac).fillna(False).astype(bool) & ev.opp.map(is_gnac).fillna(False).astype(bool)]
    log(f"  scoring moments and the next {window // 60} minutes after each...")
    df = scoring_moments(e, rates, run=run, window=window)
    df = df[df.team.map(is_gnac)].reset_index(drop=True)
    if df.empty or df.run.sum() < 15:
        raise ValueError("not enough runs in these games")
    tab, resid = league_model(df, run)
    # adjusted response: the residual with the run/spurt/timeout terms put back (margin, half, home removed)
    X = design(df, run)
    eff = tab.set_index("term").effect
    keep_terms = [c for c in X.columns if c in eff.index and not (c.startswith("margin:") or c.startswith("game so far")
                                                                    or c in ("second half", "home"))]
    df["adj"] = resid + (X[keep_terms] * eff[keep_terms]).sum(axis=1).to_numpy() if keep_terms else resid
    teams, tau = team_table(df, is_gnac)
    rep = repeatability(df, is_gnac)
    st = spurt_table(df, resid)
    return dict(lam=lam, run=run, window=window, moments=df, league=tab, spurts=st, teams=teams, team_tau=tau,
                repeat=rep, timeouts=timeout_table(df), conference_only=conference_only,
                sd=float(df.response.std()), n_games=int(df.game.nunique()), n_runs=int(df.run.sum()))