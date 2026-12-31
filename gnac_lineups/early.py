"""Early-season trends, usable before conference play starts.

Every game so far is non-conference, so raw numbers mostly say who each team has played. Everything here
adjusts for that, and leans on the preseason projections where this season's evidence is still thin.

Team strength
  Offense and defense ratings for every team in the data (points per 100 possessions vs an average GNAC
  team). GNAC teams are pulled toward their preseason projection (players' projections weighted by
  expected floor time). Non-conference opponents share a group level that the model estimates (how
  strong the average opponent has been) plus an individual deviation pulled toward it. League scoring
  level and home-court edge are fixed at their values from past seasons, so a few games can't move them.
  How strongly the projection pulls is set from past seasons: the spread between projected and actual
  team ratings, relative to game-to-game noise.

Player breakouts
  The in-season player ratings (projection + games so far, see projections.py) compared with each
  player's projection. Opponents' players start at their team's estimate from the team model, so
  playing a weak schedule doesn't make a player look like a breakout.

Role changes
  Share of team possessions on the floor, usage, shot mix and per-100 production this season vs last.

Style changes
  Team style (pace, shot mix, rebounding, rotation...) this season vs last season, with a bootstrap
  standard error over games (is the change bigger than early-season noise?) and the typical size of a
  year-to-year change in past seasons (is it big?). Style is measured in neutral game states where
  available, which limits blowout effects, but non-conference opponents still differ from GNAC ones.

Weekly trajectories
  Team and player ratings recomputed with games through each Sunday.
"""

from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .config import canonical_team
from .players import offense_rows, player_rates
from .projections import DEFAULT_K, _name_key, prev_season, rate_upto


def is_gnac_default(team):
    return canonical_team(team) is not None


def _phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ------------------------------------------------------------------ team projections

def newcomer_share(hist):
    """Median share of floor time (0-1) in a player's first GNAC season: the expected share for a newcomer."""
    vals = []
    seasons = sorted(hist.season.unique())
    for s in seasons:
        p = prev_season(s)
        if p not in seasons:
            continue
        prev = hist[hist.season == p]
        keys, names = set(prev.player_key), set(prev.player_key.map(_name_key))
        cur = hist[hist.season == s]
        new = cur[~cur.player_key.isin(keys) & ~cur.player_key.map(_name_key).isin(names)]
        vals += list(new.floor_share)
    return float(np.median(vals)) if vals else 0.25


def team_projection(proj, prev_hist, w0, is_gnac=is_gnac_default):
    """Team offense/defense projections: players' projections weighted by expected floor share (last
    season's share for returning players and transfers, the typical newcomer share otherwise), scaled
    so each team's shares add up to 5 players on the floor."""
    prev = prev_hist.drop_duplicates("player_key").set_index("player_key").floor_share
    nk = prev_hist.assign(nk=prev_hist.player_key.map(_name_key))
    by_name = nk.groupby("nk").floor_share.agg(["first", "size"])
    by_name = by_name[by_name["size"] == 1]["first"]
    p = proj[proj.team.map(is_gnac)].copy()
    if p.empty:
        return pd.DataFrame(columns=["team", "proj_o", "proj_d", "proj_net", "players"]).set_index("team")

    def share(r):
        if r.kind == "returning" and r.player_key in prev.index:
            return float(prev[r.player_key])
        if r.kind == "transfer" and _name_key(r.player_key) in by_name.index:
            return float(by_name[_name_key(r.player_key)])
        return w0

    p["w"] = [share(r) for r in p.itertuples()]
    p["w"] = 5 * p.w / p.groupby("team").w.transform("sum")
    g = p.groupby("team")
    out = pd.DataFrame({"proj_o": g.apply(lambda d: (d.w * d.proj_o).sum(), include_groups=False),
                        "proj_d": g.apply(lambda d: (d.w * d.proj_d).sum(), include_groups=False),
                        "players": g.size()})
    out["proj_net"] = out.proj_o + out.proj_d
    return out


# ------------------------------------------------------------------ team model

def team_game_rows(rows):
    """One row per game per team on offense: points, possessions, home (+1 home, -1 away)."""
    g = rows.groupby(["game", "team", "opponent"], sort=False).agg(
        pts=("pts", "sum"), poss=("poss", "sum"), home=("home", "first")).reset_index()
    return g[g.poss > 0].reset_index(drop=True)


def team_model(games, prior, mu, home, lam_team, lam_opp, noise_var, is_gnac=is_gnac_default, lam_group=5.0):
    """Ridge fit of y = 100*pts/poss = mu + home*side + off_rating(offense) - def_rating(defense).

    prior: {GNAC team: (o, d)}. GNAC teams are pulled toward their prior with strength lam_team
    (possessions); other teams toward a shared non-GNAC level (estimated, lightly penalized) with lam_opp.
    Returns (table per team, info) with o, d, net (= o + d: points per 100 better than an average GNAC
    team) and their standard errors."""
    teams = sorted(set(games.team) | set(games.opponent) | set(prior))
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    gn = np.array([is_gnac(t) for t in teams])
    k = 2 * n + 2
    m = len(games)
    X = np.zeros((m, k))
    r = np.arange(m)
    oi = games.team.map(idx).to_numpy()
    di = games.opponent.map(idx).to_numpy()
    X[r, oi] = 1.0
    X[r, n + di] = -1.0
    X[r, 2 * n] = (~gn[oi]).astype(float)
    X[r, 2 * n + 1] = -(~gn[di]).astype(float)
    y = 100 * games.pts.to_numpy(float) / games.poss.to_numpy(float) - mu - home * games.home.to_numpy(float)
    w = games.poss.to_numpy(float)
    pen = np.empty(k)
    b0 = np.zeros(k)
    for t, i in idx.items():
        if gn[i]:
            pen[i] = pen[n + i] = lam_team
            b0[i], b0[n + i] = prior.get(t, (0.0, 0.0))
        else:
            pen[i] = pen[n + i] = lam_opp
    pen[2 * n:] = lam_group
    A = X.T @ (X * w[:, None]) + np.diag(pen)
    b = np.linalg.solve(A, X.T @ (w * y) + pen * b0)
    cov = noise_var * np.linalg.inv(A)
    resid = y - X @ b
    # a non-GNAC team's rating is the group level plus its own deviation
    L = np.zeros((2 * n, k))
    for i in range(n):
        L[i, i] = L[n + i, n + i] = 1.0
        if not gn[i]:
            L[i, 2 * n] = L[n + i, 2 * n + 1] = 1.0
    est = L @ b
    C = L @ cov @ L.T
    se_o = np.sqrt(np.diag(C)[:n])
    se_d = np.sqrt(np.diag(C)[n:])
    se_net = np.sqrt(np.diag(C)[:n] + np.diag(C)[n:] + 2 * np.diag(C[:n, n:]))
    out = pd.DataFrame({"team": teams, "gnac": gn, "o": est[:n], "d": est[n:], "se_o": se_o, "se_d": se_d,
                        "se_net": se_net})
    out["net"] = out.o + out.d
    played = pd.concat([games[["team", "poss"]], games[["opponent", "poss"]].rename(columns={"opponent": "team"})])
    out["games"] = out.team.map(games.drop_duplicates(["game", "team"]).team.value_counts()).fillna(0).astype(int)
    out["possessions"] = out.team.map(played.groupby("team").poss.sum() / 2).fillna(0.0)
    # raw (unadjusted) net rating and strength of schedule (average opponent net, possession-weighted)
    pts_for = games.groupby("team").pts.sum()
    pts_against = games.groupby("opponent").pts.sum()
    poss_off = games.groupby("team").poss.sum()
    poss_def = games.groupby("opponent").poss.sum()
    out["raw_net"] = out.team.map(100 * pts_for / poss_off - 100 * pts_against / poss_def)
    net = out.set_index("team").net
    sos = games.assign(opp_net=games.opponent.map(net)).groupby("team").apply(
        lambda d: np.average(d.opp_net, weights=d.poss), include_groups=False)
    out["sos"] = out.team.map(sos)
    info = dict(group_o=float(b[2 * n]), group_d=float(b[2 * n + 1]),
                group_net=float(b[2 * n] + b[2 * n + 1]),
                group_se=float(np.sqrt(cov[2 * n, 2 * n] + cov[2 * n + 1, 2 * n + 1] + 2 * cov[2 * n, 2 * n + 1])),
                resid_var=float(np.sum(w * resid ** 2) / max(m, 1)))
    return out, info


def calibrate_team_prior(ctx, is_gnac=is_gnac_default, log=print):
    """How hard to pull GNAC teams toward their projection (cached: it depends only on past seasons)."""
    from .cache import cached
    fh = ctx["fh"]
    gid = f"{getattr(is_gnac, '__module__', '')}.{getattr(is_gnac, '__qualname__', '')}"
    out = cached(ctx["root"], "teamprior", fh["train"], (gid,), lambda: _calibrate_team_prior(ctx, is_gnac),
                 log=lambda *a: None)
    log(f"  team prior: projections missed by ~{out['tau']:.1f} per 100 per side in past seasons -> worth "
        f"{out['lam_team']:.0f} possessions (about {out['lam_team'] / 70:.1f} games)")
    return out


def _calibrate_team_prior(ctx, is_gnac=is_gnac_default):
    """How hard to pull GNAC teams toward their projection, learned from past seasons.

    For each past season with a season before it: project each team from the earlier season (as for
    this season), rate it on the full season, and compare. tau^2 = spread of (actual - projected) per side,
    after removing the season-wide shift and the sampling noise of a full-season rating. Game-to-game
    noise comes from the same fits. lam_team = noise / tau^2 (in possessions)."""
    fh = ctx["fh"]
    hist, pm = fh["hist"], fh["pm"]
    home = fh["base_info"]["home_raw"]
    # scoring level of an average GNAC team (points per 100) in the last two seasons
    recent = [team_game_rows(offense_rows(pd.read_csv(ctx["root"] / s / "segments.csv"))) for s in fh["train"][-2:]]
    recent = pd.concat(recent)
    recent = recent[recent.team.map(is_gnac) & recent.opponent.map(is_gnac)]
    mu = float(100 * recent.pts.sum() / recent.poss.sum()) if len(recent) else 95.0
    w0 = newcomer_share(hist)
    errs, noise, spread = [], [], []
    for s in fh["train"]:
        p = prev_season(s)
        if p not in fh["train"]:
            continue
        cur = hist[hist.season == s]
        players = cur[["player_key", "team"]].drop_duplicates("player_key")
        proj = pm.project(hist[hist.season == p], players, None, hist=hist)
        tp = team_projection(proj, hist[hist.season == p], w0, is_gnac)
        games = team_game_rows(offense_rows(pd.read_csv(ctx["root"] / s / "segments.csv")))
        tab, info = team_model(games, {}, mu, home, lam_team=1.0, lam_opp=1.0, noise_var=1.0, is_gnac=is_gnac)
        noise.append(info["resid_var"])
        tab = tab[tab.gnac].set_index("team").join(tp, how="inner")
        if len(tab) < 4:
            continue
        for side in ("o", "d"):
            e = tab[side] - tab[f"proj_{side}"]
            errs.append(dict(season=s, side=side, var=float(((e - e.mean()) ** 2).mean()),
                             sampling=float(np.mean(info["resid_var"] / tab.possessions.clip(lower=1)))))
            spread.append(float(tab[side].std()))
    noise_var = float(np.median(noise)) if noise else 9000.0
    if errs:
        e = pd.DataFrame(errs)
        tau2 = max(float((e["var"] - e.sampling).mean()), 1.0)
    else:
        tau2 = 16.0
    side_sd = float(np.median(spread)) if spread else 5.0
    tau_opp2 = max(1.5 * side_sd, 4.0) ** 2
    out = dict(noise_var=noise_var, tau=float(np.sqrt(tau2)), lam_team=noise_var / tau2,
               lam_opp=noise_var / tau_opp2, tau_opp=float(np.sqrt(tau_opp2)), w0=w0, mu=mu, home=home,
               seasons_used=sorted({x["season"] for x in errs}))
    return out


# ------------------------------------------------------------------ players

def player_roles(rows, box, is_gnac=is_gnac_default):
    """Per player: share of team possessions on the floor, usage and production per 100 possessions."""
    if rows is None or box is None or not len(rows):
        return pd.DataFrame()
    r = player_rates(box, rows, shrink_poss=0.0)
    r = r[r.off_poss > 0].copy()
    r["team"] = r.index.map(lambda k: k.split("|")[0])
    team_poss = rows.groupby("team").poss.sum()
    g = box[box.game.isin(set(rows.game))]
    games = g.groupby("player_key").game.nunique()
    out = pd.DataFrame({
        "team": r.team,
        "games": games.reindex(r.index).fillna(0).astype(int),
        "floor_pct": 100 * r.off_poss / r.team.map(team_poss),
        "usage": r.fga + 0.44 * r.fta + r.tov,
        "pts100": r.pts,
        "three_share": 100 * r.fg3a / r.fga.where(r.fga > 0),
        "ast100": r.ast,
        "reb100": r.oreb + r.dreb,
        "stocks100": r.stl + r.blk,
        "poss": r.off_poss,
    })
    out.index.name = "player_key"
    return out[out.team.map(is_gnac)].reset_index()


def role_changes(cur_roles, prev_roles, min_poss=100):
    """This season vs last for players with a GNAC record last season (same team, or a unique name match
    on another GNAC team: a transfer)."""
    if cur_roles.empty or prev_roles.empty:
        return pd.DataFrame()
    prev = prev_roles.set_index("player_key")
    names = prev_roles.assign(nk=prev_roles.player_key.map(_name_key))
    uniq = names.groupby("nk").filter(lambda d: len(d) == 1).set_index("nk")
    rows = []
    for r in cur_roles[cur_roles.poss >= min_poss].itertuples():
        if r.player_key in prev.index:
            q, how = prev.loc[r.player_key], "same team"
        elif _name_key(r.player_key) in uniq.index and uniq.loc[_name_key(r.player_key)].team != r.team:
            q, how = uniq.loc[_name_key(r.player_key)], f"from {uniq.loc[_name_key(r.player_key)].team}"
        else:
            continue
        d = dict(player_key=r.player_key, team=r.team, last_season=how, poss=r.poss)
        for c in ("floor_pct", "usage", "pts100", "three_share", "ast100", "reb100", "stocks100"):
            d[c], d[c + "_prev"] = getattr(r, c), q[c]
            d[c + "_chg"] = getattr(r, c) - q[c]
        rows.append(d)
    return pd.DataFrame(rows)


def breakouts(cur, is_gnac=is_gnac_default, min_poss=100):
    """Current rating vs preseason projection for GNAC players with min_poss possessions."""
    d = cur[cur.team.map(is_gnac) & (cur.possessions >= min_poss)].copy()
    d["vs_proj"] = d.rapm - d.proj
    d["box_now"] = d.o_cur + d.d_cur
    se = d.rapm_se.where(d.rapm_se > 0, np.nan)
    d["p_above_proj"] = [100 * _phi(v / s) if s == s else np.nan for v, s in zip(d.vs_proj, se)]
    return d.sort_values("vs_proj", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ style

STYLE_METRICS = [
    # column, label, weight column, kind
    ("pace_n", "Pace (poss/40, close games)", "poss_n", "style"),
    ("three_rate_n", "3PA share of shots %", "poss_n", "style"),
    ("rim_rate_n", "Rim share of shots %", "poss_n", "style"),
    ("ft_rate_n", "FTA per 100 FGA", "poss_n", "style"),
    ("oreb_pct_n", "Off. rebound %", "poss_n", "style"),
    ("dreb_pct_n", "Def. rebound %", "poss_n", "style"),
    ("ast_rate_n", "Assisted FG %", "poss_n", "style"),
    ("stl_rate_n", "Steals per 100", "poss_n", "style"),
    ("fb_share_n", "Fast-break share of pts %", "poss_n", "style"),
    ("bench_share", "Bench share of minutes %", "poss", "rotation"),
    ("top5_share", "Top-5 share of minutes %", "poss", "rotation"),
    ("exec_efg", "eFG %", "poss", "results"),
    ("exec_tov_pct", "Turnover %", "poss", "results"),
    ("exec_opp_efg", "Opponent eFG %", "poss", "results"),
    ("exec_opp_tov_pct", "Opponent turnover %", "poss", "results"),
]


def _team_means(tg, cols):
    out = {}
    for c, _, wc, _ in cols:
        if c not in tg:
            continue
        wcol = wc if wc in tg else "poss"
        d = tg[[c, wcol, "team"]].dropna()
        d = d[d[wcol] > 0]
        out[c] = d.groupby("team").apply(lambda x: np.average(x[c], weights=x[wcol]), include_groups=False)
    return pd.DataFrame(out)


def style_changes(cur_tg, prev_tg, past_tgs=(), is_gnac=is_gnac_default, boot=200, seed=0):
    """Long table: team, metric, current, last season, change, bootstrap SE of the change, z, and the
    typical (sd) year-to-year change of that metric in past seasons. Includes a 'GNAC' row per metric
    (all GNAC teams' games pooled)."""
    cols = [m for m in STYLE_METRICS if m[0] in cur_tg.columns and m[0] in prev_tg.columns]
    cur = cur_tg[cur_tg.team.map(is_gnac)].copy()
    prev = prev_tg[prev_tg.team.map(is_gnac)].copy()
    both = lambda d: pd.concat([d, d.assign(team="GNAC")])  # noqa: E731
    cur, prev = both(cur), both(prev)
    now, last = _team_means(cur, cols), _team_means(prev, cols)
    rng = np.random.default_rng(seed)

    def boot_se(tg):
        groups = {t: d for t, d in tg.groupby("team")}
        sims = []
        for _ in range(boot):
            parts = []
            for t, d in groups.items():
                games = d.game.unique()
                pick = rng.choice(games, len(games), replace=True)
                parts.append(pd.concat([d[d.game == g] for g in pick]))
            sims.append(_team_means(pd.concat(parts), cols))
        return pd.concat(sims).groupby(level=0).std()

    se_now, se_last = boot_se(cur), boot_se(prev)
    # typical year-to-year change across past consecutive seasons (team level)
    typical = {}
    past = [p[p.team.map(is_gnac)] for p in past_tgs]
    diffs = []
    for a, b in zip(past[:-1], past[1:]):
        ma, mb = _team_means(a, cols), _team_means(b, cols)
        diffs.append(mb - ma.reindex(mb.index))
    if diffs:
        dd = pd.concat(diffs)
        typical = dd.std().to_dict()
    rows = []
    for c, label, _, kind in cols:
        for t in now.index:
            v, p = now.at[t, c], last[c].get(t, np.nan) if c in last else np.nan
            se = float(np.hypot(se_now.at[t, c] if t in se_now.index else np.nan,
                                se_last.at[t, c] if t in se_last.index else 0.0))
            chg = v - p
            rows.append(dict(team=t, metric=c, label=label, kind=kind, current=v, last_season=p, change=chg,
                             se=se, z=chg / se if se and se == se and se > 0 else np.nan,
                             typical_change=typical.get(c, np.nan),
                             games=int(cur[cur.team == t].game.nunique())))
    out = pd.DataFrame(rows)
    out["size_vs_typical"] = out.change / out.typical_change
    return out


# ------------------------------------------------------------------ whole analysis

def week_cutoffs(seg):
    d = seg.date_parsed.dropna()
    if d.empty:
        return []
    sundays = pd.date_range(d.min().normalize(), d.max().normalize() + pd.Timedelta(days=6), freq="W-SUN")
    return [s for s in sundays if (d <= s).any()]


def nongnac_player_priors(proj, teams_tab, info, is_gnac=is_gnac_default, center=(0.0, 0.0)):
    """Opponents' players start at their team's estimate split evenly over 5 players on the floor (moved
    back from 'vs an average GNAC team' to the player-projection scale)."""
    p = proj.copy()
    ng = ~p.team.map(is_gnac)
    t = teams_tab.set_index("team")
    o = (p.team.map(t.o).fillna(info["group_o"]) + center[0]) / 5
    d = (p.team.map(t.d).fillna(info["group_d"]) + center[1]) / 5
    p.loc[ng, "proj_o"] = o[ng]
    p.loc[ng, "proj_d"] = d[ng]
    p.loc[ng, "proj"] = p.loc[ng, "proj_o"] + p.loc[ng, "proj_d"]
    p.loc[ng, "kind"] = "non-GNAC"
    return p


def team_prior_setup(ctx, is_gnac=is_gnac_default, log=print):
    """Team projections and how hard to pull toward them (learned from past seasons), re-centred so 0 = an
    average GNAC team. Returns (calibration, team projections, centre, {team: (o, d)} prior)."""
    fh = ctx["fh"]
    cal = calibrate_team_prior(ctx, is_gnac=is_gnac, log=log)
    prev_hist = fh["hist"][fh["hist"].season == prev_season(ctx["target"])]
    tproj = team_projection(ctx["proj"], prev_hist, cal["w0"], is_gnac)
    # player projections sit on the RAPM scale, whose zero point is arbitrary: re-center so 0 = an average
    # GNAC team. Only differences between GNAC teams carry information; the gap between the GNAC and its
    # non-conference opponents is then estimated from the games.
    center = (float(tproj.proj_o.mean()), float(tproj.proj_d.mean())) if len(tproj) else (0.0, 0.0)
    tproj["proj_o"] -= center[0]
    tproj["proj_d"] -= center[1]
    tproj["proj_net"] = tproj.proj_o + tproj.proj_d
    cal["center"] = center
    prior = {t: (r.proj_o, r.proj_d) for t, r in tproj.iterrows()}
    return cal, tproj, center, prior


def opponent_adjusted_projections(ctx, as_of=None, is_gnac=is_gnac_default, log=print):
    """Player projections in which non-conference opponents' players start at their team's estimated
    strength (from the games so far) instead of near an average GNAC player. Without this, beating weak
    non-conference teams counts as if it were against GNAC-level opposition. Returns (projections, team
    table or None); unchanged projections when there are no games or no non-GNAC opponents."""
    seg = ctx["seg"]
    if seg is None or not len(seg):
        return ctx["proj"], None
    if as_of is not None:
        seg = seg[seg.date_parsed <= pd.Timestamp(as_of)]
    rows = offense_rows(seg)
    if not len(rows) or rows.opponent.map(is_gnac).all():
        return ctx["proj"], None
    cal, tproj, center, prior = team_prior_setup(ctx, is_gnac, log)
    tab, info = team_model(team_game_rows(rows), prior, cal["mu"], cal["home"], cal["lam_team"], cal["lam_opp"],
                           cal["noise_var"], is_gnac=is_gnac)
    return nongnac_player_priors(ctx["proj"], tab, info, is_gnac, center), tab


def early_season(ctx, K=DEFAULT_K, weekly=True, is_gnac=is_gnac_default, log=print):
    """Run everything for the season in `ctx` (from projections.season_context). Returns dict of tables."""
    if ctx["seg"] is None or not len(ctx["seg"]):
        raise ValueError(f"no games built for {ctx['target']} yet (build with --all-games)")
    cal, tproj, center, prior = team_prior_setup(ctx, is_gnac, log)
    cutoffs = week_cutoffs(ctx["seg"]) if weekly else []
    last = ctx["seg"].date_parsed.max()
    if not cutoffs or cutoffs[-1] < last:
        cutoffs.append(last)
    team_weeks, player_weeks = [], []
    for i, c in enumerate(cutoffs):
        final = i == len(cutoffs) - 1
        if not weekly and not final:
            continue
        seg_c = ctx["seg"][ctx["seg"].date_parsed <= c]
        games = team_game_rows(offense_rows(seg_c))
        tab, info = team_model(games, prior, cal["mu"], cal["home"], cal["lam_team"], cal["lam_opp"],
                               cal["noise_var"], is_gnac=is_gnac)
        proj2 = nongnac_player_priors(ctx["proj"], tab, info, is_gnac, center)
        cur, n_games, rows = rate_upto(ctx, as_of=c, K=K, proj=proj2)
        week = c.strftime("%Y-%m-%d")
        team_weeks.append(tab.assign(week=week, games_so_far=games.game.nunique(),
                                     group_net=info["group_net"]))
        player_weeks.append(cur[cur.team.map(is_gnac)].assign(week=week))
        log(f"  through {week}: {games.game.nunique()} games")
        if final:
            final_tab, final_info, final_cur, final_rows = tab, info, cur, rows
    strength = final_tab[final_tab.gnac].set_index("team").join(tproj)
    strength["vs_proj"] = strength.net - strength.proj_net
    # chance the team is better than its projection: the rating is shrunk toward the projection, so this is
    # conservative early on
    strength["p_above_proj"] = [100 * _phi(v / s) if s > 0 else 50.0 for v, s in zip(strength.vs_proj, strength.se_net)]
    strength["lo90"] = strength.net - 1.645 * strength.se_net
    strength["hi90"] = strength.net + 1.645 * strength.se_net
    strength = strength.sort_values("net", ascending=False).reset_index()
    opponents = final_tab[~final_tab.gnac].sort_values("net", ascending=False).reset_index(drop=True)
    # roles this season vs last
    root, target = ctx["root"], ctx["target"]
    roles_now = player_roles(final_rows, ctx["box"], is_gnac)
    p = prev_season(target)
    roles_prev = pd.DataFrame()
    if (root / p / "segments.csv").exists() and (root / p / "player_box.csv").exists():
        roles_prev = player_roles(offense_rows(pd.read_csv(root / p / "segments.csv")),
                                  pd.read_csv(root / p / "player_box.csv"), is_gnac)
    return dict(calibration=cal, team_projection=tproj, strength=strength, opponents=opponents,
                group=final_info, team_weekly=pd.concat(team_weeks, ignore_index=True),
                players=final_cur[final_cur.team.map(is_gnac)].reset_index(drop=True),
                player_weekly=pd.concat(player_weeks, ignore_index=True),
                breakouts=breakouts(final_cur, is_gnac), roles=roles_now,
                role_changes=role_changes(roles_now, roles_prev))


def style_for(root, target, train, is_gnac=is_gnac_default, log=print):
    """Style changes vs last season (needs events.csv for this season and last). None if unavailable."""
    from .teamgames import season_team_games
    root = Path(root)
    p = prev_season(target)
    need = [root / s / "events.csv" for s in (target, p)]
    if not all(x.exists() for x in need):
        log("  (style changes skipped: events.csv missing for this season or last; re-run `build`)")
        return None
    cur = season_team_games(target, root / target)
    prev = season_team_games(p, root / p)
    past = [season_team_games(s, root / s) for s in train if (root / s / "events.csv").exists()]
    return style_changes(cur, prev, past, is_gnac=is_gnac)