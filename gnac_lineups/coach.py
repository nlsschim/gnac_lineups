"""What changed when a team changed coaches: style, game management, roster use and results.

The comparison is always "how much did this team move from the seasons before the coach to the seasons
with her, beyond how much the rest of the GNAC moved over the same years" (a difference-in-differences),
so league-wide trends aren't credited to the coach.

How unusual is that move? Every other GNAC team gets the same treatment, as if it had changed coaches in
the same season (a placebo). The coach's shift counts as
  clear       bigger than every placebo shift (needs at least 5 comparison teams),
  suggestive  bigger than at least 75% of them,
  can't tell  otherwise.
Other teams that really did change coaches in those years make the placebo spread wider, so this is
conservative. With a handful of seasons per era, "can't tell" is the honest answer for many measures.

Pieces
  style: opponent-adjusted team effects (teamtrends models) with every team's long-run level split at the
         coach's first season, so each era gets its own level (no pull toward the other era);
  rotation: lineups used, lineup changes and players used per game, minutes concentration;
  game management: points per possession right after the team's own timeouts (vs its overall rate) and
         third-quarter vs first-half net rating (halftime adjustments);
  inherited roster: players who played for the team the season before AND the coach's first season,
         changes in their individual numbers vs the changes of returning players elsewhere that year;
  results vs talent: opponent-adjusted net rating minus the preseason roster projection;
  development and recruiting: returning players' and newcomers' ratings vs their projections;
         share of minutes returning.
"""

import numpy as np
import pandas as pd

from .early import player_roles, team_projection, newcomer_share
from .players import offense_rows
from .projections import prev_season
from .teamtrends import LABEL, fit_stat, is_gnac_default

# extra stats only used here (shot creation / transition), if the team-game table has them
COACH_STATS = [
    ("off_rtg", "poss", "side"), ("exec_efg", "poss", "side"), ("exec_tov_pct", "poss", "side"),
    ("oreb_pct", "poss", "side"), ("ft_rate", "poss", "side"), ("fouls100", "poss", "side"),
    ("three_rate_n", "poss_n", "side"), ("rim_rate_n", "poss_n", "side"), ("mid_rate_n", "poss_n", "side"),
    ("ast_rate_n", "poss_n", "side"), ("fb_share_n", "poss_n", "side"), ("pace_n", "poss_n", "shared"),
]
EXTRA_LABEL = {"ast_rate_n": "Assisted FG %", "fb_share_n": "Fast-break share of points %"}

# (metric, label, group, better): better = +1 higher is better, -1 lower is better, 0 neither
METRICS = {
    "off:off_rtg": ("Offensive rating (pts/100)", "results", +1),
    "def:off_rtg": ("Defensive rating allowed (pts/100)", "results", -1),
    "net": ("Net rating (pts/100)", "results", +1),
    "off:exec_efg": ("eFG%", "offense", +1), "off:exec_tov_pct": ("Turnover %", "offense", -1),
    "off:oreb_pct": ("Off. rebound %", "offense", +1), "off:ft_rate": ("FTA per 100 FGA", "offense", +1),
    "off:three_rate_n": ("3PA share of shots %", "offense", 0), "off:rim_rate_n": ("Rim share of shots %", "offense", 0),
    "off:mid_rate_n": ("Midrange share of shots %", "offense", 0), "off:ast_rate_n": ("Assisted FG %", "offense", 0),
    "off:fb_share_n": ("Fast-break share of points %", "offense", 0), "off:fouls100": ("Fouls drawn per 100 poss", "offense", +1),
    "def:exec_efg": ("Opponent eFG%", "defense", -1), "def:exec_tov_pct": ("Turnovers forced %", "defense", +1),
    "def:oreb_pct": ("Opponent off. rebound %", "defense", -1), "def:ft_rate": ("Opponent FTA per 100 FGA", "defense", -1),
    "def:fouls100": ("Fouls committed per 100 poss", "defense", -1),
    "def:three_rate_n": ("Opponent 3PA share %", "defense", 0), "def:rim_rate_n": ("Opponent rim share %", "defense", 0),
    "def:mid_rate_n": ("Opponent midrange share %", "defense", 0), "def:ast_rate_n": ("Opponent assisted FG %", "defense", 0),
    "def:fb_share_n": ("Opponent fast-break share %", "defense", 0),
    "tempo:pace_n": ("Pace (poss/40)", "tempo", 0),
    "lineups_per_game": ("Lineups used per game", "rotation", 0),
    "lineup_changes_per_game": ("Lineup changes per game", "rotation", 0),
    "players_per_game": ("Players used per game", "rotation", 0),
    "top5_share": ("Minutes share of top 5 players %", "rotation", 0),
    "ato_vs_overall": ("Pts/100 after own timeouts vs overall", "game management", +1),
    "half_adj": ("3rd-quarter net minus 1st-half net (per 100)", "game management", +1),
    "talent_resid": ("Net rating vs preseason roster projection", "results vs talent", +1),
    "dev_resid": ("Returning players vs projection (per 100)", "players", +1),
    "newcomer_resid": ("Newcomers vs projection (per 100)", "players", +1),
    "returning_share": ("Share of possessions by returning players %", "players", 0),
}


def label_for(m):
    return METRICS.get(m, (m, "other", 0))[0]


# ------------------------------------------------------------------ difference-in-differences + placebo

CLEAR_Z = 2.5        # and bigger than every placebo shift
SUGGESTIVE_Z = 1.5   # and bigger than 75% of them


def did_from_shifts(shifts, focus, se=None):
    """shifts: {team: post-era level minus pre-era level}. Returns dict with the focus team's shift beyond
    the others' average, each placebo team's equivalent, and a verdict."""
    s = {t: v for t, v in shifts.items() if v == v}
    if focus not in s:
        return None
    others = [t for t in s if t != focus]
    if not others:
        return None
    did = s[focus] - np.mean([s[t] for t in others])
    plac = {}
    for j in others:
        rest = [s[k] for k in others if k != j]
        if rest:
            plac[j] = s[j] - np.mean(rest)
    pv = np.array(list(plac.values())) if plac else np.array([])
    beats = float(np.mean(np.abs(pv) < abs(did))) if len(pv) else np.nan
    sd = float(pv.std(ddof=1)) if len(pv) > 1 else np.nan
    z = abs(did) / sd if sd and sd == sd and sd > 0 else np.nan
    if len(pv) >= 5 and beats == 1.0 and z >= CLEAR_Z:
        verdict = "clear"
    elif len(pv) >= 3 and beats >= 0.75 and z >= SUGGESTIVE_Z:
        verdict = "suggestive"
    else:
        verdict = "can't tell"
    return dict(focus_shift=s[focus], others_shift=float(np.mean([s[t] for t in others])), did=float(did),
                placebo=plac, placebo_sd=sd, z=z,
                beats_placebo=beats, verdict=verdict, n_teams=len(s), se=se, shifts=s)


def era_shifts(tab, col, pre, post, weight=None):
    """tab: team-season rows. Era level = mean over that era's seasons (weighted if given)."""
    out = {}
    for t, d in tab.groupby("team"):
        a, b = d[d.season.isin(pre)], d[d.season.isin(post)]
        a, b = a[a[col].notna()], b[b[col].notna()]
        if len(a) and len(b):
            wa = a[weight] if weight else None
            wb = b[weight] if weight else None
            out[t] = float(np.average(b[col], weights=wb)) - float(np.average(a[col], weights=wa))
    return out


# ------------------------------------------------------------------ style from the split model

def style_shifts(tg, focus, start, is_gnac=is_gnac_default, log=print, pre=None, post=None):
    """Fit each stat with every GNAC team's level split at `start`; return (rows for METRICS, per-season
    effects for the focus team from the same fits). pre / post: seasons to average for each era (default:
    every season before / from `start`); every season is still used in the fits."""
    split = lambda s, t: f"{t}|{'post' if s >= start else 'pre'}" if is_gnac(t) else t  # noqa: E731
    results, seasonal = {}, []
    for stat, wcol, kind in COACH_STATS:
        if stat not in tg or tg[stat].notna().sum() < 50:
            continue
        wc = wcol if wcol in tg else "poss"
        eff, _, info = fit_stat(tg, stat, wc, kind, is_gnac, program_of=split)
        sides = ["off", "def"] if kind == "side" else ["tempo"]
        in_pre = eff.season.isin(pre) if pre is not None else eff.season < start
        in_post = eff.season.isin(post) if post is not None else eff.season >= start
        g = eff[eff.gnac & (in_pre | in_post)].assign(era=lambda d: np.where(d.season.isin(post) if post is not None
                                                                             else d.season >= start, "post", "pre"))
        for side in sides:
            # era level = average of that era's season ratings (era level + each season's deviation)
            lv = g.groupby(["team", "era"])[side].mean().unstack()
            se = g.groupby(["team", "era"])[f"{side}_se"].apply(lambda s: float(np.sqrt((s ** 2).sum()) / len(s))).unstack()
            lv = lv.dropna(subset=[c for c in ("pre", "post") if c in lv])
            if not {"pre", "post"} <= set(lv.columns):
                continue
            shifts = (lv["post"] - lv["pre"]).to_dict()
            fse = float(np.hypot(se.at[focus, "post"], se.at[focus, "pre"])) if focus in se.index else None
            r = did_from_shifts(shifts, focus, se=fse)
            if r:
                results[f"{side}:{stat}"] = r
        e = eff[eff.team == focus].assign(stat=stat)
        seasonal.append(e)
        log(f"  {LABEL.get(stat, EXTRA_LABEL.get(stat, stat))}: done")
    # net rating = offense - defense (on off_rtg), team by team
    if "off:off_rtg" in results and "def:off_rtg" in results:
        so, sd = results["off:off_rtg"]["shifts"], results["def:off_rtg"]["shifts"]
        r = did_from_shifts({t: so[t] - sd[t] for t in so if t in sd}, focus)
        if r:
            results["net"] = r
    return results, (pd.concat(seasonal, ignore_index=True) if seasonal else pd.DataFrame())


# ------------------------------------------------------------------ rotation and game management (raw)

def rotation_metrics(seg, is_gnac=is_gnac_default):
    """Per team-season-game: distinct lineups, lineup changes, players used (1+ minute), top-5 minutes share."""
    rows = []
    for (g, t), d in seg.groupby(["game", "team"]):
        if not is_gnac(t):
            continue
        d = d.sort_values(["period", "seg"]) if "seg" in d else d
        keys = d.lineup_key.fillna("")
        changes = int((keys != keys.shift()).sum() - 1)
        secs = {}
        for lk, s in zip(keys, d.seconds):
            for p in lk.split(";"):
                if p:
                    secs[p] = secs.get(p, 0) + s
        tot = sum(secs.values())
        top5 = sum(sorted(secs.values(), reverse=True)[:5]) / tot if tot else np.nan
        rows.append(dict(game=g, team=t, lineups=keys.nunique(), lineup_changes=max(changes, 0),
                         players=sum(1 for v in secs.values() if v >= 60), top5=100 * top5))
    return pd.DataFrame(rows)


def _poss(fga, fta, oreb, tov):
    return fga + 0.44 * fta - oreb + tov


def half_adjustment(seg, is_gnac=is_gnac_default):
    """Per team-game: net rating per 100 in the 3rd quarter minus in the first half."""
    s = seg.copy()
    s["pf"] = _poss(s.fga, s.fta, s.oreb, s.tov)
    s["pa"] = _poss(s.opp_fga, s.opp_fta, s.opp_oreb, s.opp_tov)
    rows = []
    for (g, t), d in s.groupby(["game", "team"]):
        if not is_gnac(t):
            continue
        h1, q3 = d[d.period <= 2], d[d.period == 3]
        if h1.pf.sum() > 5 and q3.pf.sum() > 5 and h1.pa.sum() > 5 and q3.pa.sum() > 5:
            n1 = 100 * (h1.pts_for.sum() / h1.pf.sum() - h1.pts_against.sum() / h1.pa.sum())
            n3 = 100 * (q3.pts_for.sum() / q3.pf.sum() - q3.pts_against.sum() / q3.pa.sum())
            rows.append(dict(game=g, team=t, half_adj=n3 - n1, poss_q3=q3.pf.sum()))
    return pd.DataFrame(rows)


def after_timeouts(ev, is_gnac=is_gnac_default):
    """Each of a team's own (non-media) timeouts followed by its own possession: points on that possession.
    Returns one row per such timeout."""
    ev = ev.reset_index(drop=True)
    out = []
    for g, d in ev.groupby("game", sort=False):
        d = d.reset_index(drop=True)
        teams = [t for t in d.team.dropna().unique()]
        for i in d.index[d.kind == "timeout"]:
            t = d.at[i, "team"]
            txt = str(d.at[i, "text"]).lower()
            if not isinstance(t, str) or "media" in txt or "official" in txt or not is_gnac(t):
                continue
            other = [x for x in teams if x != t]
            per = d.at[i, "period"]
            pts, started, done = 0, False, False
            for j in range(i + 1, len(d)):
                e = d.loc[j]
                if e.period != per:
                    break
                k = e.kind
                if k in ("sub", "timeout", "foul", "other") or not isinstance(e.team, str):
                    continue
                if k in ("shot", "ft", "to") or (k == "reb" and e.reb == "off"):
                    off = e.team
                elif k == "reb" and e.reb == "def":
                    off = other[0] if e.team == t and other else t
                elif k in ("stl", "blk"):
                    off = other[0] if e.team == t and other else t
                elif k == "ast":
                    off = e.team
                else:
                    continue
                if not started:
                    if off != t:
                        done = True         # the other team had the ball: a defensive timeout
                        break
                    started = True
                if off != t:
                    break
                if k in ("shot", "ft") and e.made:
                    pts += int(e.value if e.value == e.value else 0)
                if k == "to":
                    break
                if k == "shot" and e.made:
                    # and-one free throws at the same moment still belong to this possession
                    for q in range(j + 1, len(d)):
                        f = d.loc[q]
                        if f.elapsed != e.elapsed or f.period != per:
                            break
                        if f.kind == "ft" and f.team == t and f.made:
                            pts += 1
                    break
            if started and not done:
                out.append(dict(game=g, team=t, pts=pts))
    return pd.DataFrame(out)


def season_team_raw(root, season, is_gnac=is_gnac_default):
    """Raw team-season measures for one season: rotation, halftime adjustment, after-timeout scoring."""
    seg = pd.read_csv(root / season / "segments.csv")
    rot = rotation_metrics(seg, is_gnac)
    rows = rot.groupby("team").agg(lineups_per_game=("lineups", "mean"), lineup_changes_per_game=("lineup_changes", "mean"),
                                   players_per_game=("players", "mean"), top5_share=("top5", "mean"),
                                   games=("game", "nunique"))
    ha = half_adjustment(seg, is_gnac)
    if len(ha):
        rows["half_adj"] = ha.groupby("team").half_adj.mean()
    ep = root / season / "events.csv"
    if ep.exists():
        ev = pd.read_csv(ep)
        ato = after_timeouts(ev, is_gnac)
        r = offense_rows(seg)
        overall = 100 * r.groupby("team").pts.sum() / r.groupby("team").poss.sum()
        if len(ato):
            a = ato.groupby("team").agg(ato_n=("pts", "size"), ato_pts=("pts", "mean"))
            rows = rows.join(a)
            rows["ato_vs_overall"] = 100 * rows.ato_pts - overall.reindex(rows.index)
    return rows.reset_index().assign(season=season)


# ------------------------------------------------------------------ players: development, newcomers, inherited

def player_season_residuals(fh, root, seasons):
    """Per player-season (with a season before it in the data): rating (season lineup RAPM) minus preseason
    projection, kind (returning / transfer / newcomer), possessions."""
    hist, pm = fh["hist"], fh["pm"]
    rows = []
    for s in seasons:
        p = prev_season(s)
        if p not in set(hist.season) or s not in set(hist.season):
            continue
        cur = hist[hist.season == s]
        ros = None
        rp = root / s / "roster.csv"
        if rp.exists():
            ros = pd.read_csv(rp)
        proj = pm.project(hist[hist.season == p], cur[["player_key", "team"]].drop_duplicates("player_key"), ros, hist=hist)
        m = cur.merge(proj[["player_key", "kind", "proj"]], on="player_key")
        m["resid"] = m.rapm - m.proj
        rows.append(m[["season", "player_key", "team", "kind", "possessions", "floor_share", "rapm", "proj", "resid"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def team_player_measures(res, is_gnac=is_gnac_default, min_poss=50):
    """Team-season: development (returners' residual), newcomers' residual, share of possessions returning."""
    if res.empty:
        return pd.DataFrame()
    r = res[res.team.map(is_gnac)]
    out = []
    for (s, t), d in r.groupby(["season", "team"]):
        ret = d[(d.kind == "returning") & (d.possessions >= min_poss)]
        new = d[(d.kind.isin(["newcomer", "transfer"])) & (d.possessions >= min_poss)]
        tot = d.possessions.sum()
        out.append(dict(season=s, team=t,
                        dev_resid=np.average(ret.resid, weights=ret.possessions) if len(ret) else np.nan,
                        newcomer_resid=np.average(new.resid, weights=new.possessions) if len(new) else np.nan,
                        returning_share=100 * d[d.kind == "returning"].possessions.sum() / tot if tot else np.nan,
                        n_returning=len(ret), n_new=len(new)))
    return pd.DataFrame(out)


PLAYER_COLS = {"floor_pct": "Share of team possessions on floor %", "usage": "Usage %", "pts100": "Points per 100",
               "three_share": "3PA share of her shots %", "rim_share": "Rim share of her shots %",
               "ast100": "Assists per 100", "reb100": "Rebounds per 100", "stocks100": "Steals + blocks per 100"}


def player_season_roles(root, season, is_gnac=is_gnac_default):
    seg = pd.read_csv(root / season / "segments.csv")
    box = pd.read_csv(root / season / "player_box.csv")
    roles = player_roles(offense_rows(seg), box, is_gnac)
    ep = root / season / "events.csv"
    if ep.exists() and len(roles):
        ev = pd.read_csv(ep, usecols=lambda c: c in ("kind", "player_key", "zone"))
        sh = ev[ev.kind == "shot"]
        rim = sh.groupby("player_key").zone.apply(lambda z: 100 * (z == "rim").mean())
        roles["rim_share"] = roles.player_key.map(rim)
    return roles.assign(season=season)


def inherited_changes(roles_by_season, focus, start, min_poss=100):
    """Players on the focus team both the season before `start` and in `start`: change in each player
    measure, vs returning players on other GNAC teams over the same two seasons (and each other team as a
    placebo). Returns (summary per measure, per-player table)."""
    p = prev_season(start)
    if p not in roles_by_season or start not in roles_by_season:
        return pd.DataFrame(), pd.DataFrame()
    a = roles_by_season[p]
    b = roles_by_season[start]
    m = a.merge(b, on=["player_key", "team"], suffixes=("_before", "_after"))
    m = m[(m.poss_before >= min_poss) & (m.poss_after >= min_poss)]
    cols = [c for c in PLAYER_COLS if f"{c}_before" in m and f"{c}_after" in m]
    for c in cols:
        m[f"{c}_chg"] = m[f"{c}_after"] - m[f"{c}_before"]
    rows = []
    for c in cols:
        shifts = m.groupby("team")[f"{c}_chg"].mean().dropna().to_dict()
        f = m[m.team == focus][f"{c}_chg"].dropna()
        o = m[m.team != focus][f"{c}_chg"].dropna()
        r = did_from_shifts(shifts, focus)
        if r is None:
            continue
        se = float(np.sqrt(f.var(ddof=1) / len(f) + o.var(ddof=1) / len(o))) if len(f) > 1 and len(o) > 1 else np.nan
        rows.append(dict(measure=c, label=PLAYER_COLS[c], focus_change=float(f.mean()), others_change=float(o.mean()),
                         did=float(f.mean() - o.mean()), se=se, n_focus=len(f), n_others=len(o),
                         beats_placebo=r["beats_placebo"], verdict=r["verdict"]))
    players = m[m.team == focus][["player_key"] + [x for c in cols for x in (f"{c}_before", f"{c}_after", f"{c}_chg")]]
    return pd.DataFrame(rows), players.reset_index(drop=True)


# ------------------------------------------------------------------ results vs talent

def results_vs_talent(fh, effects, seasons, is_gnac=is_gnac_default):
    """Per GNAC team-season: opponent-adjusted net rating (teamtrends) minus the preseason roster projection,
    both centered on that season's GNAC average."""
    hist, pm = fh["hist"], fh["pm"]
    w0 = newcomer_share(hist)
    e = effects[(effects.stat == "off_rtg") & effects.gnac].assign(net=lambda d: d.off - d["def"])
    rows = []
    for s in seasons:
        p = prev_season(s)
        if p not in set(hist.season) or s not in set(e.season):
            continue
        cur = hist[hist.season == s]
        if cur.empty:
            continue
        proj = pm.project(hist[hist.season == p], cur[["player_key", "team"]].drop_duplicates("player_key"), None, hist=hist)
        tp = team_projection(proj, hist[hist.season == p], w0, is_gnac)
        tp["proj_net"] -= tp.proj_net.mean()
        es = e[e.season == s].set_index("team")
        net = es.net - es.net.mean()
        j = pd.DataFrame({"net": net, "proj_net": tp.proj_net}).dropna()
        for t, r in j.iterrows():
            rows.append(dict(season=s, team=t, net=r.net, proj_net=r.proj_net, talent_resid=r.net - r.proj_net))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ everything

def coach_analysis(root, tg, effects, fh, focus, start, is_gnac=is_gnac_default, log=print, before=None,
                   through=None):
    """Run every comparison. `tg` = team-game table (teamtrends.load_team_games), `effects` = standard
    teamtrends effects (for season-by-season ratings), `fh` = projections.fit_history over the seasons.

    before: seasons that count as the "before" era (default: every season before `start`), e.g. only the
    predecessor's last two. through: last season that counts for the coach (default: all), e.g. to leave out
    a season in progress. All seasons still go into the models; these only choose what is compared."""
    seasons = sorted(tg.season.unique())
    if before:
        bad = [s for s in before if s >= start]
        if bad:
            raise ValueError(f"--before seasons must be before {start}: {bad}")
        missing = [s for s in before if s not in seasons]
        if missing:
            log(f"  (not in the data, ignored: {', '.join(missing)})")
        pre = [s for s in seasons if s in before]
    else:
        pre = [s for s in seasons if s < start]
    post = [s for s in seasons if s >= start and (through is None or s <= through)]
    if not pre or not post:
        raise ValueError(f"need seasons before and from {start}; have {seasons}")
    log(f"  before: {', '.join(pre)} | with the coach: {', '.join(post)}")
    log("  style (opponent-adjusted, each era its own level):")
    style, seasonal = style_shifts(tg, focus, start, is_gnac, log=log, pre=pre, post=post)
    verdicts = dict(style)
    # raw team-season measures
    raw = []
    for s in seasons:
        if (root / s / "segments.csv").exists():
            try:
                raw.append(season_team_raw(root, s, is_gnac))
            except Exception as ex:   # keep going: one odd season shouldn't stop the rest
                log(f"  ({s}: rotation/game-management measures skipped: {ex})")
    raw = pd.concat(raw, ignore_index=True) if raw else pd.DataFrame()
    for c in ("lineups_per_game", "lineup_changes_per_game", "players_per_game", "top5_share", "half_adj", "ato_vs_overall"):
        if c in raw:
            r = did_from_shifts(era_shifts(raw, c, pre, post), focus)
            if r:
                verdicts[c] = r
    # players and talent
    res = player_season_residuals(fh, root, seasons)
    tpm = team_player_measures(res, is_gnac)
    for c in ("dev_resid", "newcomer_resid", "returning_share"):
        if c in tpm:
            r = did_from_shifts(era_shifts(tpm, c, pre, post), focus)
            if r:
                verdicts[c] = r
    rvt = results_vs_talent(fh, effects, seasons, is_gnac)
    if len(rvt):
        r = did_from_shifts(era_shifts(rvt, "talent_resid", pre, post), focus)
        if r:
            verdicts["talent_resid"] = r
    roles = {}
    for s in (prev_season(start), start):
        if (root / s / "segments.csv").exists() and (root / s / "player_box.csv").exists():
            roles[s] = player_season_roles(root, s, is_gnac)
    inh_sum, inh_players = inherited_changes(roles, focus, start)
    table = []
    for m, r in verdicts.items():
        lab, grp, better = METRICS.get(m, (m, "other", 0))
        table.append(dict(metric=m, label=lab, group=grp, better=better, focus_shift=r["focus_shift"],
                          others_shift=r["others_shift"], did=r["did"], placebo_sd=r["placebo_sd"],
                          beats_placebo=r["beats_placebo"], verdict=r["verdict"], n_teams=r["n_teams"],
                          se=r.get("se"), placebo=r["placebo"]))
    table = pd.DataFrame(table)
    e = effects[(effects.stat == "off_rtg") & effects.gnac].assign(net=lambda d: d.off - d["def"])
    e["rank"] = e.groupby("season").net.rank(ascending=False).astype(int)
    return dict(focus=focus, start=start, pre=pre, post=post, verdicts=table, strength=e, raw=raw,
                player_resid=res, team_players=tpm, talent=rvt, inherited=inh_sum, inherited_players=inh_players,
                seasonal_style=seasonal)