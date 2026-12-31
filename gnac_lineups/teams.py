"""Team-level analysis from the play-by-play.

`tag_events(game)` (run by `build`) turns a parsed game into one row per play with the team,
opponent, player, shot zone and possession context. `team_profiles(events, segments, box)`
summarises every team: pace and efficiency, the four factors, shot mix, transition /
second-chance / paint / bench scoring, rotation depth, quarter results, close games and runs.

Shot zones (the play-by-play has shot types, not locations):
  rim    layups, dunks, tip-ins, putbacks
  paint  other two-point shots tagged "(in the paint)"
  mid    other two-point jumpers
  three  three-point attempts
Possession context (not tagged in the text, so it is derived): points are "second chance" if the
scoring team got an offensive rebound since its possession began, and "off turnovers" if its
possession began with an opponent turnover. Fast-break points use the "(fastbreak)" tag.
"""

import re

import numpy as np
import pandas as pd

from .aggregate import player_key
from .config import canonical_team, norm

RIM_RX = re.compile(r"\b(layup|lay up|layin|dunk|tip ?in|tipin|putback|put back)\b")


def shot_zone(text, value):
    t = norm(text)
    if value == 3:
        return "three"
    if RIM_RX.search(t):
        return "rim"
    if "paint" in t:
        return "paint"
    return "mid"


def tag_events(game, game_id=None):
    gid = game_id or game.source
    teams = {"away": game.away_canon, "home": game.home_canon}
    other = {"away": "home", "home": "away"}
    rows = []
    ctx = {s: {"start": "period", "oreb": False} for s in teams}
    last_period = None
    a_sc = h_sc = 0
    starters = {(p.team, p.name) for p in game.players if p.starter}
    elapsed_before = {}
    acc = 0
    for per in sorted(game.period_len):
        elapsed_before[per] = acc
        acc += game.period_len[per]
    for e in game.events:
        pl = e.play
        if e.period != last_period:
            ctx = {s: {"start": "period", "oreb": False} for s in teams}
            last_period = e.period
        side = e.team
        p0 = pl.players[0] if pl.players else None
        if side is None and p0 is not None:
            side = p0.team
        pts = 0
        if pl.kind == "shot" and pl.made:
            pts = pl.value
        elif pl.kind == "ft" and pl.made:
            pts = 1
        text = " " + norm(e.text) + " "
        row = dict(game=gid, date=game.date, period=e.period, clock=e.clock,
                   elapsed=elapsed_before.get(e.period, 0) + game.period_len.get(e.period, 600) - e.clock,
                   side=side, team=teams.get(side), opp=teams.get(other.get(side)), home=side == "home",
                   kind=pl.kind, made=pl.made, value=pl.value, reb=pl.reb, pts=pts,
                   player_key=player_key(teams[p0.team], p0.name) if p0 else None,
                   starter=(p0.team, p0.name) in starters if p0 else None,
                   zone=shot_zone(e.text, pl.value) if pl.kind == "shot" else None,
                   paint=bool(pl.kind == "shot" and (" paint " in text or shot_zone(e.text, pl.value) == "rim")),
                   fastbreak=" fastbreak " in text or " fast break " in text,
                   second_chance=False, off_turnover=False,
                   score_before_away=a_sc, score_before_home=h_sc, text=e.text)
        if side in teams:
            c = ctx[side]
            if pts:
                row["second_chance"] = c["oreb"]
                row["off_turnover"] = c["start"] == "turnover"
            # update possession context
            if pl.kind == "reb" and pl.reb == "def":
                ctx[side] = {"start": "dreb", "oreb": False}
            elif pl.kind == "reb" and pl.reb == "off":
                c["oreb"] = True
            elif pl.kind == "to":
                ctx[other[side]] = {"start": "turnover", "oreb": False}
            elif pts:
                ctx[other[side]] = {"start": "made", "oreb": False}
        if pts and side in teams:
            if side == "away":
                a_sc += pts
            else:
                h_sc += pts
        rows.append(row)
    return rows


# ---------------------------------------------------------------- team profiles

def _poss(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.44 * fta


def _runs(ev, min_run=8):
    """Count scoring runs of min_run+ unanswered points, per team (made and allowed)."""
    made, allowed = {}, {}
    for g, d in ev[ev.pts > 0].groupby("game", sort=False):
        cur, n = None, 0
        for t, o, p in zip(d.team, d.opp, d.pts):
            if t == cur:
                n += p
            else:
                if cur is not None and n >= min_run:
                    made[cur] = made.get(cur, 0) + 1
                    allowed[cur_opp] = allowed.get(cur_opp, 0) + 1
                cur, cur_opp, n = t, o, p
        if cur is not None and n >= min_run:
            made[cur] = made.get(cur, 0) + 1
            allowed[cur_opp] = allowed.get(cur_opp, 0) + 1
    return made, allowed


def team_profiles(events, segments, box=None, conference_only=True):
    ev = events[events.team.notna()].copy()
    ev["made"] = ev.made.fillna(False).astype(bool)
    teams = sorted(t for t in ev.team.unique() if not conference_only or canonical_team(t))
    games_per_team = ev.groupby("team").game.nunique()

    def sums(d):
        sh = d[d.kind == "shot"]
        ft = d[d.kind == "ft"]
        return dict(
            fga=len(sh), fgm=int(sh.made.sum()), fg3a=int((sh.value == 3).sum()), fg3m=int(((sh.value == 3) & sh.made).sum()),
            fta=len(ft), ftm=int(ft.made.sum()),
            oreb=int(((d.kind == "reb") & (d.reb == "off")).sum()), dreb=int(((d.kind == "reb") & (d.reb == "def")).sum()),
            tov=int((d.kind == "to").sum()), ast=int((d.kind == "ast").sum()), stl=int((d.kind == "stl").sum()),
            blk=int((d.kind == "blk").sum()), pf=int((d.kind == "foul").sum()), pts=int(d.pts.sum()),
            rim_a=int((sh.zone == "rim").sum()), rim_m=int(((sh.zone == "rim") & sh.made).sum()),
            paint_a=int((sh.zone == "paint").sum()), paint_m=int(((sh.zone == "paint") & sh.made).sum()),
            mid_a=int((sh.zone == "mid").sum()), mid_m=int(((sh.zone == "mid") & sh.made).sum()),
            fb_pts=int(d[d.fastbreak].pts.sum()), sc_pts=int(d[d.second_chance].pts.sum()),
            pot_pts=int(d[d.off_turnover].pts.sum()), paint_pts=int(d[d.paint & (d.kind == "shot")].pts.sum()),
            bench_pts=int(d[(d.starter == False) & d.pts.gt(0)].pts.sum()))  # noqa: E712

    # running score for close-game / quarter analysis
    run_made, run_allowed = _runs(ev)
    rows = []
    for t in teams:
        off = ev[ev.team == t]
        dfn = ev[ev.opp == t]
        o, d = sums(off), sums(dfn)
        po = _poss(o["fga"], o["oreb"], o["tov"], o["fta"])
        pd_ = _poss(d["fga"], d["oreb"], d["tov"], d["fta"])
        poss = (po + pd_) / 2
        g = int(games_per_team.get(t, 0))
        mins = segments[segments.team == t].seconds.sum() / 60 if segments is not None else 40 * g
        r = dict(team=t, games=g)
        r["pace"] = 40 * poss / mins * 1 if mins else np.nan
        r["off_rtg"] = 100 * o["pts"] / po
        r["def_rtg"] = 100 * d["pts"] / pd_
        r["net_rtg"] = r["off_rtg"] - r["def_rtg"]
        r["ppg"], r["opp_ppg"] = o["pts"] / g, d["pts"] / g
        # four factors (offense, then defense = what opponents do)
        r["efg"] = 100 * (o["fgm"] + 0.5 * o["fg3m"]) / o["fga"]
        r["tov_pct"] = 100 * o["tov"] / po
        r["oreb_pct"] = 100 * o["oreb"] / (o["oreb"] + d["dreb"])
        r["ft_rate"] = 100 * o["fta"] / o["fga"]
        r["opp_efg"] = 100 * (d["fgm"] + 0.5 * d["fg3m"]) / d["fga"]
        r["opp_tov_pct"] = 100 * d["tov"] / pd_
        r["dreb_pct"] = 100 * o["dreb"] / (o["dreb"] + d["oreb"])
        r["opp_ft_rate"] = 100 * d["fta"] / d["fga"]
        # shot mix and accuracy by zone
        for z, a, mm in (("rim", "rim_a", "rim_m"), ("paint", "paint_a", "paint_m"), ("mid", "mid_a", "mid_m")):
            r[f"{z}_share"] = 100 * o[a] / o["fga"]
            r[f"{z}_fg"] = 100 * o[mm] / o[a] if o[a] else np.nan
        r["three_share"] = 100 * o["fg3a"] / o["fga"]
        r["three_fg"] = 100 * o["fg3m"] / o["fg3a"] if o["fg3a"] else np.nan
        r["ft_pct"] = 100 * o["ftm"] / o["fta"] if o["fta"] else np.nan
        r["opp_three_share"] = 100 * d["fg3a"] / d["fga"]
        r["opp_rim_share"] = 100 * d["rim_a"] / d["fga"]
        # ball movement and disruption
        r["ast_rate"] = 100 * o["ast"] / o["fgm"] if o["fgm"] else np.nan
        r["stl_pct"] = 100 * o["stl"] / pd_
        r["blk_pct"] = 100 * o["blk"] / (d["fga"] - d["fg3a"]) if d["fga"] > d["fg3a"] else np.nan
        # where the points come from (per game) and share of points
        for k in ("fb_pts", "sc_pts", "pot_pts", "paint_pts", "bench_pts"):
            r[k] = o[k] / g
            r["opp_" + k] = d[k] / g
        r["bench_share"] = 100 * o["bench_pts"] / o["pts"] if o["pts"] else np.nan
        r["runs_8_made_pg"] = run_made.get(t, 0) / g
        r["runs_8_allowed_pg"] = run_allowed.get(t, 0) / g
        rows.append(r)
    prof = pd.DataFrame(rows).set_index("team")

    # quarter-by-quarter net points per game
    q = ev[ev.pts > 0].copy()
    q["q"] = q.period.clip(upper=5).map({1: "q1", 2: "q2", 3: "q3", 4: "q4", 5: "ot"})
    for t in teams:
        g = prof.loc[t, "games"]
        for qq in ("q1", "q2", "q3", "q4"):
            prof.loc[t, f"{qq}_net_pg"] = (q[(q.team == t) & (q.q == qq)].pts.sum() - q[(q.opp == t) & (q.q == qq)].pts.sum()) / g

    # close games: last 5 minutes of the 4th quarter/OT with the margin within 5 before the play
    ev["margin_home"] = ev.score_before_home - ev.score_before_away
    late = ev[(ev.period >= 4) & (ev.clock <= 300) & (ev.margin_home.abs() <= 5)]
    for t in teams:
        o, d = sums(late[late.team == t]), sums(late[late.opp == t])
        po, pd_ = _poss(o["fga"], o["oreb"], o["tov"], o["fta"]), _poss(d["fga"], d["oreb"], d["tov"], d["fta"])
        prof.loc[t, "clutch_poss"] = round((po + pd_) / 2, 1)
        prof.loc[t, "clutch_net_rtg"] = (100 * o["pts"] / po - 100 * d["pts"] / pd_) if po > 5 and pd_ > 5 else np.nan

    # rotation from lineup segments
    if segments is not None:
        seg = segments[(segments.n_players == 5)]
        for t in teams:
            s = seg[seg.team == t]
            if s.empty:
                continue
            g = s.game.nunique()
            pm = {}
            for lk, secs in zip(s.lineup_key, s.seconds):
                for p in lk.split(";"):
                    pm[p] = pm.get(p, 0) + secs / 60
            mpg = pd.Series(pm) / g
            lu = s.groupby("lineup_key").seconds.sum().sort_values(ascending=False)
            prof.loc[t, "rotation_10mpg"] = int((mpg >= 10).sum())
            prof.loc[t, "top5_min_share"] = round(100 * mpg.sort_values(ascending=False).head(5).sum() / mpg.sum(), 1)
            prof.loc[t, "lineups_pg"] = round(s.groupby("game").lineup_key.nunique().mean(), 1)
            prof.loc[t, "top_lineup_share"] = round(100 * lu.iloc[0] / lu.sum(), 1)
    return prof.round(1)


METRIC_GROUPS = {
    "Efficiency": ["games", "pace", "off_rtg", "def_rtg", "net_rtg", "ppg", "opp_ppg"],
    "Four factors (offense)": ["efg", "tov_pct", "oreb_pct", "ft_rate"],
    "Four factors (defense)": ["opp_efg", "opp_tov_pct", "dreb_pct", "opp_ft_rate"],
    "Shot mix (% of FGA) and accuracy": ["rim_share", "rim_fg", "paint_share", "mid_share", "mid_fg",
                                         "three_share", "three_fg", "ft_pct", "opp_three_share", "opp_rim_share"],
    "Points by source (per game)": ["paint_pts", "fb_pts", "sc_pts", "pot_pts", "bench_pts", "bench_share",
                                    "opp_paint_pts", "opp_fb_pts", "opp_sc_pts", "opp_pot_pts"],
    "Ball movement and disruption": ["ast_rate", "stl_pct", "blk_pct"],
    "Rotation": ["rotation_10mpg", "top5_min_share", "lineups_pg", "top_lineup_share"],
    "Game flow": ["q1_net_pg", "q2_net_pg", "q3_net_pg", "q4_net_pg", "clutch_net_rtg", "clutch_poss",
                  "runs_8_made_pg", "runs_8_allowed_pg"],
}

# for ranking: True = higher is better for the team
HIGHER_IS_BETTER = {
    "off_rtg": True, "def_rtg": False, "net_rtg": True, "efg": True, "tov_pct": False, "oreb_pct": True,
    "ft_rate": True, "opp_efg": False, "opp_tov_pct": True, "dreb_pct": True, "opp_ft_rate": False,
    "rim_fg": True, "mid_fg": True, "three_fg": True, "ft_pct": True, "ast_rate": True, "stl_pct": True,
    "blk_pct": True, "clutch_net_rtg": True, "runs_8_made_pg": True, "runs_8_allowed_pg": False,
}


def team_ranks(prof):
    """Rank of each team on each metric where better/worse is defined (1 = best)."""
    ranks = pd.DataFrame(index=prof.index)
    for col, hib in HIGHER_IS_BETTER.items():
        if col in prof:
            ranks[col] = prof[col].rank(ascending=not hib, method="min").astype("Int64")
    return ranks
