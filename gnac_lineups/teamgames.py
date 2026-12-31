"""One row per team per game across seasons: the input table for a mixed model of what goes with winning.

Built from each season's data/<season>/events.csv, segments.csv and player_box.csv.

Columns (see README "Team-game table" for the full guide):
  ids        season, game, date, team, opponent, home, tournament, meeting
  outcome    poss, pts, opp_pts, margin, margin_per100, win
  style      pace, three_rate, rim_rate, paint_rate, mid_rate, ft_rate, oreb_pct, dreb_pct, ast_rate, stl_rate,
             fb_share, bench_share, players_used, top5_share
             ..._n         same, measured only in neutral game states (margin within 10, not the last
                           2 minutes of the 4th/OT), to limit "trailing teams shoot more threes" effects
             ..._season    team-season average (possession-weighted)      -> between-team effect
             ..._within    game value minus the team-season average      -> within-team effect
  execution  exec_efg, exec_tov_pct, exec_opp_efg, exec_opp_tov_pct, exec_dreb_pct (these largely
             *are* the margin; keep them out of a "style" model)
  talent     talent_returning, returning_min_pct, talent_roster, prev_team_net (previous-season based)
  flags      unusual (e.g. a team-season cut short), team_season_games
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import UNUSUAL_TEAM_SEASONS

STYLE = ["pace", "three_rate", "rim_rate", "paint_rate", "mid_rate", "ft_rate", "oreb_pct", "dreb_pct", "ast_rate",
         "stl_rate", "fb_share", "bench_share", "players_used", "top5_share"]
NEUTRAL = ["pace", "three_rate", "rim_rate", "paint_rate", "mid_rate", "ft_rate", "oreb_pct", "dreb_pct", "ast_rate",
           "stl_rate", "fb_share"]
EXEC = ["exec_efg", "exec_tov_pct", "exec_opp_efg", "exec_opp_tov_pct", "exec_dreb_pct"]


def _poss(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.44 * fta


def _counts(ev):
    """Per (game, team) offensive counts from tagged events."""
    e = ev
    sh = e.kind == "shot"
    made = e.made.fillna(False).astype(bool)
    d = pd.DataFrame({
        "game": e.game, "team": e.team,
        "fga": sh, "fgm": sh & made, "fg3a": sh & (e.value == 3), "fg3m": sh & (e.value == 3) & made,
        "rim_a": sh & (e.zone == "rim"), "paint_a": sh & (e.zone == "paint"), "mid_a": sh & (e.zone == "mid"),
        "fta": e.kind == "ft", "oreb": (e.kind == "reb") & (e.reb == "off"), "dreb": (e.kind == "reb") & (e.reb == "def"),
        "tov": e.kind == "to", "ast": e.kind == "ast", "stl": e.kind == "stl",
        "pts": e.pts.fillna(0), "fb_pts": e.pts.fillna(0) * e.fastbreak.astype(bool),
    })
    return d.groupby(["game", "team"]).sum(numeric_only=True)


def _rates(o, d, minutes=None, prefix=""):
    """Style and execution rates for each (game, team) from its offense (o) and its opponent's offense (d)."""
    po = _poss(o.fga, o.oreb, o.tov, o.fta)
    pd_ = _poss(d.fga, d.oreb, d.tov, d.fta)
    poss = (po + pd_) / 2
    r = pd.DataFrame(index=o.index)
    fga = o.fga.where(o.fga > 0)
    if minutes is not None:
        r[prefix + "pace"] = 40 * poss / minutes.where(minutes > 0)
    r[prefix + "three_rate"] = 100 * o.fg3a / fga
    r[prefix + "rim_rate"] = 100 * o.rim_a / fga
    r[prefix + "paint_rate"] = 100 * o.paint_a / fga
    r[prefix + "mid_rate"] = 100 * o.mid_a / fga
    r[prefix + "ft_rate"] = 100 * o.fta / fga
    r[prefix + "oreb_pct"] = 100 * o.oreb / (o.oreb + d.dreb).where((o.oreb + d.dreb) > 0)
    r[prefix + "dreb_pct"] = 100 * o.dreb / (o.dreb + d.oreb).where((o.dreb + d.oreb) > 0)
    r[prefix + "ast_rate"] = 100 * o.ast / o.fgm.where(o.fgm > 0)
    r[prefix + "stl_rate"] = 100 * o.stl / pd_.where(pd_ > 0)
    r[prefix + "fb_share"] = 100 * o.fb_pts / o.pts.where(o.pts > 0)
    return r, poss


def season_team_games(season, data_dir):
    """Team-game rows for one season (conference games that passed the quality checks)."""
    ev = pd.read_csv(data_dir / "events.csv", low_memory=False)
    seg = pd.read_csv(data_dir / "segments.csv")
    for col in ("paint", "fastbreak", "second_chance", "off_turnover", "home"):
        if col in ev:
            ev[col] = ev[col].fillna(False).astype(bool)
    ev = ev[ev.team.notna() & ev.opp.notna()]

    # ---- full-game counts
    o = _counts(ev)
    games_teams = o.index
    opp_of = ev.drop_duplicates(["game", "team"]).set_index(["game", "team"]).opp
    home_of = ev.drop_duplicates(["game", "team"]).set_index(["game", "team"]).home
    d = o.copy()
    d.index = pd.MultiIndex.from_arrays([o.index.get_level_values(0), o.index.map(lambda gt: opp_of.get(gt))])
    d = d.reindex(games_teams)            # opponent's offense, aligned to (game, team)
    mins = seg[seg.n_players >= 0].groupby(["game", "team"]).seconds.sum() / 60
    full, poss = _rates(o, d, minutes=mins.reindex(games_teams))

    out = pd.DataFrame(index=games_teams)
    out["opponent"] = opp_of.reindex(games_teams)
    out["home"] = home_of.reindex(games_teams).astype(bool)
    out["poss"] = poss.round(1)
    out["pts"], out["opp_pts"] = o.pts, d.pts
    out["margin"] = o.pts - d.pts
    out["margin_per100"] = (100 * out.margin / poss.where(poss > 0)).round(2)
    out["win"] = (out.margin > 0).astype(int)
    out = out.join(full)

    # ---- execution (kept apart from style)
    out["exec_efg"] = 100 * (o.fgm + 0.5 * o.fg3m) / o.fga.where(o.fga > 0)
    po, pd_ = _poss(o.fga, o.oreb, o.tov, o.fta), _poss(d.fga, d.oreb, d.tov, d.fta)
    out["exec_tov_pct"] = 100 * o.tov / po.where(po > 0)
    out["exec_opp_efg"] = 100 * (d.fgm + 0.5 * d.fg3m) / d.fga.where(d.fga > 0)
    out["exec_opp_tov_pct"] = 100 * d.tov / pd_.where(pd_ > 0)
    out["exec_dreb_pct"] = 100 * o.dreb / (o.dreb + d.oreb).where((o.dreb + d.oreb) > 0)

    # ---- neutral game state: within 10 points, not the last 2 minutes of the 4th/OT
    margin_home = ev.score_before_home - ev.score_before_away
    neutral = (margin_home.abs() <= 10) & ~((ev.period >= 4) & (ev.clock <= 120))
    on = _counts(ev[neutral]).reindex(games_teams).fillna(0)
    dn = on.copy()
    dn.index = pd.MultiIndex.from_arrays([on.index.get_level_values(0), on.index.map(lambda gt: opp_of.get(gt))])
    dn = dn.reindex(games_teams).fillna(0)
    # neutral minutes: time from each play to the next, counted when the play starts in a neutral state
    evs = ev.sort_values(["game", "elapsed"]).copy()
    evs["dt"] = evs.groupby("game").elapsed.shift(-1) - evs.elapsed
    evs["neutral"] = neutral.reindex(evs.index)
    nmin = (evs[evs.neutral].groupby("game").dt.sum() / 60).clip(lower=0)
    nmin_gt = pd.Series([nmin.get(g, np.nan) for g, _ in games_teams], index=games_teams)
    neu, nposs = _rates(on, dn, minutes=nmin_gt, prefix="")
    neu.columns = [c + "_n" for c in neu.columns]
    out = out.join(neu)
    out["poss_n"] = nposs.round(1)

    # ---- rotation from lineup segments
    seg5 = seg[seg.n_players == 5].copy()
    rot = []
    for (g, t), s in seg5.groupby(["game", "team"]):
        s = s.sort_values(["period", "start"], ascending=[True, False])
        starters = set(s.lineup_key.iloc[0].split(";"))
        pm = {}
        for lk, secs in zip(s.lineup_key, s.seconds):
            for p in lk.split(";"):
                pm[p] = pm.get(p, 0) + secs
        tot = sum(pm.values()) or 1
        top5 = sum(sorted(pm.values(), reverse=True)[:5])
        rot.append(dict(game=g, team=t, bench_share=100 * sum(v for p, v in pm.items() if p not in starters) / tot,
                        players_used=sum(v > 0 for v in pm.values()), top5_share=100 * top5 / tot))
    if rot:
        out = out.join(pd.DataFrame(rot).set_index(["game", "team"]))

    out = out.reset_index()
    dates = ev.drop_duplicates("game").set_index("game").date
    out.insert(0, "season", season)
    out.insert(2, "date", out.game.map(dates))
    out["date_parsed"] = pd.to_datetime(out.date, errors="coerce", format="mixed")
    return out


def add_tournament_flag(df):
    """Third (or later) meeting of the same two teams in a season = conference tournament."""
    df = df.sort_values(["season", "date_parsed", "game"]).copy()
    pair = df.apply(lambda r: "|".join(sorted([r.team, r.opponent])), axis=1)
    first_row = ~df.duplicated(["game"])
    meet = (df[first_row].assign(pair=pair[first_row]).groupby(["season", "pair"]).cumcount() + 1)
    df["meeting"] = df.game.map(dict(zip(df[first_row].game, meet)))
    df["tournament"] = df.meeting >= 3
    return df


def add_within_between(df, cols, weight="poss"):
    for c in cols:
        if c not in df:
            continue
        ok = df[c].notna() & df[weight].gt(0)
        w = df[weight].where(ok, 0)
        num = (df[c].fillna(0) * w).groupby([df.season, df.team]).transform("sum")
        den = w.groupby([df.season, df.team]).transform("sum")
        df[c + "_season"] = (num / den.where(den > 0)).round(3)
        df[c + "_within"] = (df[c] - df[c + "_season"]).round(3)
    return df


def previous_season(season):
    m = re.match(r"^(\d{4})-(\d{2})$", season)
    if not m:
        return None
    y = int(m.group(1)) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def season_player_ratings(data_dir, log=print):
    """RAPM with box-score prior for one season, with each player's floor share (shares sum to 5 per team)."""
    from .players import offense_rows, player_table, team_ratings
    seg = pd.read_csv(data_dir / "segments.csv")
    box = pd.read_csv(data_dir / "player_box.csv") if (data_dir / "player_box.csv").exists() else None
    out, _ = player_table(seg, {}, log=lambda *a: None, box=box)
    tm = out.groupby("team").minutes.transform("sum")
    out["floor_share"] = 5 * out.minutes / tm.where(tm > 0)
    teams = team_ratings(offense_rows(seg))
    return out[["player_key", "team", "minutes", "floor_share", "rapm"]], teams


def add_talent(df, root, seasons, log=print):
    ratings, team_net = {}, {}
    for s in seasons:
        d = root / s
        if (d / "segments.csv").exists():
            log(f"  rating players for {s} (for next season's talent measures)...")
            ratings[s], team_net[s] = season_player_ratings(d)
            ratings[s].to_csv(d / "player_ratings.csv", index=False)
    rows = []
    for (s, t), _ in df.groupby(["season", "team"]):
        prev = previous_season(s)
        r = dict(season=s, team=t, talent_returning=np.nan, returning_min_pct=np.nan,
                 talent_roster=np.nan, prev_team_net=np.nan)
        if prev in ratings and s in ratings:
            pr = ratings[prev][ratings[prev].team == t].set_index("player_key")
            cur = ratings[s][ratings[s].team == t].set_index("player_key")
            ret = pr.index.intersection(cur.index)
            r["talent_returning"] = float((pr.loc[ret, "rapm"] * pr.loc[ret, "floor_share"]).sum())
            r["returning_min_pct"] = float(100 * pr.loc[ret, "floor_share"].sum() / 5)
            prev_r = pr.rapm.reindex(cur.index).fillna(0.0)          # newcomers count as average
            r["talent_roster"] = float((prev_r * cur.floor_share).sum())
            r["prev_team_net"] = team_net[prev].get(t, np.nan)
        rows.append(r)
    tal = pd.DataFrame(rows)
    return df.merge(tal, on=["season", "team"], how="left")


def build_teamgames(root, seasons=None, talent=True, log=print):
    root = Path(root)
    if seasons is None:
        seasons = sorted(p.name for p in root.iterdir() if p.is_dir() and re.match(r"^\d{4}-\d{2}$", p.name)
                         and (p / "events.csv").exists())
    parts = []
    for s in seasons:
        d = root / s
        if not (d / "events.csv").exists():
            log(f"  skipping {s}: no events.csv (run build --season {s})")
            continue
        ev_cols = pd.read_csv(d / "events.csv", nrows=1).columns
        if "zone" not in ev_cols:
            log(f"  skipping {s}: events.csv is from an older build (re-run build --season {s})")
            continue
        log(f"  {s}: reading games...")
        parts.append(season_team_games(s, d))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = add_tournament_flag(df)
    df = add_within_between(df, STYLE + [c + "_n" for c in NEUTRAL])
    if talent:
        df = add_talent(df, root, [s for s in seasons if (root / s / "segments.csv").exists()], log=log)
    df["unusual"] = [UNUSUAL_TEAM_SEASONS.get((t, s), "") for t, s in zip(df.team, df.season)]
    df["team_season_games"] = df.groupby(["season", "team"]).game.transform("nunique")
    front = ["season", "game", "date", "team", "opponent", "home", "tournament", "meeting", "poss", "pts", "opp_pts",
             "margin", "margin_per100", "win"]
    rest = [c for c in df.columns if c not in front and c != "date_parsed"]
    return df[front + rest].sort_values(["season", "date", "game", "team"]).reset_index(drop=True)
