"""Turn segments into lineup tables."""

import re
from collections import Counter, defaultdict

import pandas as pd

from .config import norm
from .pbp import display_name, split_name


def player_key(team, name):
    """Stable key across games: team + surname + first initial."""
    first, last = split_name(name)
    return f"{team}|{norm(last)}|{norm(first)[:1]}"


def segment_rows(games_segments):
    """games_segments: list of (game, segments). Returns one row per team per segment."""
    rows = []
    names = defaultdict(Counter)
    for game, segs in games_segments:
        teams = {"away": game.away_canon, "home": game.home_canon}
        for si, sg in enumerate(segs):
            for side, opp in (("away", "home"), ("home", "away")):
                lineup = sg.lineup[side]
                keys = []
                for n in lineup:
                    k = player_key(teams[side], n)
                    names[k][display_name(n)] += 1
                    keys.append(k)
                rows.append(dict(
                    game=sg.game, seg=si, side=side, date=game.date, period=sg.period, start=sg.start, end=sg.end,
                    team=teams[side], opponent=teams[opp], n_players=len(lineup),
                    lineup_key=";".join(sorted(keys)), seconds=sg.seconds,
                    pts_for=sg.pts[side], pts_against=sg.pts[opp],
                    fga=sg.fga[side], fta=sg.fta[side], oreb=sg.oreb[side], tov=sg.tov[side],
                    opp_fga=sg.fga[opp], opp_fta=sg.fta[opp], opp_oreb=sg.oreb[opp], opp_tov=sg.tov[opp],
                ))
    df = pd.DataFrame(rows)
    display = {k: c.most_common(1)[0][0] for k, c in names.items()}
    return df, display


def lineup_table(seg_df, display, size=5, min_minutes=0.0):
    """Aggregate per team and lineup. size=5 for full lineups; 2/3/4 for combos."""
    df = seg_df[seg_df.n_players == 5].copy()
    team_min = df.groupby("team").seconds.sum() / 60
    if size < 5:
        from itertools import combinations
        exploded = []
        for r in df.itertuples(index=False):
            for combo in combinations(r.lineup_key.split(";"), size):
                d = r._asdict()
                d["lineup_key"] = ";".join(combo)
                exploded.append(d)
        df = pd.DataFrame(exploded)
    sums = ["seconds", "pts_for", "pts_against", "fga", "fta", "oreb", "tov",
            "opp_fga", "opp_fta", "opp_oreb", "opp_tov"]
    g = df.groupby(["team", "lineup_key"])
    out = g[sums].sum()
    out["games"] = g["game"].nunique()
    out = out.reset_index()
    out["minutes"] = out.seconds / 60
    poss_own = out.fga - out.oreb + out.tov + 0.44 * out.fta
    poss_opp = out.opp_fga - out.opp_oreb + out.opp_tov + 0.44 * out.opp_fta
    out["possessions"] = ((poss_own + poss_opp) / 2).round(1)
    out["plus_minus"] = out.pts_for - out.pts_against
    p = out.possessions.where(out.possessions > 0)
    out["off_rtg"] = (100 * out.pts_for / p).round(1)
    out["def_rtg"] = (100 * out.pts_against / p).round(1)
    out["net_rtg"] = (out.off_rtg - out.def_rtg).round(1)
    out["pace_per40"] = (out.possessions / out.minutes.where(out.minutes > 0) * 40).round(1)
    out["share_of_team_min"] = (out.minutes / out.team.map(team_min)).round(3)
    out["lineup"] = out.lineup_key.map(lambda k: " / ".join(sorted(display.get(x, x.split("|")[1]) for x in k.split(";"))))
    out["minutes"] = out.minutes.round(1)
    out = out[out.minutes >= min_minutes]
    cols = ["team", "lineup", "games", "minutes", "share_of_team_min", "possessions", "pts_for",
            "pts_against", "plus_minus", "off_rtg", "def_rtg", "net_rtg", "pace_per40", "lineup_key"]
    return out[cols].sort_values(["net_rtg", "minutes"], ascending=False).reset_index(drop=True)
