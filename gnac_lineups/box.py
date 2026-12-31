"""Per-player, per-game box score counts derived from the play-by-play.

Built from the parsed events rather than the box score table, because play-by-play wording is
more consistent across schools' sites than box score column layouts. Assists, steals and blocks
appear either as their own line ("ASSIST by X") or inline ("made layup, assisted by X"); inline
credits are only used when no separate line for that player and stat exists at the same clock.
"""

from collections import defaultdict

from .aggregate import player_key
from .config import norm

STATS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "tov", "stl", "blk", "pf"]


def game_box(game, game_id=None):
    """Return {(side, player name): {stat: count}} for one parsed game."""
    gid = game_id or game.source
    teams = {"away": game.away_canon, "home": game.home_canon}
    box = defaultdict(lambda: dict.fromkeys(STATS, 0))
    credited = set()          # (clock, period, side, name, stat) from stand-alone lines

    # stand-alone assist/steal/block lines first, so inline mentions can be de-duplicated
    for e in game.events:
        if e.play.kind in ("ast", "stl", "blk") and e.play.players:
            p = e.play.players[0]
            credited.add((e.period, e.clock, p.team, p.name, e.play.kind))

    def add(p, stat, n=1):
        box[(p.team, p.name)][stat] += n

    for e in game.events:
        pl = e.play
        if not pl.players:
            continue
        p0 = pl.players[0]
        text = " " + norm(e.text) + " "
        others = pl.players[1:]
        if pl.kind == "shot":
            add(p0, "fga")
            if pl.value == 3:
                add(p0, "fg3a")
            if pl.made:
                add(p0, "fgm")
                add(p0, "pts", pl.value)
                if pl.value == 3:
                    add(p0, "fg3m")
            for q in others:
                if q.team == p0.team and pl.made and " assist" in text:
                    stat = "ast"
                elif q.team != p0.team and not pl.made and " block" in text:
                    stat = "blk"
                else:
                    continue
                if (e.period, e.clock, q.team, q.name, stat) not in credited:
                    add(q, stat)
        elif pl.kind == "ft":
            add(p0, "fta")
            if pl.made:
                add(p0, "ftm")
                add(p0, "pts")
        elif pl.kind == "reb":
            if pl.reb == "off":
                add(p0, "oreb")
            elif pl.reb == "def":
                add(p0, "dreb")
        elif pl.kind == "to":
            add(p0, "tov")
            for q in others:
                if q.team != p0.team and " steal" in text and (e.period, e.clock, q.team, q.name, "stl") not in credited:
                    add(q, "stl")
        elif pl.kind in ("ast", "stl", "blk"):
            add(p0, pl.kind)
        elif pl.kind == "foul":
            add(p0, "pf")

    rows = []
    for (side, name), counts in box.items():
        rows.append(dict(game=gid, team=teams[side], player_key=player_key(teams[side], name), **counts))
    return rows


def team_totals(rows):
    """Sum a game's player rows by team (for checking against the official box score)."""
    tot = defaultdict(lambda: dict.fromkeys(STATS, 0))
    for r in rows:
        for s in STATS:
            tot[r["team"]][s] += r[s]
    return dict(tot)
