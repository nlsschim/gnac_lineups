"""Projected GNAC standings: play out the rest of the conference schedule many times.

Inputs
  * conference games already played this season (from the built segments), with winners;
  * the remaining schedule: data/<season>/schedule.csv (columns home, away) if you provide one, otherwise
    every pair of GNAC teams playing twice, once at each home, minus the meetings already played (third and
    later meetings are treated as the conference tournament and ignored);
  * each team's current opponent-adjusted rating and its uncertainty (from the early-season team model,
    i.e. preseason projection + games so far).

Each simulation draws every team's true strength from its rating range (so a team that is better than its
rating stays better all season), then each remaining game's margin around strength difference + home edge
with game-to-game noise learned from past seasons. Ties in the final standings are broken at random (the
real tiebreakers depend on head-to-head results this doesn't model).

GNAC women's format: top six make the conference tournament, the top two get a first-round bye (override
with tourney_teams / bye_teams if that changes).
"""

import numpy as np
import pandas as pd

from .early import is_gnac_default, team_game_rows
from .players import offense_rows

TOURNEY_TEAMS = 6
BYE_TEAMS = 2


def conference_results(seg, is_gnac=is_gnac_default):
    """One row per GNAC-vs-GNAC game: home, away, points, winner, date; third+ meetings (tournament) dropped."""
    g = team_game_rows(offense_rows(seg))
    g = g[g.team.map(is_gnac) & g.opponent.map(is_gnac)]
    home = g[g.home > 0].set_index("game")
    away = g[g.home < 0].set_index("game")
    both = home.join(away[["team", "pts"]], rsuffix="_away", how="inner")
    out = pd.DataFrame({"game": both.index, "home": both.team, "away": both.team_away,
                        "home_pts": both.pts, "away_pts": both.pts_away}).reset_index(drop=True)
    if "date" in seg:
        d = seg.drop_duplicates("game").set_index("game").date
        out["date"] = pd.to_datetime(out.game.map(d), errors="coerce", format="mixed")
        out = out.sort_values("date")
    pair = out.apply(lambda r: tuple(sorted((r.home, r.away))), axis=1)
    out["meeting"] = pair.groupby(pair).cumcount() + 1
    out = out[out.meeting <= 2].reset_index(drop=True)
    out["home_won"] = out.home_pts > out.away_pts
    return out


def remaining_schedule(teams, played, schedule=None):
    """Remaining (home, away) games: from `schedule` if given (minus games already played), else a double
    round robin minus the meetings already played."""
    done = {}
    for r in played.itertuples():
        done[(r.home, r.away)] = done.get((r.home, r.away), 0) + 1
    if schedule is not None:
        rows = []
        for r in schedule.itertuples():
            k = (r.home, r.away)
            if done.get(k, 0) > 0:
                done[k] -= 1
            elif r.home in teams and r.away in teams:
                rows.append(k)
        return rows
    rows = []
    for h in teams:
        for a in teams:
            if h != a and done.get((h, a), 0) == 0:
                rows.append((h, a))
    return rows


def records(teams, played):
    w = {t: 0 for t in teams}
    l = {t: 0 for t in teams}  # noqa: E741
    for r in played.itertuples():
        if r.home not in w or r.away not in w:
            continue
        win, lose = (r.home, r.away) if r.home_won else (r.away, r.home)
        w[win] += 1
        l[lose] += 1
    return w, l


def simulate(ratings, played, remaining, home_edge, game_sd, n_sims=10000, seed=0,
             tourney_teams=TOURNEY_TEAMS, bye_teams=BYE_TEAMS):
    """ratings: DataFrame index team with net, se_net (per 100 possessions, vs an average GNAC team).
    home_edge: home team's margin advantage per 100; game_sd: sd of a game's margin per 100 around expected.
    Returns one row per team: current record, projected wins/losses, odds."""
    teams = list(ratings.index)
    idx = {t: i for i, t in enumerate(teams)}
    rng = np.random.default_rng(seed)
    n = len(teams)
    w0, l0 = records(teams, played)
    strength = ratings.net.to_numpy(float)[None, :] + rng.standard_normal((n_sims, n)) * ratings.se_net.to_numpy(float)[None, :]
    wins = np.tile(np.array([w0[t] for t in teams], float), (n_sims, 1))
    losses = np.tile(np.array([l0[t] for t in teams], float), (n_sims, 1))
    if remaining:
        h = np.array([idx[x] for x, _ in remaining])
        a = np.array([idx[y] for _, y in remaining])
        margin = strength[:, h] - strength[:, a] + home_edge + rng.standard_normal((n_sims, len(remaining))) * game_sd
        hw = (margin > 0).astype(float)
        np.add.at(wins.T, h, hw.T)
        np.add.at(wins.T, a, (1 - hw).T)
        np.add.at(losses.T, h, (1 - hw).T)
        np.add.at(losses.T, a, hw.T)
    # final place: by wins, ties broken at random
    key = wins + rng.random((n_sims, n)) * 0.5
    place = (-key).argsort(axis=1).argsort(axis=1) + 1
    games_left = {t: 0 for t in teams}
    for x, y in remaining:
        games_left[x] += 1
        games_left[y] += 1
    out = pd.DataFrame({
        "team": teams, "rating": ratings.net.to_numpy(float), "rating_se": ratings.se_net.to_numpy(float),
        "wins": [w0[t] for t in teams], "losses": [l0[t] for t in teams], "games_left": [games_left[t] for t in teams],
        "proj_wins": wins.mean(0), "proj_losses": losses.mean(0),
        "wins_lo": np.percentile(wins, 10, axis=0), "wins_hi": np.percentile(wins, 90, axis=0),
        "p_first": 100 * (place == 1).mean(0), "p_bye": 100 * (place <= bye_teams).mean(0),
        "p_tourney": 100 * (place <= tourney_teams).mean(0), "avg_place": place.mean(0)})
    return out.sort_values(["proj_wins", "rating"], ascending=False).reset_index(drop=True)


def project_standings(seg, team_weekly, cal, schedule=None, is_gnac=is_gnac_default, n_sims=10000, weekly_sims=3000,
                      tourney_teams=TOURNEY_TEAMS, bye_teams=BYE_TEAMS):
    """Projected standings now and as of each weekly cutoff in team_weekly (from early.early_season).
    cal: early-season calibration (noise_var per possession, home edge per side per 100). Returns
    (standings now, weekly odds table, played conference games)."""
    played_all = conference_results(seg, is_gnac)
    poss_game = float(team_game_rows(offense_rows(seg)).poss.median()) if len(seg) else 70.0
    game_sd = float(np.sqrt(2 * cal["noise_var"] / poss_game))   # margin per 100: two offenses' noise
    home_edge = 2 * float(cal["home"])                           # +h for the home offense, -h for the away one
    tw = team_weekly[team_weekly.gnac]
    weeks = sorted(tw.week.unique())
    teams = sorted(tw.team.unique())
    hist = []
    now = None
    for i, wk in enumerate(weeks):
        cut = pd.Timestamp(wk)
        played = played_all[played_all.date <= cut] if "date" in played_all else played_all
        rt = tw[tw.week == wk].set_index("team").reindex(teams)[["net", "se_net"]].fillna({"net": 0.0, "se_net": 8.0})
        last = i == len(weeks) - 1
        rem = remaining_schedule(teams, played, schedule)
        st = simulate(rt, played, rem, home_edge, game_sd, n_sims if last else weekly_sims, seed=i,
                      tourney_teams=tourney_teams, bye_teams=bye_teams)
        hist.append(st.assign(week=wk))
        if last:
            now = st
    info = dict(game_sd=game_sd, home_edge=home_edge, poss_game=poss_game, tourney_teams=tourney_teams,
                bye_teams=bye_teams, conference_games=len(played_all),
                schedule="schedule.csv" if schedule is not None else "double round robin")
    return now, pd.concat(hist, ignore_index=True), played_all, info
