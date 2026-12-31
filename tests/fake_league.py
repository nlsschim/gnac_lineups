"""Synthetic league of lineup segments with known player offense/defense values."""
import numpy as np
import pandas as pd


def league(n_teams=10, roster=11, games_per_pair=2, seed=0, sd=6.0, home=3.0, names=None, team_sd=0.0,
           values=None):
    rng = np.random.default_rng(seed)
    teams = list(names) if names else [f"T{i}" for i in range(n_teams)]
    keys = {t: [f"{t}|p{j}|x" for j in range(roster)] for t in teams}
    # optional team-wide strength shared by every player on a team (per player, per 100)
    t_o = {t: rng.normal(0, team_sd / 2) for t in teams}
    t_d = {t: rng.normal(0, team_sd / 2) for t in teams}
    ind_o = {k: rng.normal(0, sd / 2) for t in teams for k in keys[t]}
    ind_d = {k: rng.normal(0, sd / 2) for t in teams for k in keys[t]}
    o = {k: ind_o[k] + t_o[t] for t in teams for k in keys[t]}
    d = {k: ind_d[k] + t_d[t] for t in teams for k in keys[t]}
    if values is not None:          # caller-supplied true values {key: (o, d)} (e.g. players carried across seasons)
        o = {k: values[k][0] for k in o}
        d = {k: values[k][1] for k in d}
        ind_o, ind_d = dict(o), dict(d)
        t_o = t_d = {t: 0.0 for t in teams}
    # minutes weights: starters play more
    wts = np.array([5, 5, 4.5, 4.5, 4, 3, 2.5, 2, 1.2, 0.8, 0.5])[:roster]
    wts = wts / wts.sum()
    rows = []
    gid = 0
    for _ in range(games_per_pair):
        for i, a in enumerate(teams):
            for b in teams[i + 1:]:
                for away, hm in ((a, b), (b, a)):
                    gid += 1
                    for s in range(22):  # segments per game
                        lu = {t: list(rng.choice(keys[t], 5, replace=False, p=wts)) for t in (away, hm)}
                        secs = 2400 / 22
                        poss = 70 * secs / 2400
                        out = {}
                        for side, t, opp in (("away", away, hm), ("home", hm, away)):
                            mu = 100 + sum(o[k] for k in lu[t]) - sum(d[k] for k in lu[opp]) + (home if side == "home" else -home) / 2
                            pts = rng.poisson(max(mu, 1) / 100 * poss)
                            out[side] = pts
                        for side, t, opp in (("away", away, hm), ("home", hm, away)):
                            os_ = "home" if side == "away" else "away"
                            fga = poss  # makes possession estimate = poss
                            rows.append(dict(game=f"g{gid}", seg=s, side=side, period=1 + s // 6, start=0, end=0,
                                             team=t, opponent=opp, n_players=5, lineup_key=";".join(sorted(lu[t])),
                                             seconds=secs, pts_for=out[side], pts_against=out[os_],
                                             fga=fga, fta=0, oreb=0, tov=0, opp_fga=fga, opp_fta=0, opp_oreb=0, opp_tov=0))
    seg = pd.DataFrame(rows)
    truth = pd.DataFrame({"player_key": list(o), "o_true": list(o.values()), "d_true": [d[k] for k in o]})
    truth["true"] = truth.o_true + truth.d_true
    truth["individual"] = [ind_o[k] + ind_d[k] for k in o]              # value vs her own teammates' level
    truth["team_part"] = [t_o[k.split("|")[0]] + t_d[k.split("|")[0]] for k in o]
    return seg, truth


def box_for(seg, truth, seed=0, style_sd=1.0):
    """Synthetic per-player, per-game box counts. Rates per 100 possessions on the floor depend
    partly on true value plus a player-specific style term unrelated to value."""
    rng = np.random.default_rng(seed)
    t = truth.set_index("player_key")
    keys = list(t.index)
    style = {k: rng.normal(0, style_sd, 11) for k in keys}
    o, d = t.o_true, t.d_true
    base = lambda k: dict(  # noqa: E731
        pts=20 + 1.5 * o[k] + 3 * style[k][0], fga=16 + 0.5 * o[k] + 2 * style[k][1], fg3a=5 + 2 * style[k][2],
        fta=5 + 0.3 * o[k] + style[k][3], ast=4 + 0.5 * o[k] + style[k][4], tov=3 - 0.3 * o[k] + 0.6 * style[k][5],
        oreb=2.5 + style[k][6], dreb=7 + 0.4 * d[k] + style[k][7], stl=2 + 0.3 * d[k] + 0.5 * style[k][8],
        blk=1 + 0.2 * d[k] + 0.5 * style[k][9], pf=4 - 0.2 * d[k] + 0.5 * style[k][10])
    rates = {k: base(k) for k in keys}
    poss = {}
    for r in seg.itertuples():
        p = r.fga  # fake segments: fga == possessions
        for k in r.lineup_key.split(";"):
            poss[(r.game, k)] = poss.get((r.game, k), 0.0) + p
    rows = []
    for (g, k), p in poss.items():
        row = dict(game=g, team=k.split("|")[0], player_key=k)
        for s, rate in rates[k].items():
            row[s] = rng.poisson(max(rate, 0.1) * p / 100)
        row.update(fgm=0, fg3m=0, ftm=0)
        rows.append(row)
    return pd.DataFrame(rows)


def multi_season(n_seasons=5, seed=0, keep=0.75, sd=6.0, turnover=0.3, games_per_pair=1, team_sd=0.0,
                 return_next=False):
    """Several seasons with persistent players: each season a share `turnover` of players are replaced by
    newcomers (new keys), and returning players' true values drift: v_next = keep*v + noise."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    roster = {t: [f"{t}|p{j}|x" for j in range(11)] for t in teams}
    # lasting program strength, shared by every player a program has (recruiting, coaching)
    prog = {t: (rng.normal(0, team_sd / 2), rng.normal(0, team_sd / 2)) for t in teams}
    vals = {k: (prog[t][0] + rng.normal(0, sd / 2), prog[t][1] + rng.normal(0, sd / 2)) for t in teams for k in roster[t]}
    out, newid = [], 100
    noise = sd / 2 * np.sqrt(1 - keep ** 2)
    for s in range(n_seasons):
        # league() expects keys T|p<j>|x for j < 11: map this season's roster onto those slots
        slot_vals = {f"{t}|p{j}|x": vals[roster[t][j]] for t in teams for j in range(11)}
        seg, truth = league(games_per_pair=games_per_pair, seed=seed * 100 + s, values=slot_vals)
        rename = {f"{t}|p{j}|x": roster[t][j] for t in teams for j in range(11)}
        seg["lineup_key"] = seg.lineup_key.map(lambda lk: ";".join(sorted(rename[p] for p in lk.split(";"))))
        # game dates through the season, in game order (needed to replay a season week by week)
        order = {g: i for i, g in enumerate(dict.fromkeys(seg.game))}
        start = pd.Timestamp(year=2021 + s, month=11, day=1)
        seg["date"] = seg.game.map(lambda g: (start + pd.Timedelta(days=order[g] * 120 // max(len(order), 1))).strftime("%m/%d/%y"))
        seg["game"] = f"s{s}_" + seg.game
        truth["player_key"] = truth.player_key.map(rename)
        truth["true"] = truth.o_true + truth.d_true
        out.append((seg, truth))
        for t in teams:                 # next season: drift, plus turnover
            for j in range(11):
                k = roster[t][j]
                if rng.random() < turnover:
                    newid += 1
                    nk = f"{t}|n{newid}|x"
                    roster[t][j] = nk
                    vals[nk] = (prog[t][0] + rng.normal(0, sd / 2), prog[t][1] + rng.normal(0, sd / 2))
                else:
                    o, d = vals[k]
                    vals[k] = (prog[t][0] + keep * (o - prog[t][0]) + rng.normal(0, noise),
                               prog[t][1] + keep * (d - prog[t][1]) + rng.normal(0, noise))
    if return_next:      # next season's rosters and true values (to simulate the season in progress)
        return out, {k: vals[k] for t in teams for k in roster[t]}
    return out


def _play(away, hm, keys, o, d, wts, rng, home, game, date, n_seg=22):
    rows = []
    for s in range(n_seg):
        lu = {t: list(rng.choice(keys[t], 5, replace=False, p=wts[t])) for t in (away, hm)}
        secs = 2400 / n_seg
        poss = 70 * secs / 2400
        out = {}
        for side, t, opp in (("away", away, hm), ("home", hm, away)):
            mu = 100 + sum(o[k] for k in lu[t]) - sum(d[k] for k in lu[opp]) + (home if side == "home" else -home) / 2
            out[side] = rng.poisson(max(mu, 1) / 100 * poss)
        for side, t, opp in (("away", away, hm), ("home", hm, away)):
            os_ = "home" if side == "away" else "away"
            rows.append(dict(game=game, seg=s, side=side, period=1 + s // 6, start=0, end=0, team=t, opponent=opp,
                             n_players=5, lineup_key=";".join(sorted(lu[t])), seconds=secs, pts_for=out[side],
                             pts_against=out[os_], fga=poss, fta=0, oreb=0, tov=0, opp_fga=poss, opp_fta=0,
                             opp_oreb=0, opp_tov=0, date=date))
    return rows


def nonconf_season(values, seed=0, n_opp=24, games_per_team=8, opp_mean=-8.0, opp_sd=8.0, home=3.0,
                   start="2025-11-03"):
    """The early part of a season: every GNAC team (keys/true values in `values`, e.g. from
    multi_season(return_next=True)) plays `games_per_team` non-conference games, about two a week, against
    opponents N0.. whose team strength (net per 100, vs an average GNAC team) is drawn
    from Normal(opp_mean, opp_sd). Returns (segments, truth with player and team values)."""
    rng = np.random.default_rng(seed)
    gnac = sorted({k.split("|")[0] for k in values})
    opps = [f"N{i}" for i in range(n_opp)]
    keys = {t: sorted(k for k in values if k.split("|")[0] == t) for t in gnac}
    o = {k: v[0] for k, v in values.items()}
    d = {k: v[1] for k, v in values.items()}
    opp_strength = {}
    for t in opps:
        keys[t] = [f"{t}|q{j}|x" for j in range(11)]
        s = rng.normal(opp_mean, opp_sd)          # team net per 100: split evenly over offense and defense
        opp_strength[t] = s
        for k in keys[t]:
            o[k] = s / 10 + rng.normal(0, 2)
            d[k] = s / 10 + rng.normal(0, 2)
    base = np.array([5, 5, 4.5, 4.5, 4, 3, 2.5, 2, 1.2, 0.8, 0.5, 0.4, 0.3, 0.2, 0.2])
    wts = {}
    for t, ks in keys.items():
        w = base[:len(ks)] if len(ks) <= len(base) else np.r_[base, np.full(len(ks) - len(base), 0.2)]
        wts[t] = w / w.sum()
    rows, gid = [], 0
    day0 = pd.Timestamp(start)
    for g in range(games_per_team):
        opp_order = rng.permutation(opps)
        for i, t in enumerate(gnac):
            gid += 1
            opp = opp_order[i % len(opps)]
            away, hm = (t, opp) if rng.random() < 0.5 else (opp, t)
            date = (day0 + pd.Timedelta(days=int(g * 3.5) + int(rng.integers(0, 3)))).strftime("%m/%d/%y")
            rows += _play(away, hm, keys, o, d, wts, rng, home, f"nc{gid}", date)
    seg = pd.DataFrame(rows)
    truth = pd.DataFrame({"player_key": list(o), "o_true": list(o.values()), "d_true": [d[k] for k in o]})
    truth["true"] = truth.o_true + truth.d_true
    truth["team"] = truth.player_key.map(lambda k: k.split("|")[0])
    return seg, truth, opp_strength


def team_games_sim(seed=0, n_seasons=5, noncon_games=0, n_opp=24, prog_sd=1.0, season_sd=0.6):
    """Team-game rows (one per team per game, that team on offense) with every stat `teamtrends` models.
    Each stat = league level + home + offense effect + defense effect + noise; effects are program + season.
    Offensive rating is built from the four factors. Returns (rows, truth per team-season per stat)."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    spec = {  # stat: (league level, effect scale, per-game noise at 70 possessions)
        "exec_efg": (48, 2.5, 6), "exec_tov_pct": (19, 1.8, 4.5), "oreb_pct": (30, 3.0, 8), "ft_rate": (30, 4.0, 12),
        "fouls100": (25, 2.0, 5), "three_rate_n": (35, 4.0, 7), "rim_rate_n": (30, 3.0, 7), "mid_rate_n": (20, 2.5, 6),
        "pace_n": (70, 2.0, 3)}
    prog = {(s, t, side): rng.normal(0, prog_sd * spec[s][1]) for s in spec for t in teams for side in ("o", "d")}
    rows, truth, gid = [], [], 0
    seasons = [f"{2020 + k}-{(21 + k) % 100:02d}" for k in range(n_seasons + (1 if noncon_games else 0))]
    for si, season in enumerate(seasons):
        eff = {(s, t, side): prog[(s, t, side)] + rng.normal(0, season_sd * spec[s][1])
               for s in spec for t in teams for side in ("o", "d")}
        if si < n_seasons:
            sched = [(a, b) for a in teams for b in teams if a != b]
        else:
            opps = [f"N{i}" for i in range(n_opp)]
            for s in spec:
                for t in opps:
                    eff[(s, t, "o")] = rng.normal(-0.5 * spec[s][1], spec[s][1])
                    eff[(s, t, "d")] = rng.normal(0.5 * spec[s][1], spec[s][1])
            sched = []
            for g in range(noncon_games):
                perm = rng.permutation(opps)
                for i, t in enumerate(teams):
                    sched.append((t, perm[i]) if rng.random() < .5 else (perm[i], t))
        for k, (a, b) in enumerate(sched):
            gid += 1
            poss = rng.normal(70, 5)
            pace = spec["pace_n"][0] + eff[("pace_n", a, "o")] + eff[("pace_n", b, "o")] + rng.normal(0, 3)
            for off, de, hm in ((a, b, True), (b, a, False)):
                r = dict(season=season, game=f"g{gid}", date=f"2025-{11 + k // 400:02d}-{1 + k % 28:02d}", team=off,
                         opponent=de, home=hm, tournament=False, poss=poss, poss_n=0.8 * poss, pace_n=pace)
                for s, (lvl, _, sd) in spec.items():
                    if s == "pace_n":
                        continue
                    r[s] = lvl + (0.5 if hm else -0.5) + eff[(s, off, "o")] + eff[(s, de, "d")] + rng.normal(0, sd)
                r["off_rtg"] = (100 + 1.6 * (r["exec_efg"] - 48) - 1.3 * (r["exec_tov_pct"] - 19)
                                + 0.35 * (r["oreb_pct"] - 30) + 0.15 * (r["ft_rate"] - 30) + rng.normal(0, 4))
                rows.append(r)
        for t in {t for (_, t, _) in eff}:
            for s in spec:
                truth.append(dict(season=season, team=t, stat=s, off_true=eff[(s, t, "o")], def_true=eff[(s, t, "d")]))
    return pd.DataFrame(rows), pd.DataFrame(truth)


def momentum_sim(seed=0, n_seasons=8, n_teams=10, team_sd=6.0, home=3.0, noise=13.0, bounce=0.0, form_sd=0.0,
                 form_rho=0.8, n_nonconf=4, start="2018-11-05"):
    """Game results for the momentum analysis (one row per team per game, in momentum.finish_table form).
    Each season: team strengths ~ Normal(0, team_sd) points; a few non-conference games, then a double round
    robin. Points margin = strength difference + home edge + noise (sd `noise`), plus optional momentum:
      bounce   points added to a team's next game after a loss (negative = losses linger);
      form     an AR(1) strength drift over each team's games (sd form_sd, persistence form_rho)."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    rows, gid = [], 0
    for si in range(n_seasons):
        season = f"{2018 + si}-{(19 + si) % 100:02d}"
        r = {t: rng.normal(0, team_sd) for t in teams}
        sched = []
        opps = [f"N{si}_{j}" for j in range(12)]
        for t in opps:
            r[t] = rng.normal(-8, 6)
        for _ in range(n_nonconf):
            perm = rng.permutation(opps)
            sched.append([(t, perm[i]) if rng.random() < .5 else (perm[i], t) for i, t in enumerate(teams)])
        pairs = [(a, b) for a in teams for b in teams if a != b]
        rng.shuffle(pairs)
        # spread the round robin over ~18 game days, each team about once per day
        days = [[] for _ in range(2 * (n_teams - 1))]
        for a, b in pairs:
            for dlist in days:
                busy = {x for g in dlist for x in g}
                if a not in busy and b not in busy:
                    dlist.append((a, b))
                    break
            else:
                days.append([(a, b)])
        sched += days
        lost_last = {t: False for t in r}
        form = {t: 0.0 for t in r}
        day0 = pd.Timestamp(start) + pd.DateOffset(years=si)
        for di, games in enumerate(sched):
            date = day0 + pd.Timedelta(days=int(di * 3.5))
            for t in teams:
                form[t] = form_rho * form[t] + np.sqrt(1 - form_rho ** 2) * rng.normal(0, form_sd) if form_sd else 0.0
            for hm, aw in games:
                gid += 1
                m = (r[hm] + form.get(hm, 0) + (bounce if lost_last[hm] else 0)) - \
                    (r[aw] + form.get(aw, 0) + (bounce if lost_last[aw] else 0)) + home + rng.normal(0, noise)
                poss = rng.normal(70, 4)
                base = rng.normal(70, 6)
                ph, pa = int(round(base + m / 2)), int(round(base - m / 2))
                if ph == pa:
                    ph += 1 if m >= 0 else -1
                lost_last[hm], lost_last[aw] = ph < pa, pa < ph
                for t, o, h, pf, pg in ((hm, aw, 1.0, ph, pa), (aw, hm, -1.0, pa, ph)):
                    rows.append(dict(season=season, game=f"g{gid}", date=date, team=t, opponent=o, home=h,
                                     pts=pf, pts_against=pg, poss=poss, poss_against=poss))
    return pd.DataFrame(rows)


def runs_sim(seed=0, n_seasons=3, n_teams=10, team_sd=8.0, response=0.0, team_response_sd=0.0, trailing=0.0,
             run=8, poss_sec=17.0, timeout_p=0.5, timeout_bonus=0.0, start="2018-11-05"):
    """Play-by-play events (events.csv form, plus season) for the run-response analysis. Double round robin per
    season; possessions alternate, ~70 each per game. Each possession scores 0, 2 or 3; expected points
    0.9 + (strength difference per 100)/200, plus optional effects:
      response           points added over the 7 possessions after the opponent reaches `run` unanswered;
      team_response_sd   per-team version of that (fixed across seasons: a real trait);
      trailing           expected points per possession added while trailing by 8+ (a score effect);
      timeout_bonus      extra points over the 7 possessions when a timeout is called after a run.
    Team strength is fixed per season (not redrawn), so team effects can be compared across seasons."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    resp = {t: response + rng.normal(0, team_response_sd) for t in teams}
    rows, gid = [], 0
    for si in range(n_seasons):
        season = f"{2018 + si}-{(19 + si) % 100:02d}"
        strength = {t: rng.normal(0, team_sd) for t in teams}
        day0 = pd.Timestamp(start) + pd.DateOffset(years=si)
        pairs = [(a, b) for a in teams for b in teams if a != b]
        rng.shuffle(pairs)
        for gi, (hm, aw) in enumerate(pairs):
            gid += 1
            g = f"S{si}G{gid}"
            date = (day0 + pd.Timedelta(days=int(gi // (n_teams // 2) * 3.5))).strftime("%m/%d/%Y")
            score = {hm: 0, aw: 0}
            unans = {hm: 0, aw: 0}
            boost = {hm: [], aw: []}
            off = hm if rng.random() < .5 else aw
            t = 0.0
            while t < 2400:
                de = aw if off == hm else hm
                ep = 0.9 + (strength[off] - strength[de] + (3 if off == hm else -3)) / 200
                if score[off] - score[de] <= -8:
                    ep += trailing
                if boost[off]:
                    ep += boost[off].pop(0)
                p3 = 0.12
                p2 = min(max((ep - 3 * p3) / 2, 0.02), 0.9)
                u = rng.random()
                pts = 3 if u < p3 else (2 if u < p3 + p2 else 0)
                per = min(int(t // 600) + 1, 4)
                base = dict(game=g, date=date, period=per, clock=int(600 - (t - 600 * (per - 1))), elapsed=round(t, 1),
                            team=off, opp=de, home=off == hm, kind="shot", made=pts > 0, value=pts if pts else 2, reb="",
                            pts=pts, season=season)
                rows.append(base)
                if pts:
                    score[off] += pts
                    unans[off] = 0
                    before = unans[de]
                    unans[de] += pts
                    if before < run <= unans[de]:
                        extra = resp[de]
                        if rng.random() < timeout_p:
                            rows.append(dict(base, kind="timeout", team=de, opp=off, home=de == hm, made=None, value=0,
                                             pts=0, elapsed=round(t + 1, 1)))
                            extra += timeout_bonus
                        boost[de] = [extra / 7] * 7
                else:
                    rows.append(dict(base, kind="reb", team=de, opp=off, home=de == hm, made=None, value=0, reb="def", pts=0))
                t += rng.exponential(poss_sec)
                off = de
    return pd.DataFrame(rows)


def possession_sim(seed=0, n_seasons=3, n_teams=10, team_sd=8.0, game_sd=4.0, memory=0.0, steal_edge_sd=0.0,
                   lapse_sd=0.0, ato_sd=0.0, to_rate=0.18, steal_share=0.5, timeout_p=0.08, start="2018-11-05"):
    """Play-by-play events (events.csv form, plus season) built possession by possession. Expected points per
    possession (per 100, then /100): league base by how it started (after a steal 115, after a defensive
    rebound 98, after an opponent score 92, dead-ball turnover 95, start of period 95) + offense - defense
    strength (team_sd, per season) + a game-level offset (game_sd, the same for every possession of that team
    in that game: "a hot night", no sequence effect), plus optional planted effects:
      memory          per 100 added when the team scored on its own previous possession;
      steal_edge_sd   per-team extra after steals (fixed across seasons);
      lapse_sd        per-team extra conceded on the possession right after the team scores;
      ato_sd          per-team extra after its own timeout (timeouts called with prob timeout_p after an
                      opponent score)."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    base = {"after a steal": 115, "after defensive rebound": 98, "after opponent score": 92,
            "after dead-ball turnover": 95, "start of period": 95}
    steal_edge = {t: rng.normal(0, steal_edge_sd) if steal_edge_sd else 0.0 for t in teams}
    lapse = {t: rng.normal(0, lapse_sd) if lapse_sd else 0.0 for t in teams}
    ato = {t: rng.normal(0, ato_sd) if ato_sd else 0.0 for t in teams}

    def make_prob(e):
        e = min(max(e, 0.05), 2.2)
        return (2.875 - np.sqrt(2.875 ** 2 - 4 * 0.575 * e)) / (2 * 0.575)

    rows, gid = [], 0
    for si in range(n_seasons):
        season = f"{2018 + si}-{(19 + si) % 100:02d}"
        off_s = {t: rng.normal(0, team_sd / 2) for t in teams}
        def_s = {t: rng.normal(0, team_sd / 2) for t in teams}
        day0 = pd.Timestamp(start) + pd.DateOffset(years=si)
        pairs = [(a, b) for a in teams for b in teams if a != b]
        rng.shuffle(pairs)
        for gi, (hm, aw) in enumerate(pairs):
            gid += 1
            g = f"S{si}G{gid}"
            date = (day0 + pd.Timedelta(days=int(gi // (n_teams // 2) * 3.5))).strftime("%m/%d/%Y")
            night = {hm: rng.normal(0, game_sd), aw: rng.normal(0, game_sd)}
            for per in range(1, 5):
                t = 600.0 * (per - 1)
                off = hm if rng.random() < .5 else aw
                st = "start of period"
                prev_scored = {hm: False, aw: False}
                while t < 600.0 * per - 5:
                    de = aw if off == hm else hm

                    def ev(kind, team, **kw):
                        d = dict(game=g, date=date, period=per, clock=int(600 * per - t), elapsed=round(t, 1), team=team,
                                 opp=aw if team == hm else hm, home=team == hm, kind=kind, made=None, value=0, reb="", pts=0,
                                 season=season)
                        d.update(kw)
                        rows.append(d)
                    took_to = False
                    if st == "after opponent score" and rng.random() < timeout_p:
                        ev("timeout", off)
                        took_to = True
                    e100 = base[st] + off_s[off] - def_s[de] + night[off] + (3 if off == hm else -3)
                    if prev_scored[off]:
                        e100 += memory
                    if st == "after a steal":
                        e100 += steal_edge[off]
                    if st == "after opponent score":
                        e100 += lapse[de]
                    if took_to:
                        e100 += ato[off]
                    e = e100 / 100
                    t += rng.exponential(6)
                    if rng.random() < to_rate:
                        ev("to", off)
                        if rng.random() < steal_share:
                            ev("stl", de)
                            nxt = "after a steal"
                        else:
                            nxt = "after dead-ball turnover"
                        scored = False
                    else:
                        q = make_prob(e / (1 - to_rate))
                        scored = False
                        for attempt in range(4):
                            val = 3 if rng.random() < 0.3 else 2
                            if rng.random() < q:
                                ev("shot", off, made=True, value=val, pts=val)
                                scored = True
                                break
                            ev("shot", off, made=False, value=val)
                            t += rng.exponential(3)
                            if rng.random() < 0.25 and attempt < 3:
                                ev("reb", off, reb="off")
                                continue
                            ev("reb", de, reb="def")
                            break
                        nxt = "after opponent score" if scored else "after defensive rebound"
                    prev_scored[off] = scored
                    t += rng.exponential(9)
                    st = nxt
                    off = de
    return pd.DataFrame(rows)