import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fake_sidearm import render, simulate  # noqa: E402
from gnac_lineups import build_segments, lineup_table, parse_game, segment_rows  # noqa: E402
from gnac_lineups.pbp import NameMatcher, Player, classify  # noqa: E402


def recovered(sim, style, numbers=False, dup=False):
    g = parse_game(render(sim, style, numbers, dup), f"fake-{style}")
    segs, issues = build_segments(g)
    secs, pm = defaultdict(float), defaultdict(int)
    for s in segs:
        for side, opp in (("away", "home"), ("home", "away")):
            key = (side, tuple(sorted(s.lineup[side])))
            secs[key] += s.seconds
            pm[key] += s.pts[side] - s.pts[opp]
    return g, segs, issues, secs, pm


def truth(sim):
    tn = lambda p: f"{p[1]}, {p[0]}"  # noqa: E731  box-score name format
    secs = {(s, tuple(sorted(tn(p) for p in lu))): v for (s, lu), v in sim["truth_secs"].items()}
    pm = {(s, tuple(sorted(tn(p) for p in lu))): v for (s, lu), v in sim["truth_pm"].items()}
    return secs, pm


@pytest.mark.parametrize("style", ["modern", "legacy"])
@pytest.mark.parametrize("seed", range(8))
def test_exact_recovery(style, seed):
    sim = simulate(seed)
    g, segs, issues, secs, pm = recovered(sim, style)
    tsecs, tpm = truth(sim)
    assert (g.away_pts, g.home_pts) == (sim["score"]["away"], sim["score"]["home"])
    assert not [i for i in issues if "not on floor" in i or "on floor" in i], issues[:5]
    for side in ("away", "home"):
        assert sum(v for (s, _), v in secs.items() if s == side) == 2400
    assert {k: v for k, v in secs.items() if v} == {k: v for k, v in tsecs.items() if v}
    assert {k: v for k, v in pm.items() if v} == {k: v for k, v in tpm.items() if v}


@pytest.mark.parametrize("seed", range(8))
def test_missing_quarter_break_subs(seed):
    """Logs that skip subs between quarters: inference should still get most minutes right."""
    sim = simulate(seed, omit_break_subs=True)
    _, _, _, secs, _ = recovered(sim, "modern")
    tsecs, _ = truth(sim)
    right = sum(min(v, secs.get(k, 0)) for k, v in tsecs.items())
    assert right / 4800 > 0.9


def test_classify_variants():
    ps = [Player("home", "Oaster, Avery"), Player("home", "Wagner, Harper"), Player("away", "Sanz, Riley")]
    m = NameMatcher(ps)
    c = classify("Harper Wagner enters the game for Avery Oaster.", m)
    assert c.kind == "sub" and [p.name for p in c.sub_in] == ["Wagner, Harper"] and [p.name for p in c.sub_out] == ["Oaster, Avery"]
    assert classify("SUB OUT by OASTER,AVERY", m).sub_out[0].name == "Oaster, Avery"
    c = classify("GOOD! 3PTR by SANZ,RILEY", m)
    assert (c.kind, c.made, c.value) == ("shot", True, 3)
    c = classify("Riley Sanz missed free throw.", m)
    assert (c.kind, c.made) == ("ft", False)
    assert classify("REBOUND DEADB by TEAM", m).reb == "dead"
    assert classify("A. Oaster offensive rebound", m).players[0].name == "Oaster, Avery"
    assert classify("TIMEOUT 30SEC by TEAM", m).kind == "timeout"
    assert classify("Wagner turnover (traveling)", m).kind == "to"


def test_aggregate_runs():
    games = []
    for seed in range(3):
        sim = simulate(seed)
        g = parse_game(render(sim, "modern"), f"g{seed}")
        segs, _ = build_segments(g, f"g{seed}")
        games.append((g, segs))
    df, disp = segment_rows(games)
    t = lineup_table(df, disp, 5)
    assert abs(t.minutes.sum() - 3 * 2 * 40) < 1
    assert set(t.team) == {"Western Oregon", "Saint Martin's"}
    assert t.lineup.str.count("/").eq(4).all()
    t3 = lineup_table(df, disp, 3)
    assert len(t3) > len(t)


@pytest.mark.parametrize("seed", range(6))
def test_jersey_numbers_in_names_and_pbp(seed):
    """Player cells like '33 Garrison, Aspen' and a jersey column in the PBP table."""
    sim = simulate(seed)
    g, segs, issues, secs, pm = recovered(sim, "modern", numbers=True)
    tsecs, tpm = truth(sim)
    assert all(not any(ch.isdigit() for ch in p.name) for p in g.players)
    assert (g.away_pts, g.home_pts) == (sim["score"]["away"], sim["score"]["home"])
    assert {k: v for k, v in secs.items() if v} == {k: v for k, v in tsecs.items() if v}
    assert {k: v for k, v in pm.items() if v} == {k: v for k, v in tpm.items() if v}


def test_quality_gate_flags_broken_game():
    from gnac_lineups.cli import game_problems
    sim = simulate(1)
    html = render(sim, "modern")
    # break name matching for the home team -> no subs detected for them
    for f, l in sim["rost"]["home"]:
        html = html.replace(f"{f} {l}", f"Player {l[::-1]}")
    g = parse_game(html, "broken")
    segs, iss = build_segments(g)
    assert any("no substitutions" in p for p in game_problems(g, segs, iss))
    g2 = parse_game(render(sim, "modern"), "fine")
    s2, i2 = build_segments(g2)
    assert game_problems(g2, s2, i2) == []


def test_clean_player_name():
    from gnac_lineups.boxscore import clean_player_name
    assert clean_player_name("33 Garrison, Aspen") == "Garrison, Aspen"
    assert clean_player_name("Garrison, Aspen #33") == "Garrison, Aspen"
    assert clean_player_name("Mora Lopez, Destiny (C)*") == "Mora Lopez, Destiny"
    assert clean_player_name("O'Neil-Smith, Haylie-Anne") == "O'Neil-Smith, Haylie-Anne"


@pytest.mark.parametrize("seed", range(6))
def test_duplicated_play_cells_and_labelled_score(seed):
    """Rows like ['09:27', 'GOOD LAYUP by X', 'WWU 2-0 (-2)', '', 'GOOD LAYUP by X'] (score cell only on scoring rows)."""
    sim = simulate(seed)
    g, segs, issues, secs, pm = recovered(sim, "legacy", dup=True)
    tsecs, tpm = truth(sim)
    assert not any(e.play.kind == "other" for e in g.events)
    assert (g.away_pts, g.home_pts) == (sim["score"]["away"], sim["score"]["home"])
    assert not [i for i in issues if "floor" in i or "score" in i], issues[:5]
    assert {k: v for k, v in secs.items() if v} == {k: v for k, v in tsecs.items() if v}
    assert {k: v for k, v in pm.items() if v} == {k: v for k, v in tpm.items() if v}


def test_score_cell_formats():
    from gnac_lineups.boxscore import SCORE_CELL_RX
    for s, exp in [("WWU 2-0 (-2)", (2, 0)), ("SM 2-4 (+2)", (2, 4)), ("SM 4-4 (T)", (4, 4)),
                   ("Saint Martin's 10-8 (+2)", (10, 8)), ("12-10", (12, 10))]:
        m = SCORE_CELL_RX.match(s)
        assert m and (int(m.group(1)), int(m.group(2))) == exp, s
    assert not SCORE_CELL_RX.match("GOOD LAYUP by GARRISON,ASPEN(fastbreak)")


@pytest.mark.parametrize("seed", range(8))
def test_real_smusaints_layout(seed):
    from fake_sidearm import render_wwu
    from gnac_lineups.cli import game_problems
    sim = simulate(seed)
    g = parse_game(render_wwu(sim), "wwu")
    segs, issues = build_segments(g)
    assert (g.away_pts, g.home_pts) == (sim["score"]["away"], sim["score"]["home"])
    assert not any("TEAM" in p.name for p in g.players)
    assert len(g.events) == len(sim["events"])          # '--' rows kept, duplicates dropped
    assert game_problems(g, segs, issues) == [], issues[:5]
    secs, pm = defaultdict(float), defaultdict(int)
    for s in segs:
        for side, opp in (("away", "home"), ("home", "away")):
            key = (side, tuple(sorted(s.lineup[side])))
            secs[key] += s.seconds
            pm[key] += s.pts[side] - s.pts[opp]
    tn = {"away": lambda p: f"{p[1]},{p[0]}", "home": lambda p: f"{p[1]}, {p[0]}"}
    tsecs = {(s, tuple(sorted(tn[s](p) for p in lu))): v for (s, lu), v in sim["truth_secs"].items() if v}
    tpm = {(s, tuple(sorted(tn[s](p) for p in lu))): v for (s, lu), v in sim["truth_pm"].items() if v}
    assert {k: v for k, v in secs.items() if v} == tsecs
    assert {k: v for k, v in pm.items() if v} == tpm
    # team-only plays get the right side from the WWU / SM columns
    reb = [e for e in g.events if e.play.kind == "reb"]
    assert all(e.team == e.play.players[0].team for e in reb if e.play.players)


@pytest.mark.parametrize("seed", range(10))
def test_repairs_scorer_errors(seed):
    """Drop a few sub lines (as scorers do); repairs should keep 5 on the floor and stay close to truth."""
    import random
    sim = simulate(seed)
    rng = random.Random(seed)
    subs = [i for i, e in enumerate(sim["events"]) if e[3] in ("sub_in", "sub_out") and e[1] < 590]
    for i in sorted(rng.sample(subs, 3), reverse=True):
        del sim["events"][i]
    g = parse_game(render(sim, "modern"), "err")
    segs, issues = build_segments(g)
    assert all(len(s.lineup[x]) == 5 for s in segs for x in ("away", "home") if s.seconds)
    secs = defaultdict(float)
    for s in segs:
        for side in ("away", "home"):
            secs[(side, tuple(sorted(s.lineup[side])))] += s.seconds
    tsecs, _ = truth(sim)
    right = sum(min(v, secs.get(k, 0)) for k, v in tsecs.items())
    assert right / 4800 > 0.85


def test_team_name_variants():
    from gnac_lineups.config import canonical_team as ct
    for name, team in {"Mont. St. Billings": "MSU Billings", "Alas. Fairbanks": "Alaska",
                       "Alas. Anchorage": "Alaska Anchorage", "university of alaska anchorage": "Alaska Anchorage",
                       "simon fraser university b c ": "Simon Fraser", "saint martins wash ": "Saint Martin's",
                       "northwest nazarene idaho ": "Northwest Nazarene", "Western Wash.": "Western Washington",
                       "St. Martin's": "Saint Martin's", "W. Ore.": "Western Oregon"}.items():
        assert ct(name) == team, name
    for name in ["Montana St. Northern", "Northwest University", "Alaska Pacific", "Oregon St.",
                 "Central Wash. Ex.", "George Fox University (Exhibition)", "Western Mont."]:
        assert ct(name) is None, name


def test_rapm_recovers_known_values():
    from fake_league import league
    from gnac_lineups.players import player_table
    seg, truth = league(games_per_pair=4, seed=1)
    out, info = player_table(seg, {}, boot=30, log=lambda *a: None)
    m = out.merge(truth, on="player_key")
    heavy = m[m.minutes > m.minutes.median()]
    assert np.corrcoef(heavy.rapm, heavy.true)[0, 1] > 0.6
    assert np.corrcoef(heavy.o_rapm, heavy.o_true)[0, 1] > 0.4
    assert np.corrcoef(heavy.d_rapm, heavy.d_true)[0, 1] > 0.4
    assert 0 < info["home_adv"] < 6        # true home edge is +3 per 100 for the home offense
    assert (m.rapm_lo90 <= m.rapm_hi90).all()
    # on/off is noisier than RAPM but should point the same way
    assert np.corrcoef(heavy.on_off.fillna(0), heavy.true)[0, 1] > 0.3


def test_validate_runs_and_rapm_beats_baseline():
    from fake_league import league
    from gnac_lineups.config import GNAC_TEAMS
    from gnac_lineups.players import player_table
    from gnac_lineups.validate import run
    seg, truth = league(games_per_pair=2, seed=2, names=[t["name"] for t in GNAC_TEAMS])
    full, info = player_table(seg, {}, log=lambda *a: None)
    summary, top_df, oos = run(seg, {}, info["lam"], full, splits=3, log=lambda *a: None)
    assert 0 < summary["rapm_full_reliability"] < 1
    assert summary["rapm_half_r"] > summary["onoff_half_r"] - 0.1
    assert len(top_df) == 10 and top_df.pct_of_half_fits_in_top10.between(0, 100).all()
    by = oos.set_index("model")
    assert by.loc["RAPM (default)", "margin_rmse"] < by.loc["league average + home court", "margin_rmse"]
    assert "RAPM, team-centered (--model team)" in by.index


def test_players_cli_hides_non_conference(tmp_path, monkeypatch, capsys):
    from fake_league import league
    from gnac_lineups import cli
    import pandas as pd
    seg, _ = league(games_per_pair=1, seed=4, names=["Western Oregon", "Saint Martin's", "Colorado Mesa"])
    d = tmp_path / "data" / "2025-26"
    d.mkdir(parents=True)
    seg.to_csv(d / "segments.csv", index=False)
    keys = sorted({k for lk in seg.lineup_key for k in lk.split(";")})
    pd.DataFrame({"player_key": keys, "name": keys}).to_csv(d / "players.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path / "data")
    cli.main(["players", "--min-minutes", "0", "--top", "40", "--prior", "none"])
    shown = capsys.readouterr().out.split("Top 40")[1]
    assert "Colorado Mesa" not in shown
    out = pd.read_csv(d / "players_rapm.csv")
    assert (~out.gnac).sum() == 11 and out.gnac.sum() == 22



def test_team_centered_model_separates_team_from_player():
    """Teams differ in overall strength: the team model should find team strength and still
    rank players within teams, and should be at least as accurate as the plain model."""
    from fake_league import league
    from gnac_lineups.players import player_table
    seg, truth = league(games_per_pair=1, seed=11, team_sd=4.0)
    team_fit, info = player_table(seg, {}, log=lambda *a: None, model="team")
    plain_fit, _ = player_table(seg, {}, log=lambda *a: None, model="plain")
    m = team_fit.merge(truth, on="player_key")
    heavy = m[m.minutes > m.minutes.median()]
    tt = truth.assign(team=truth.player_key.str.split("|").str[0]).groupby("team").team_part.first() * 5
    est = pd.Series(info["teams"])
    assert np.corrcoef(est[tt.index], tt)[0, 1] > 0.7
    assert np.corrcoef(heavy.rapm_rel, heavy.individual)[0, 1] > 0.4
    mp = plain_fit.merge(truth, on="player_key")
    hp = mp[mp.minutes > mp.minutes.median()]
    assert np.corrcoef(heavy.rapm, heavy.true)[0, 1] >= np.corrcoef(hp.rapm, hp.true)[0, 1] - 0.05



def test_plain_model_vs_team_columns():
    """Default model: rapm_vs_team averages ~0 within each team and team ratings track true team strength."""
    from fake_league import league
    from gnac_lineups.players import player_table
    seg, truth = league(games_per_pair=1, seed=12, team_sd=4.0)
    out, info = player_table(seg, {}, log=lambda *a: None)
    w = out.groupby("team").apply(lambda d: np.average(d.rapm_vs_team, weights=d.possessions), include_groups=False)
    assert (w.abs() < 0.2).all()
    tt = truth.assign(team=truth.player_key.str.split("|").str[0]).groupby("team").team_part.first()
    est = pd.Series(info["teams"])
    assert np.corrcoef(est[tt.index], tt)[0, 1] > 0.7



@pytest.mark.parametrize("seed", range(3))
def test_box_stats_from_play_by_play(seed):
    from fake_sidearm import render_wwu
    from gnac_lineups.box import game_box, team_totals
    sim = simulate(seed)
    g = parse_game(render_wwu(sim), "g")
    tot = team_totals(game_box(g))
    ev = sim["events"]
    for side in ("away", "home"):
        t = tot[sim["teams"][side]]
        assert t["pts"] == sim["score"][side]
        assert t["fga"] == sum(1 for e in ev if e[2] == side and e[3][0] in "23")
        assert t["fg3a"] == sum(1 for e in ev if e[2] == side and e[3][0] == "3")
        assert t["fta"] == sum(1 for e in ev if e[2] == side and e[3].startswith("ft"))
        assert t["oreb"] == sum(1 for e in ev if e[2] == side and e[3] == "oreb")
        assert t["tov"] == sum(1 for e in ev if e[2] == side and e[3] == "to")
        assert t["stl"] == sum(1 for e in ev if e[2] == side and e[3] == "stl")
        assert t["pf"] == sum(1 for e in ev if e[2] == side and e[3] == "foul")


def test_inline_assists_not_double_counted():
    from gnac_lineups.box import game_box
    from gnac_lineups.boxscore import Event, Game
    from gnac_lineups.pbp import NameMatcher, Player, classify
    a, b = Player("home", "Rios, Kiana"), Player("home", "Travis, Jada")
    m = NameMatcher([a, b])
    g = Game("x", "A", "Saint Martin's", "A", "Saint Martin's", 0, 4, "", [a, b])
    for txt in ["Kiana Rios made layup, assisted by Jada Travis.", "Jada Travis assist.",
                "Kiana Rios made jumper, assisted by Jada Travis."]:
        g.events.append(Event(1, 500 if "layup" in txt or "assist." in txt else 400, txt, "home", None, None, classify(txt, m)))
    box = {r["player_key"]: r for r in game_box(g)}
    travis = next(r for k, r in box.items() if "travis" in k)
    assert travis["ast"] == 2          # one stand-alone line + one inline at another time, no double count
    assert next(r for k, r in box.items() if "rios" in k)["pts"] == 4


def test_box_prior_improves_accuracy():
    from fake_league import box_for, league
    from gnac_lineups.players import player_table
    gains = []
    for seed in range(3):
        seg, truth = league(games_per_pair=1, seed=400 + seed)
        box = box_for(seg, truth, seed=seed)
        base, _ = player_table(seg, {}, log=lambda *a: None)
        withp, info = player_table(seg, {}, log=lambda *a: None, box=box)
        c0 = np.corrcoef(base.merge(truth, on="player_key")[["rapm", "true"]].T)[0, 1]
        m = withp.merge(truth, on="player_key")
        c1 = np.corrcoef(m.rapm, m.true)[0, 1]
        gains.append(c1 - c0)
        assert ((m.true >= m.rapm_lo90) & (m.true <= m.rapm_hi90)).mean() > 0.8
        assert {"stl", "ast", "pts"} <= set(info["box_coefs"])
    assert np.mean(gains) > 0.05


@pytest.mark.parametrize("seed", range(3))
def test_team_profile_matches_simulated_game(seed):
    from fake_sidearm import render_wwu
    from gnac_lineups.teams import tag_events, team_profiles
    sim = simulate(seed)
    g = parse_game(render_wwu(sim), "g")
    segs, _ = build_segments(g, "g")
    seg, _ = segment_rows([(g, segs)])
    ev = pd.DataFrame(tag_events(g))
    prof = team_profiles(ev, seg)
    e = sim["events"]
    for side in ("away", "home"):
        t = sim["teams"][side]
        mine = [x for x in e if x[2] == side]
        fga = sum(1 for x in mine if x[3][0] in "23")
        fgm = sum(1 for x in mine if x[3] in ("2_made", "3_made"))
        fg3m = sum(1 for x in mine if x[3] == "3_made")
        assert prof.loc[t, "ppg"] == sim["score"][side]
        assert abs(prof.loc[t, "efg"] - round(100 * (fgm + 0.5 * fg3m) / fga, 1)) < 0.06
        shares = prof.loc[t, ["rim_share", "paint_share", "mid_share", "three_share"]].sum()
        assert abs(shares - 100) < 0.3
        opp = sim["teams"]["home" if side == "away" else "away"]
        assert prof.loc[t, "q1_net_pg"] + prof.loc[t, "q2_net_pg"] + prof.loc[t, "q3_net_pg"] + prof.loc[t, "q4_net_pg"] == \
            pytest.approx(sim["score"][side] - sim["score"]["home" if side == "away" else "away"], abs=0.3)
        assert prof.loc[t, "efg"] + 0 == pytest.approx(prof.loc[opp, "opp_efg"], abs=0.06)


def test_possession_context_tags():
    """Second-chance = scored after own offensive rebound; off turnover = possession began with opponent TO."""
    from gnac_lineups.boxscore import Event, Game
    from gnac_lineups.pbp import NameMatcher, Player, classify
    from gnac_lineups.teams import tag_events
    a, b = Player("away", "Wells, Ciona"), Player("home", "Rios, Kiana")
    m = NameMatcher([a, b])
    g = Game("x", "Western Oregon", "Saint Martin's", "Western Oregon", "Saint Martin's", 0, 0, "", [a, b])
    g.period_len = {1: 600}
    plays = ["MISS LAYUP by WELLS,CIONA", "REBOUND OFF by WELLS,CIONA", "GOOD LAYUP by WELLS,CIONA",   # 2nd chance
             "TURNOVER by RIOS,KIANA", "GOOD 3PTR by WELLS,CIONA",                                       # off turnover
             "GOOD JUMPER by RIOS,KIANA", "MISS 3PTR by WELLS,CIONA", "REBOUND DEF by RIOS,KIANA",
             "GOOD LAYUP by RIOS,KIANA(fastbreak)"]                                                       # neither, fast break
    for i, txt in enumerate(plays):
        pl = classify(txt, m)
        g.events.append(Event(1, 590 - 10 * i, txt, pl.players[0].team, None, None, pl))
    rows = [r for r in tag_events(g) if r["pts"]]
    assert [(r["pts"], r["second_chance"], r["off_turnover"], r["fastbreak"]) for r in rows] == [
        (2, True, False, False), (3, False, True, False), (2, False, False, False), (2, False, False, True)]



def test_team_report_builds(tmp_path):
    """Report builds from a teams.csv like the teams command writes, with every section and table view."""
    from gnac_lineups.charts import build_report
    from gnac_lineups.config import GNAC_TEAMS
    from gnac_lineups.teams import METRIC_GROUPS, team_ranks
    rng = np.random.default_rng(0)
    cols = sorted({c for cs in METRIC_GROUPS.values() for c in cs} | {"rim_fg", "three_fg", "net_rtg"})
    prof = pd.DataFrame(rng.normal(50, 10, (10, len(cols))), index=[t["name"] for t in GNAC_TEAMS], columns=cols)
    prof["clutch_net_rtg"] = np.nan          # missing values must not break the report
    prof.loc["Alaska", "rim_fg"] = np.nan
    for src in ("paint_pts", "fb_pts", "sc_pts", "pot_pts"):
        prof["opp_" + src] = rng.normal(10, 2, 10)
    out = pd.concat([prof, prof.mean().rename("GNAC average").to_frame().T])
    out.to_csv(tmp_path / "teams.csv")
    team_ranks(prof).to_csv(tmp_path / "ranks.csv")
    html = open(build_report(tmp_path / "teams.csv", tmp_path / "ranks.csv", tmp_path / "r.html")).read()
    for h in ("Offense vs defense", "Net rating", "Report card", "Four factors", "Shot mix", "Shooting accuracy",
              "scoring edge", "Results by quarter", "Close games", "Rotation", "style go with winning", "Every trait"):
        assert h in html, h
    assert html.count("Table view") >= 10
    assert "nan" not in html.lower().replace("nanooks", "")
    assert html.count('data-team="Saint Martin&#x27;s"') >= 8



def test_per_season_folders_and_migration(tmp_path, monkeypatch, capsys):
    """Old results in data/ move to data/<season>/ once; seasons build into separate folders; cache is shared."""
    import shutil
    from fake_sidearm import render_wwu
    from gnac_lineups import cli
    root = tmp_path / "data"
    root.mkdir()
    (root / "html").mkdir()
    (root / "html" / "cached.html").write_text("<html></html>")
    pd.DataFrame({"url": ["https://smusaints.com/sports/womens-basketball/stats/2025-26/x/boxscore/1"]}).to_csv(
        root / "games.csv", index=False)
    (root / "teams.csv").write_text("team,net_rtg\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    pages = tmp_path / "pages"
    pages.mkdir()
    for s in range(2):
        (pages / f"g{s}.html").write_text(render_wwu(simulate(s)).replace("01/29/26", f"01/{s+1:02d}/25"))
    cli.main(["build", "--season", "2024-25", "--html-dir", str(pages)])
    out = capsys.readouterr().out
    assert "Moved 2 existing result files" in out and "data/2025-26/" in out
    assert (root / "2025-26" / "games.csv").exists() and (root / "2025-26" / "teams.csv").exists()
    assert not (root / "games.csv").exists() and (root / "html" / "cached.html").exists()
    assert (root / "2024-25" / "segments.csv").exists() and (root / "2024-25" / "events.csv").exists()
    assert not (root / "2025-26" / "segments.csv").exists()     # seasons don't mix
    cli.main(["lineups", "--season", "2023-24"])
    assert "No results for 2023-24 yet" in capsys.readouterr().out
    shutil.rmtree(root / "2024-25")



def test_subs_split_around_free_throws_at_same_clock():
    """SUB IN lines, then free throws, then the matching SUB OUT lines, all at 0:47: no repair, correct five."""
    from gnac_lineups.boxscore import Event, Game
    from gnac_lineups.pbp import NameMatcher, Player, classify
    home = [Player("home", n, starter=i < 5) for i, n in enumerate(
        ["Rean, Ashlyn", "Evans, Jazzpher", "Long, Emilia", "Mack, Elaina", "Gamble, Jaisa",
         "Alexander, Ja'Niah", "Koehne, Hedda"])]
    away = [Player("away", n, starter=True) for n in ["Boyce,Dyauni", "Giese,Aspen", "Nelson,Kortney",
                                                      "Williams,Chloe", "Grossman,Kaitlin"]]
    m = NameMatcher(home + away)
    g = Game("x", "MSU Billings", "Alaska Anchorage", "MSU Billings", "Alaska Anchorage", 0, 0, "", home + away)
    g.period_len = {1: 600}
    log = [(300, "GOOD LAYUP by REAN,ASHLYN"),
           (47, "SUB IN by ALEXANDER,JA'NIAH"), (47, "SUB IN by KOEHNE,HEDDA"),
           (47, "GOOD FT by BOYCE,DYAUNI"), (47, "GOOD FT by BOYCE,DYAUNI"),
           (47, "SUB OUT by MACK,ELAINA"), (47, "SUB OUT by LONG,EMILIA"),
           (20, "MISS JUMPER by GAMBLE,JAISA")]
    for clock, txt in log:
        pl = classify(txt, m)
        side = (pl.players or pl.sub_in or pl.sub_out)[0].team
        g.events.append(Event(1, clock, txt, side, None, None, pl))
    segs, issues = build_segments(g)
    assert not [i for i in issues if "repaired" in i or "on floor" in i], issues
    final = segs[-1].lineup["home"]
    assert sorted(final) == sorted(["Rean, Ashlyn", "Evans, Jazzpher", "Gamble, Jaisa", "Alexander, Ja'Niah",
                                    "Koehne, Hedda"])
    assert all(len(s.lineup["home"]) == 5 for s in segs if s.seconds)



def test_apostrophe_variants_match():
    from gnac_lineups.pbp import NameMatcher, Player
    m = NameMatcher([Player("home", "Alexander, Ja'Niah")])
    for txt in ["SUB IN by ALEXANDER,JA'NIAH", "SUB IN by ALEXANDER,JA\u2019NIAH", "SUB IN by ALEXANDER,JA`NIAH",
                "Ja\u00b4Niah Alexander substitution in.", "SUB IN by ALEXANDER,JANIAH"]:
        assert [p.name for p in m.find(txt)] == ["Alexander, Ja'Niah"], txt
    from gnac_lineups.config import norm
    assert len({norm(x) for x in ["Ja'Niah", "Ja\u2019Niah", "JA`NIAH", "Ja\u00b4Niah", "Ja\u02bcNiah"]}) == 1


def test_check_command(tmp_path, monkeypatch, capsys):
    """check runs inspect on every downloaded game of a season and sorts them OK / CHECK / EXCLUDED / FAILED."""
    from fake_sidearm import render_wwu
    from gnac_lineups import cli
    from gnac_lineups.fetch import Fetcher
    root = tmp_path / "data"
    season = root / "2024-25"
    season.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    f = Fetcher(root / "html")
    urls = [f"https://site{i}.com/sports/womens-basketball/stats/2024-25/x/boxscore/{i}" for i in range(4)]
    pages = [render_wwu(simulate(0)), render_wwu(simulate(1)).replace("TURNOVR by", "JUMP BALL WON by", 2),
             "<html><body>Not found</body></html>"]
    for u, h in zip(urls, pages):
        f.path_for(u).write_text(h)                       # 4th URL deliberately not downloaded
    pd.DataFrame({"url": urls}).to_csv(season / "games.csv", index=False)
    cli.main(["check", "--season", "2024-25"])
    out = capsys.readouterr().out
    assert "1 games in games.csv aren't downloaded yet" in out
    assert "JUMP BALL WON" in out
    df = pd.read_csv(season / "check_games.csv").set_index("site")
    assert df.loc["site0.com", "status"] == "OK"
    assert df.loc["site1.com", "status"] == "CHECK" and df.loc["site1.com", "unclassified"] >= 1
    assert df.loc["site2.com", "status"] == "FAILED"
    details = (season / "check_details.txt").read_text()
    assert "=== CHECK" in details and "=== FAILED" in details and "=== OK" not in details


def _wwu_truth(sim, segs):
    secs = defaultdict(float)
    for s in segs:
        for side in ("away", "home"):
            secs[(side, tuple(sorted(s.lineup[side])))] += s.seconds
    return secs


@pytest.mark.parametrize("seed", range(3))
def test_pbp_name_missing_from_box_is_linked_or_added(seed):
    """NNU-style problem: the play-by-play names a player the box score lists differently or not at all."""
    from fake_sidearm import render_wwu
    from gnac_lineups.cli import game_problems
    sim = simulate(seed)
    html = render_wwu(sim)
    f, l = sim["rost"]["home"][6]                       # a bench player who subs in and out
    assert f"SUB IN by {l.upper()},{f.upper()}" in html
    # (a) box score lists her under another name -> linked to that box player
    renamed = html.replace(f"<a href='#'>{l}, {f}</a>", "<a href='#'>Smith-Jones, Jordan</a>")
    g = parse_game(renamed, "a")
    assert any("linked to box score player 'Smith-Jones, Jordan'" in w for w in g.warnings)
    segs, iss = build_segments(g)
    assert game_problems(g, segs, iss) == [], (g.warnings, iss[:3])
    # (b) box score row missing entirely -> added to the roster from the play-by-play
    import re as _re
    missing = _re.sub(rf"<tr><td>\d+</td><td><a href='#'>{_re.escape(l)}, {_re.escape(f)}</a></td>.*?</tr>", "", html, count=1)
    g2 = parse_game(missing, "b")
    assert any("not in the box score; added" in w for w in g2.warnings), g2.warnings
    segs2, iss2 = build_segments(g2)
    assert not [x for x in iss2 if "on floor" in x and "repaired" not in x]
    assert all(len(s.lineup["home"]) == 5 for s in segs2 if s.seconds)


def test_no_false_links_on_clean_games():
    from fake_sidearm import render_wwu
    for seed in range(4):
        g = parse_game(render_wwu(simulate(seed)), "c")
        assert not any("linked" in w or "added to the roster" in w for w in g.warnings), g.warnings


def test_discover_keeps_links_with_unreadable_opponent():
    from gnac_lineups.config import GNAC_TEAMS
    from gnac_lineups.schedule import discover

    class F:
        def get(self, url):
            return ('<a href="/sports/womens-basketball/stats/2023-24/western-oregon/boxscore/1">a</a>'
                    '<a href="/boxscore.aspx?id=55&path=wbball">b</a>'
                    '<a href="/sports/womens-basketball/stats/2023-24/chico-state/boxscore/3">c</a>')
    got = {g["opponent"] for g in discover(F(), "2023-24", teams=GNAC_TEAMS[:1], log=lambda *a: None)}
    assert got == {"Western Oregon", "?"}     # GNAC kept, unreadable kept for build to check, Chico State dropped


def test_rankings_and_tournament_rounds_in_team_names():
    from gnac_lineups.config import canonical_team as ct
    assert ct(" 11 university of alaska anchorage") == "Alaska Anchorage"
    assert ct("alaska anchorage 1st round ") == "Alaska Anchorage"
    assert ct("western washington semifinals ") == "Western Washington"
    assert ct("No. 3 MSU Billings") == "MSU Billings"
    assert ct("Central Washington (Championship)") == "Central Washington"
    for name in ["northwest", "rocky mountain college exh ", "seattle university", "Alaska Pacific (Semifinals)"]:
        assert ct(name) is None, name


def test_teamgames_two_seasons(tmp_path, monkeypatch, capsys):
    """Two built seasons -> one team-game table: margins mirror, within-team deviations average 0,
    3rd+ meeting flagged as tournament, talent measures filled for the second season only."""
    from fake_sidearm import render_wwu
    from gnac_lineups import cli
    root = tmp_path / "data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    for season, yy in (("2024-25", "25"), ("2025-26", "26")):
        pages = tmp_path / f"pages{season}"
        pages.mkdir()
        for s in range(4):   # same simulated rosters both seasons -> players "return"
            (pages / f"g{s}.html").write_text(render_wwu(simulate(s)).replace("01/29/26", f"01/{s+1:02d}/{yy}"))
        cli.main(["build", "--season", season, "--html-dir", str(pages)])
    capsys.readouterr()
    cli.main(["teamgames"])
    out = capsys.readouterr().out
    assert "16 team-game rows (8 games" in out
    df = pd.read_csv(root / "teamgames.csv")
    per_game = df.groupby("game")
    assert (per_game.margin.sum() == 0).all() and (per_game.margin_per100.sum().abs() < 0.05).all()
    assert (per_game.home.sum() == 1).all()
    assert (df.groupby(["season", "team"]).three_rate_within.apply(
        lambda s: np.average(s, weights=df.loc[s.index, "poss"])).abs() < 1e-2).all()
    assert df[df.season == "2024-25"].meeting.max() == 4 and df[df.meeting >= 3].tournament.all()
    assert df[df.season == "2024-25"].talent_returning.isna().all()
    s2 = df[df.season == "2025-26"]
    assert s2.talent_returning.notna().all() and (s2.returning_min_pct > 50).all() and s2.prev_team_net.notna().all()
    assert (root / "2025-26" / "player_ratings.csv").exists()
    assert {"pace_n", "three_rate_n_within", "exec_efg", "bench_share_season", "unusual"} <= set(df.columns)



def test_bpm_pooled_fit_and_apply(tmp_path, monkeypatch, capsys):
    """Five simulated seasons with persistent players: weights make sense, BPM tracks true value better than
    single-season lineup RAPM, team adjustment adds up, the model saves and scores a new season."""
    from fake_league import box_for, multi_season
    from gnac_lineups import cli
    from gnac_lineups.bpm import BPMModel, _wcorr, fit_all
    root = tmp_path / "data"
    seasons = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    truths = []
    for s, (seg, truth) in zip(seasons, multi_season(n_seasons=5, seed=4)):
        d = root / s
        d.mkdir(parents=True)
        seg.to_csv(d / "segments.csv", index=False)
        box_for(seg, truth, seed=1, style_sd=1.5).to_csv(d / "player_box.csv", index=False)
        truths.append(truth.assign(season=s))
    model, out, loso, yy, tn = fit_all(root, log=lambda *a: None)
    w = model.weights_per_stat()
    assert w["stl"] > 0 and w["blk"] > 0 and w["ast"] > 0 and w["tov"] < 0
    m = out.merge(pd.concat(truths)[["season", "player_key", "true"]], on=["season", "player_key"])
    h = m[m.possessions >= 300]
    assert _wcorr(h.bpm_raw, h.true, h.possessions) > _wcorr(h.rapm, h.true, h.possessions) + 0.1
    fs = out.groupby(["season", "team"]).floor_share.sum()
    assert np.allclose(fs, 5)
    tot = out.assign(x=out.bpm * out.floor_share).groupby(["season", "team"]).x.sum()
    assert max(abs(tot[k] - tn[k]) for k in tot.index) < 1e-6
    assert len(loso) == 5 and len(yy) == 4
    # CLI: fit, save, then score a "new" season
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    cli.main(["bpm", "--seasons"] + seasons[:4])
    assert (root / "bpm_model.json").exists() and (root / "bpm_player_seasons.csv").exists()
    assert BPMModel.load(root / "bpm_model.json").recommended in ("bpm", "bpm_raw")
    cli.main(["bpm", "--apply-season", "2025-26"])
    assert (root / "2025-26" / "bpm.csv").exists()
    assert "best predictor of next season" in capsys.readouterr().out


ROSTER_HTML = """<html><body><table><thead><tr><th>#</th><th>Name</th><th>Pos.</th><th>Ht.</th><th>Cl.</th>
<th>Hometown / Previous School</th></tr></thead><tbody>
<tr><td>3</td><td>Jane Doe</td><td>G</td><td>5-8</td><td>So.</td><td>Boise, Idaho / Boise HS</td></tr>
<tr><td>12</td><td>Ann Smith</td><td>F</td><td>6-1</td><td>R-Fr.</td><td>Salem, Ore.</td></tr>
<tr><td>21</td><td>Kay Lee</td><td>C</td><td>6-3</td><td>Gr.</td><td>Seattle / Univ. of Idaho</td></tr>
</tbody></table></body></html>"""


def test_parse_roster_class_and_height():
    from gnac_lineups.rosters import parse_class, parse_height, parse_roster
    assert parse_class("So.") == (2, False) and parse_class("R-Fr.") == (1, True) and parse_class("Graduate")[0] == 5
    assert parse_height("5-8") == 68 and parse_height("6'1\"") == 73
    ps = {p["name"]: p for p in parse_roster(ROSTER_HTML)}
    assert set(ps) == {"Jane Doe", "Ann Smith", "Kay Lee"}
    assert ps["Jane Doe"]["class_year"] == 2 and ps["Ann Smith"]["redshirt"] and ps["Kay Lee"]["height_in"] == 75


def _history_league(root, seed=8, n=5):
    from fake_league import box_for, multi_season
    seasons = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"][:n]
    truths = {}
    for i, (seg, truth) in enumerate(multi_season(n_seasons=n, seed=seed, games_per_pair=1, team_sd=5.0)):
        d = root / seasons[i]
        d.mkdir(parents=True)
        seg.to_csv(d / "segments.csv", index=False)
        box_for(seg, truth, seed=i, style_sd=2.5).to_csv(d / "player_box.csv", index=False)
        truths[seasons[i]] = truth
    return seasons, truths


def test_projection_and_backtest(tmp_path):
    """Projections from past seasons track true value; pinned to the projection (huge K and lambda) the
    history method reproduces projection-only; early in the season it beats plain lineup RAPM."""
    from gnac_lineups.projections import backtest
    root = tmp_path / "data"
    seasons, truths = _history_league(root)
    res, pm, proj = backtest(root, seasons[-1], fractions=(0.1,), Ks=(1000,), lam=1000, log=lambda *a: None)
    pinned, _, _ = backtest(root, seasons[-1], fractions=(0.1,), Ks=(10 ** 9,), lam=10 ** 9, log=lambda *a: None)
    pn = pinned.set_index("method").margin_rmse
    # last season's BPM and (when chosen) last season's career-model rating share the weight on the past
    for side in ("o", "d"):
        assert 0.4 < pm.p[side]["b"] + pm.p[side]["extra"].get("bc", 0.0) < 1.3
    m = proj.merge(truths[seasons[-1]], on="player_key")
    assert np.corrcoef(m.proj, m.true)[0, 1] > 0.5
    assert set(proj.kind) >= {"returning", "newcomer"}
    r = res.set_index("method").margin_rmse
    assert abs(pn["history, K=1e+09"] - pn["projection only"]) < 0.1
    assert r["history, K=1000"] < r["plain lineup RAPM"] - 2


def test_players_history_preseason_and_in_season(tmp_path, monkeypatch, capsys):
    """players --history: preseason (roster only, no games) gives projections; with games it writes a
    dated snapshot and players have moved off their projection."""
    from gnac_lineups import cli
    root = tmp_path / "data"
    seasons, _ = _history_league(root, seed=3, n=4)
    target = seasons[-1]
    seg = pd.read_csv(root / target / "segments.csv")
    keys = sorted({k for lk in seg.lineup_key for k in lk.split(";")})
    roster = pd.DataFrame({"season": target, "team": [k.split("|")[0] for k in keys], "player_key": keys,
                           "name": [k.split("|")[1].upper() for k in keys], "class_year": 2, "class_name": "So"})
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    pre = tmp_path / "pre"
    (root.parent / "pre").mkdir()
    # preseason: hide this season's games
    (root / target / "segments.csv").rename(pre / "segments.csv")
    roster.to_csv(root / target / "roster.csv", index=False)
    cli.main(["players", "--history", "--season", target])
    out = pd.read_csv(root / target / "players_history.csv")
    assert len(out) == len(keys) and (out.possessions == 0).all() and np.allclose(out.rapm, out.proj, atol=0.02)
    assert "preseason projection" in capsys.readouterr().out
    # in season, through a date
    (pre / "segments.csv").rename(root / target / "segments.csv")
    dates = pd.to_datetime(seg.date, errors="coerce", format="mixed").dropna().sort_values()
    mid = str(dates.iloc[len(dates) // 3].date())
    cli.main(["players", "--history", "--season", target, "--as-of", mid])
    out = pd.read_csv(root / target / "players_history.csv")
    assert (root / target / "snapshots" / f"players_{mid}.csv").exists()
    played = out[out.possessions > 0]
    assert len(played) > 50 and (played.weight_on_projection < 1).all()
    assert (played.rapm - played.proj).abs().mean() > 0.2
    assert out.class_name.notna().all() and out.player.str.isupper().all()


def _early_league(root, seed=3):
    """Four conference-only seasons, then a season with only non-conference games so far."""
    from fake_league import box_for, multi_season, nonconf_season
    seasons = ["2022-23", "2023-24", "2024-25", "2025-26"]
    out, nxt = multi_season(n_seasons=4, seed=seed, games_per_pair=1, team_sd=5.0, return_next=True)
    for s, (seg, truth) in zip(seasons, out):
        d = root / s
        d.mkdir(parents=True)
        seg.to_csv(d / "segments.csv", index=False)
        box_for(seg, truth, seed=1, style_sd=2.5).to_csv(d / "player_box.csv", index=False)
    seg, truth, opp = nonconf_season(nxt, seed=seed)
    d = root / "2026-27"
    d.mkdir(parents=True)
    seg.to_csv(d / "segments.csv", index=False)
    box_for(seg, truth[["player_key", "o_true", "d_true", "true"]], seed=2, style_sd=2.5).to_csv(
        d / "player_box.csv", index=False)
    return seg, truth, opp


def test_early_season_team_strength(tmp_path):
    """Before conference play: opponent-adjusted team ratings beat the raw scoreboard, 90% ranges mostly
    cover the truth, the non-conference opponent level is recovered, and weekly snapshots exist."""
    from gnac_lineups import early as E
    from gnac_lineups.players import offense_rows
    from gnac_lineups.projections import season_context
    root = tmp_path / "data"
    seg, truth, opp = _early_league(root)
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    ctx = season_context(root, "2026-27", log=lambda *a: None)
    res = E.early_season(ctx, is_gnac=gn, log=lambda *a: None)
    tv = truth.set_index("player_key")
    rows = offense_rows(seg)
    true_net = rows.groupby("team").apply(lambda d: np.average([sum(tv.true[p] for p in o) for o in d.off],
                                                              weights=d.poss), include_groups=False)
    gn_true = true_net[[t for t in true_net.index if gn(t)]]
    gn_mean = gn_true.mean()
    s = res["strength"].set_index("team")
    s["true"] = gn_true - gn_mean                  # ratings are relative to an average GNAC team
    rmse = lambda c: float(np.sqrt(((s[c] - s[c].mean() - s.true) ** 2).mean()))  # noqa: E731
    assert rmse("net") < rmse("raw_net")
    assert ((s.true - s.net).abs() <= 1.645 * s.se_net).mean() >= 0.7
    assert abs(s.net.mean()) < 3 and abs(s.proj_net.mean()) < 1e-6
    faced = rows[rows.team.map(gn)].groupby("opponent").poss.sum()
    true_opp = np.average([opp[t] for t in faced.index], weights=faced) - gn_mean
    assert abs(res["group"]["group_net"] - true_opp) < 2.5 * res["group"]["group_se"] + 3
    assert res["team_weekly"].week.nunique() >= 3
    assert {"player_key", "vs_proj", "p_above_proj"} <= set(res["breakouts"].columns)
    assert not res["breakouts"].team.map(gn).eq(False).any()
    assert len(res["role_changes"]) > 20 and {"floor_pct", "floor_pct_prev", "usage_chg"} <= set(res["role_changes"].columns)
    # opponents' players start from their team's estimate, not the GNAC newcomer average
    pw = res["player_weekly"]
    assert pw.team.map(gn).all()


def test_style_changes_flags_real_change():
    """A team that really changed its 3-point rate is flagged beyond noise; ordinary teams mostly aren't."""
    from gnac_lineups.early import style_changes

    def tg(shift, n_games, seed, team_shift=None):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(10):
            t = f"T{i}"
            for g in range(n_games):
                rows.append(dict(game=f"{seed}_{t}_{g}", team=t, poss=70.0, poss_n=55.0,
                                 pace_n=70 + i * 0.3 + rng.normal(0, 4),
                                 three_rate_n=30 + i + shift + (team_shift or {}).get(t, 0) + rng.normal(0, 8),
                                 bench_share=30 + rng.normal(0, 6), exec_efg=46 + rng.normal(0, 6)))
        return pd.DataFrame(rows)

    past = [tg(0, 18, s) for s in range(3)]
    sc = style_changes(tg(0, 8, 11, {"T3": 15.0}), tg(0, 18, 10), past, is_gnac=lambda t: t.startswith("T"), boot=80)
    t3 = sc[(sc.team == "T3") & (sc.metric == "three_rate_n")].iloc[0]
    assert t3.z > 3 and t3.size_vs_typical > 2
    others = sc[(sc.team != "T3") & (sc.team != "GNAC") & (sc.metric == "three_rate_n")]
    assert (others.z.abs() >= 1.645).mean() <= 0.35
    assert {"GNAC"} <= set(sc.team) and {"results", "style", "rotation"} == set(sc.kind)


def test_early_cli_writes_report(tmp_path, monkeypatch, capsys):
    from gnac_lineups import cli
    root = tmp_path / "data"
    _early_league(root, seed=4)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    cli.main(["early", "--season", "2026-27", "--top", "3"])
    out = root / "2026-27" / "early"
    for f in ("early_report.html", "team_strength.csv", "team_weekly.csv", "player_breakouts.csv", "player_roles.csv",
              "opponents.csv"):
        assert (out / f).exists(), f
    html = (out / "early_report.html").read_text()
    assert "Team strength now vs preseason" in html and "Week by week" in html and "<svg" in html
    text = capsys.readouterr().out
    assert "Average non-conference opponent" in text and "style changes skipped" in text


def test_teamtrends_recovers_defense_effects():
    """Simulated seasons with known offense/defense effects on every stat: defense effects in the latest season
    track the truth with calibrated ranges, the four-factor point weights are recovered, the factor breakdown
    adds up to the directly measured defensive effect, and history improves an early (non-conference only)
    season."""
    from fake_league import team_games_sim
    from gnac_lineups import teamtrends as TT
    gn = lambda t: t.startswith("T")  # noqa: E731
    tg, truth = team_games_sim(seed=1, noncon_games=8)
    res = TT.run(tg, is_gnac=gn, log=lambda *a: None)
    focus = res["focus"]
    w = res["factor_weights"]
    assert abs(w["exec_efg"] - 1.6) < 0.15 and abs(w["exec_tov_pct"] + 1.3) < 0.15 and abs(w["oreb_pct"] - 0.35) < 0.1
    e = res["effects"].merge(truth, on=["season", "team", "stat"])
    cur = e[(e.season == focus) & e.gnac]
    covers, corrs = [], []
    for s, d in cur.groupby("stat"):
        side, true = ("tempo", "off_true") if s == "pace_n" else ("def", "def_true")
        if s == "pace_n":
            continue
        rel_est, rel_true = d[side] - d[side].mean(), d[true] - d[true].mean()
        corrs.append(np.corrcoef(rel_est, rel_true)[0, 1])
        covers.append(((rel_est - rel_true).abs() <= 1.645 * d[f"{side}_se"]).mean())
    assert np.mean(corrs) > 0.6 and np.mean(covers) >= 0.8
    bd = res["breakdown"][res["breakdown"].gnac]
    assert np.corrcoef(bd.factors_total, bd.def_rtg_effect)[0, 1] > 0.85
    assert {"shooting", "turnovers", "rebounding", "fouling", "allowed_three_rate_n"} <= set(bd.columns)
    # history helps: same season fitted alone vs with the five seasons before it
    errs = {"history": [], "alone": []}
    for s in ("exec_efg", "exec_tov_pct", "three_rate_n", "oreb_pct"):
        for name, data in (("history", tg), ("alone", tg[tg.season == focus])):
            eff, _, _ = TT.fit_stat(data, s, "poss", "side", gn)
            m = eff[(eff.season == focus) & eff.gnac].merge(truth[truth.stat == s], on=["season", "team"])
            errs[name].append(np.sqrt((((m["def"] - m["def"].mean()) - (m.def_true - m.def_true.mean())) ** 2).mean()))
    assert np.mean(errs["history"]) < np.mean(errs["alone"])
    assert set(res["stability"].side) == {"off", "def", "tempo"} and res["stability"].lasting_share.between(0, 1).all()
    assert res["trends"].season.nunique() == tg.season.nunique()


def test_teamtrends_cli_and_loader(tmp_path, monkeypatch, capsys):
    from fake_league import team_games_sim
    from fake_sidearm import render_wwu
    from gnac_lineups import cli
    from gnac_lineups import teamtrends as TT
    # loader on real build output: offensive rating and the defense's fouls per 100 from the box score
    root = tmp_path / "data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    pages = tmp_path / "pages"
    pages.mkdir()
    for s in range(3):
        (pages / f"g{s}.html").write_text(render_wwu(simulate(s)).replace("01/29/26", f"01/{s+1:02d}/26"))
    cli.main(["build", "--season", "2025-26", "--html-dir", str(pages)])
    tg = TT.load_team_games(root, log=lambda *a: None)
    assert {"off_rtg", "fouls100", "exec_efg", "three_rate_n", "pace_n"} <= set(tg.columns)
    box = pd.read_csv(root / "2025-26" / "player_box.csv")
    r = tg.iloc[0]
    pf = box[(box.game == r.game) & (box.team == r.opponent)].pf.sum()
    assert abs(r.fouls100 - 100 * pf / r.poss) < 1e-6
    # full command on simulated seasons
    sim, _ = team_games_sim(seed=2, noncon_games=6)
    monkeypatch.setattr(TT, "load_team_games", lambda root, seasons=None, log=print: sim)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    capsys.readouterr()
    cli.main(["teamtrends", "--season", sim.season.max()])
    out = root / "team_trends"
    for f in ("team_trends_report.html", "team_effects.csv", f"defense_breakdown_{sim.season.max()}.csv",
              "defense_games.csv", "league_trends.csv", "stability.csv"):
        assert (out / f).exists(), f
    html = (out / "team_trends_report.html").read_text()
    assert "Where each defense" in html and "Which team traits last" in html
    g = pd.read_csv(out / "defense_games.csv")
    assert {"defense", "offense", "offense_rtg", "offense_usual", "vs_usual"} <= set(g.columns)
    assert "opponents' offensive rating vs their usual" in capsys.readouterr().out


def test_coach_did_placebo_and_timeouts():
    from gnac_lineups.coach import after_timeouts, did_from_shifts
    shifts = {f"T{i}": v for i, v in enumerate([0.5, -0.4, 0.3, 9.0, -0.2, 0.1, -0.6, 0.4, 0.0, -0.3])}
    r = did_from_shifts(shifts, "T3")
    assert r["verdict"] == "clear" and r["beats_placebo"] == 1.0 and abs(r["did"] - (9.0 - np.mean(
        [v for t, v in shifts.items() if t != "T3"]))) < 1e-9 and len(r["placebo"]) == 9
    assert did_from_shifts({**shifts, "T3": 0.2}, "T3")["verdict"] == "can't tell"
    E = lambda kind, team, made=None, value=None, reb=None, el=0, text="": dict(  # noqa: E731
        game="g1", period=1, elapsed=el, kind=kind, team=team, made=made, value=value, reb=reb, text=text)
    ev = pd.DataFrame([
        E("timeout", "A", text="TIMEOUT 30SEC by A"), E("sub", "A"), E("shot", "A", True, 2, el=10), E("ft", "A", True, 1, el=10),
        E("timeout", "B", text="TIMEOUT by B", el=20), E("shot", "A", False, 3, el=25), E("reb", "B", reb="def", el=26),
        E("timeout", "A", text="TIMEOUT by A", el=30), E("shot", "A", False, 2, el=33), E("reb", "A", reb="off", el=34),
        E("shot", "A", True, 2, el=35),
        E("timeout", "A", text="TIMEOUT by A", el=40), E("to", "A", el=44),
        E("timeout", None, text="MEDIA TIMEOUT", el=50), E("shot", "B", True, 2, el=55)])
    assert after_timeouts(ev, is_gnac=lambda t: True).pts.tolist() == [3, 2, 0]


def test_coach_style_finds_planted_change():
    """A team whose 3-point share jumps when a 'new coach' arrives is flagged; untouched measures mostly aren't."""
    from fake_league import team_games_sim
    from gnac_lineups.coach import style_shifts
    tg, _ = team_games_sim(seed=3, n_seasons=6)
    start = sorted(tg.season.unique())[3]
    tg.loc[(tg.season >= start) & (tg.team == "T3"), "three_rate_n"] += 12
    res, seasonal = style_shifts(tg, "T3", start, lambda t: t.startswith("T"), log=lambda *a: None)
    r = res["off:three_rate_n"]
    assert r["verdict"] == "clear" and r["did"] > 7
    others = [v["verdict"] for k, v in res.items() if k not in ("off:three_rate_n", "net")]
    assert sum(v == "clear" for v in others) <= 2
    assert {"net", "def:off_rtg", "tempo:pace_n"} <= set(res) and set(seasonal.team) == {"T3"}


def test_coach_cli_end_to_end(tmp_path, monkeypatch, capsys):
    from fake_league import box_for, multi_season, team_games_sim
    from gnac_lineups import cli
    from gnac_lineups import teamtrends as TT
    root = tmp_path / "data"
    seasons = [f"{2020 + k}-{(21 + k) % 100:02d}" for k in range(5)]
    for s, (seg, truth) in zip(seasons, multi_season(n_seasons=5, seed=5, games_per_pair=1, team_sd=5.0)):
        d = root / s
        d.mkdir(parents=True)
        seg.to_csv(d / "segments.csv", index=False)
        box_for(seg, truth, seed=1, style_sd=2.5).to_csv(d / "player_box.csv", index=False)
    tg, _ = team_games_sim(seed=0, n_seasons=5)
    monkeypatch.setattr(TT, "load_team_games", lambda root, seasons=None, log=print: tg)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    cli.main(["coach", "--team", "T3", "--start", "2023-24", "--coach", "Test Coach"])
    out = root / "coach" / "t3_2023-24"
    for f in ("coach_report.html", "changes.csv", "strength.csv", "talent.csv", "inherited.csv", "team_players.csv"):
        assert (out / f).exists(), f
    ch = pd.read_csv(out / "changes.csv")
    assert {"results", "offense", "defense", "rotation", "players", "results vs talent"} <= set(ch.group)
    assert set(ch.verdict) <= {"clear", "suggestive", "can't tell"}
    html = (out / "coach_report.html").read_text()
    assert "What changed with Test Coach" in html and "Same players, new coach" in html
    text = capsys.readouterr().out
    assert "Net rating by season" in text and "by chance alone" in text


def test_coach_before_and_through(tmp_path, monkeypatch, capsys):
    """--before picks the comparison seasons, --through drops later ones from the coach's era; every season
    still goes into the models (the season-by-season table keeps all of them)."""
    from fake_league import box_for, multi_season, team_games_sim
    from gnac_lineups import cli
    from gnac_lineups import teamtrends as TT
    root = tmp_path / "data"
    seasons = [f"{2020 + k}-{(21 + k) % 100:02d}" for k in range(6)]
    for s, (seg, truth) in zip(seasons, multi_season(n_seasons=6, seed=5, games_per_pair=1, team_sd=5.0)):
        d = root / s
        d.mkdir(parents=True)
        seg.to_csv(d / "segments.csv", index=False)
        box_for(seg, truth, seed=1, style_sd=2.5).to_csv(d / "player_box.csv", index=False)
    tg, _ = team_games_sim(seed=0, n_seasons=6)
    monkeypatch.setattr(TT, "load_team_games", lambda root, seasons=None, log=print: tg)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    cli.main(["coach", "--team", "T3", "--start", "2023-24", "--before", "2021-22", "2022-23", "--through", "2024-25"])
    text = capsys.readouterr().out
    assert "before: 2021-22, 2022-23 | with the coach: 2023-24, 2024-25" in text
    out = root / "coach" / "t3_2023-24_before_2021-22-23_through_2024-25"
    assert (out / "coach_report.html").exists()
    assert set(pd.read_csv(out / "strength.csv").season) == set(seasons)
    html = (out / "coach_report.html").read_text()
    assert "Seasons before: 2021-22, 2022-23" in html and "2023-24, 2024-25" in html and "2025-26 to" not in html
    cli.main(["coach", "--team", "T3", "--start", "2023-24", "--before", "2023-24"])
    assert "must be before 2023-24" in capsys.readouterr().out


def test_bpm_fit_uses_gnac_players_and_complete_seasons(tmp_path):
    """Non-conference opponents' players are dropped from fits; a season with few conference games so far is
    left out of the seasons used to fit weights."""
    from gnac_lineups.bpm import complete_seasons, gnac_only
    df = pd.DataFrame({"team": ["Saint Martin's", "Westmont", "Western Washington"], "x": [1, 2, 3]})
    assert gnac_only(df).team.tolist() == ["Saint Martin's", "Western Washington"]
    sim = pd.DataFrame({"team": ["T1", "T2"], "x": [1, 2]})
    assert len(gnac_only(sim)) == 2                     # no GNAC teams at all (test data): keep everything

    def write(season, n_conf, n_non):
        rows = [dict(game=f"c{i}", team="Saint Martin's", opponent="Western Washington") for i in range(n_conf)]
        rows += [dict(game=f"n{i}", team="Saint Martin's", opponent="Westmont") for i in range(n_non)]
        (tmp_path / season).mkdir()
        pd.DataFrame(rows).to_csv(tmp_path / season / "segments.csv", index=False)

    write("2024-25", 90, 40)
    write("2025-26", 88, 42)
    write("2026-27", 0, 45)                              # only non-conference games so far
    msgs = []
    assert complete_seasons(tmp_path, ["2024-25", "2025-26", "2026-27"], log=msgs.append) == ["2024-25", "2025-26"]
    assert "leaving out 2026-27" in msgs[0]


def test_standings_simulation_basics():
    from gnac_lineups.standings import remaining_schedule, simulate
    teams = list("ABCDEF")
    r = pd.DataFrame({"net": [12, 6, 2, 0, -6, -14], "se_net": [3.0] * 6}, index=teams)
    played = pd.DataFrame([dict(home="F", away="A", home_won=True), dict(home="B", away="C", home_won=True)])
    rem = remaining_schedule(teams, played)
    assert len(rem) == 28 and ("F", "A") not in rem and ("A", "F") in rem
    s = simulate(r, played, rem, home_edge=3.0, game_sd=16.0, n_sims=5000, tourney_teams=4, bye_teams=2).set_index("team")
    assert abs(s.p_first.sum() - 100) < 1e-6 and abs(s.p_tourney.sum() - 400) < 1e-6
    assert abs(s.proj_wins.sum() - 30) < 1e-6 and s.loc["F", "wins"] == 1 and s.loc["A", "losses"] == 1
    assert s.p_first.idxmax() == "A" and s.loc["F", "p_first"] < 1
    # an explicit schedule replaces the double round robin
    sched = pd.DataFrame({"home": ["A", "B", "F"], "away": ["B", "C", "A"]})
    assert remaining_schedule(teams, played, sched) == [("A", "B")]


def test_weekly_command_builds_site(tmp_path, monkeypatch, capsys):
    from gnac_lineups import cli
    root = tmp_path / "data"
    _early_league(root, seed=4)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    cli.main(["weekly", "--season", "2026-27", "--sims", "2000"])
    site = root / "2026-27" / "site"
    for f in ("index.html", "early_report.html", "standings.csv", "standings_by_week.csv", "power_rankings.csv",
              "player_rankings.csv"):
        assert (site / f).exists(), f
    st = pd.read_csv(site / "standings.csv")
    assert len(st) == 10 and abs(st.p_first.sum() - 100) < 0.5 and (st.wins == 0).all()
    assert abs(st.proj_wins.mean() - 9) < 0.01                      # 18-game double round robin, nothing played yet
    pr = pd.read_csv(site / "player_rankings.csv")
    assert len(pr) == 25 and pr["rank"].tolist() == list(range(1, 26)) and pr.team.str.startswith("T").all()
    html = (site / "index.html").read_text()
    assert "Projected conference standings" in html and "Player rankings" in html and "Odds week by week" in html
    out = capsys.readouterr().out
    assert "Projected standings (double round robin; 0 conference games played)" in out


def _career_league(root, seed=1, n=6):
    from fake_league import box_for, multi_season
    seasons = [f"{2018 + k}-{(19 + k) % 100:02d}" for k in range(n)]
    truths = []
    for s, (seg, truth) in zip(seasons, multi_season(n_seasons=n, seed=seed, games_per_pair=1, team_sd=5.0)):
        (root / s).mkdir(parents=True)
        seg.to_csv(root / s / "segments.csv", index=False)
        box_for(seg, truth, seed=1, style_sd=2.5).to_csv(root / s / "player_box.csv", index=False)
        truths.append(truth.assign(season=s))
    return seasons, pd.concat(truths, ignore_index=True)


def test_career_model_beats_single_season_for_returning_players(tmp_path):
    """All seasons in one lineup model, each player-season pulled toward her own career level: closer to the
    true values than single-season RAPM, most of all for players in their 3rd season or later."""
    from gnac_lineups import career as CR
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    seasons, truth = _career_league(tmp_path)
    rows = CR.load_rows(tmp_path, seasons)
    lv = CR.class_levels(rows, None, gn)
    assert set(lv.values()) == {0, 1, 2, 3}
    single = CR.Design(rows, lv, gn, career=False, use_class=False)
    car = CR.Design(rows, lv, gn)
    rs = CR.ratings(single, single.solve(single.penalty(500, 1e9)), gn)
    rc = CR.ratings(car, car.solve(car.penalty(4000, 1000)), gn)
    corr = {}
    for name, r in (("single", rs), ("career", rc)):
        m = r.merge(truth[["season", "player_key", "true"]], on=["season", "player_key"])
        m = m[(m.possessions >= 100) & (m.level >= 2)]
        corr[name] = np.corrcoef(m.rating, m.true)[0, 1]
    assert corr["career"] > corr["single"] + 0.03
    # a player's rating to predict games = career + class + season deviation
    info = CR.coef_for(car, car.solve(car.penalty(4000, 1000)), seasons[-1], list(rc.player_key.unique())[:5], lv)
    assert len(info["coef_raw"]) == 5 and np.isfinite(info["intercept_raw"])


def test_class_levels_prefer_roster(tmp_path):
    from gnac_lineups import career as CR
    rows = pd.DataFrame({"season": ["2023-24", "2024-25"], "off": [["T1|smith|a"], ["T1|smith|a"]],
                         "def": [["T2|jones|b"], ["T2|jones|b"]]})
    lv = CR.class_levels(rows, None, lambda t: True)
    assert lv[("2023-24", "T1|smith|a")] == 0 and lv[("2024-25", "T1|smith|a")] == 1
    (tmp_path / "2024-25").mkdir()
    pd.DataFrame({"player_key": ["T1|smith|a"], "class_year": [4]}).to_csv(tmp_path / "2024-25" / "roster.csv", index=False)
    lv = CR.class_levels(rows, tmp_path, lambda t: True)
    assert lv[("2024-25", "T1|smith|a")] == 3


def test_career_cli_and_projection_features(tmp_path, monkeypatch, capsys):
    from gnac_lineups import cli
    from gnac_lineups.projections import fit_history
    root = tmp_path / "data"
    root.mkdir()
    seasons, _ = _career_league(root, seed=2)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    cli.main(["career", "--top", "5"])
    out = capsys.readouterr().out
    assert "Expected change with experience" in out and "Predicting a returning player's next-season" in out
    assert (root / "career_ratings.csv").exists() and (root / "career_model.json").exists()
    cr = pd.read_csv(root / "career_ratings.csv")
    assert {"rating", "career", "single_season_rapm", "level"} <= set(cr.columns)
    # projections pick up last season's career rating when it helps on held-out seasons
    fh = fit_history(root, seasons)
    assert {"c_o", "c_d"} <= set(fh["hist"].columns)
    feats = fh["pm"].p["features"]
    assert set(feats) == {"o", "d"} and all("BPM only" in f["loso"] for f in feats.values())


def test_score_cells_with_team_ids():
    """Some sites show an internal team id ("F-11 2-0 (+2)") where the abbreviation usually is; those cells
    are running scores, not plays: same events and scores as the usual layout."""
    import re as _re
    from fake_sidearm import render_wwu
    from gnac_lineups.boxscore import parse_game
    html = render_wwu(simulate(0))
    ids = {"WWU": "F-11", "SM": "F-30263"}
    alt = _re.sub(r"<td>(WWU|SM) (\d+-\d+ \([^)]*\))</td>", lambda m: f"<td>{ids[m.group(1)]} {m.group(2)}</td>", html)
    assert alt != html and "F-11 " in alt
    a, b = parse_game(html, "a"), parse_game(alt, "b")
    assert [e.text for e in a.events] == [e.text for e in b.events]
    assert [(e.away_score, e.home_score) for e in a.events] == [(e.away_score, e.home_score) for e in b.events]
    assert not any(_re.match(r"^F-\d+ ", e.text) for e in b.events)


def test_momentum_expectation_ignores_neighbouring_games():
    """With leave="neighbours", a game's expected margin doesn't use that game or the team's previous/next games: changing the result
    of the previous game leaves this game's expectation unchanged."""
    from fake_league import momentum_sim
    from gnac_lineups import momentum as M
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    tab = M.finish_table(momentum_sim(seed=0, n_seasons=1), gn)
    s1, _ = M.surprises(tab, 280, is_gnac=gn, leave="neighbours")
    t = s1[(s1.team == "T0")].sort_values("k")
    g_prev, g_this = t.game.iloc[4], t.game.iloc[5]
    tab2 = tab.copy()
    m = tab2.game == g_prev
    tab2.loc[m, "margin100"] = -tab2.loc[m, "margin100"] + 40 * np.sign(tab2.loc[m, "home"] + 0.5)
    s2, _ = M.surprises(tab2, 280, is_gnac=gn, leave="neighbours")
    e1 = s1[(s1.team == "T0") & (s1.game == g_this)].expected.iloc[0]
    e2 = s2[(s2.team == "T0") & (s2.game == g_this)].expected.iloc[0]
    assert abs(e1 - e2) < 1e-9


def test_momentum_finds_planted_bounce_back_not_noise():
    from fake_league import momentum_sim
    from gnac_lineups import momentum as M
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    out = {}
    for name, kw in (("none", {}), ("bounce", dict(bounce=5.0))):
        tab = M.finish_table(momentum_sim(seed=3, n_seasons=6, **kw), gn)
        res = M.momentum_analysis(tab, is_gnac=gn, lam=280, n_sims=15, log=lambda *a: None, seed=1)
        out[name] = res["regression"].set_index("term").loc["lost last game"]
    assert out["bounce"].p < 0.05 and 2 < out["bounce"].effect < 10
    assert out["none"].p > 0.05 and abs(out["none"].effect) < 2.5
    assert {"states", "teams", "lag", "form"} <= set(res)


def test_hidden_states_found_when_present():
    from gnac_lineups.momentum import form_test
    rng = np.random.default_rng(0)
    rows = []
    for seq in range(150):
        st = rng.integers(0, 2)
        for k in range(20):
            if rng.random() > 0.9:
                st = 1 - st
            rows.append(dict(season="s", team=f"t{seq}", date=k, game=f"{seq}_{k}", surprise=(6 if st else -6) + rng.normal(0, 8)))
    f = form_test(pd.DataFrame(rows), folds=4)
    assert f["gain_per_game"] > 0.02 and 9 < f["gap"] < 15 and f["states"]["stay"] > 0.8
    iid = pd.DataFrame(rows).assign(surprise=rng.normal(0, 10, len(rows)))
    assert form_test(iid, folds=4)["gain_per_game"] < 0.01


def test_momentum_cli(tmp_path, monkeypatch, capsys):
    from fake_league import momentum_sim
    from gnac_lineups import bpm, cli
    from gnac_lineups import momentum as M
    tab = momentum_sim(seed=2, n_seasons=4, bounce=3.0)
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    monkeypatch.setattr(M, "game_table", lambda root, seasons, is_gnac: M.finish_table(tab, is_gnac))
    monkeypatch.setattr(bpm, "built_seasons", lambda root: sorted(tab.season.unique()))
    monkeypatch.setattr(bpm, "complete_seasons", lambda root, s, log=print: s)
    cli.main(["momentum", "--sims", "8"])
    out = root / "momentum"
    for f in ("momentum_report.html", "games.csv", "states.csv", "regression.csv", "teams.csv"):
        assert (out / f).exists(), f
    html = (out / "momentum_report.html").read_text()
    assert "How teams did after each kind of game" in html and "Hot and cold spells" in html
    assert "All at once (regression)" in capsys.readouterr().out


def test_momentum_leave_one_has_no_bias_without_momentum():
    """Leaving out only the predicted game: on no-momentum leagues the raw after-a-win-as-favourite effect and the
    lag correlation average about zero, so the calibration has (almost) nothing to remove; the old neighbours
    version shows a false letdown."""
    from fake_league import momentum_sim
    from gnac_lineups import momentum as M
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    one, nb, lag = [], [], []
    for seed in range(6):
        tab = M.finish_table(momentum_sim(seed=seed, n_seasons=8), gn)
        o = M.run_stats(tab, 280, gn, hmm=False, leave="one")
        n = M.run_stats(tab, 280, gn, hmm=False, leave="neighbours")
        one.append(o["states"].set_index("state").surprise["won as favourite"])
        nb.append(n["states"].set_index("state").surprise["won as favourite"])
        lag.append(o["lag"]["r"])
    assert abs(np.mean(one)) < 0.35 and abs(np.mean(lag)) < 0.02
    assert np.mean(nb) < np.mean(one) - 0.3


def test_momentum_leave_one_previous_game_never_sees_this_game():
    """This game's expectation, and the previous game's expectation used for its states, come from ratings that
    don't know this game's result."""
    from fake_league import momentum_sim
    from gnac_lineups import momentum as M
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    tab = M.finish_table(momentum_sim(seed=0, n_seasons=1), gn)
    s1, _ = M.surprises(tab, 280, is_gnac=gn)
    g_this = s1[s1.team == "T0"].sort_values("k").game.iloc[5]
    tab2 = tab.copy()
    m = tab2.game == g_this
    tab2.loc[m, "margin100"] = tab2.loc[m, "margin100"] + 50 * np.sign(tab2.loc[m, "home"] + 0.5)
    s2, _ = M.surprises(tab2, 280, is_gnac=gn)
    pick = lambda s: s[(s.team == "T0") & (s.game == g_this)].iloc[0]  # noqa: E731
    assert abs(pick(s1).expected - pick(s2).expected) < 1e-9
    assert abs(pick(s1).prev_expected_here - pick(s2).prev_expected_here) < 1e-9


def _runs(kw, seed=1):
    from fake_league import runs_sim
    from gnac_lineups import runs as R
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    return R.runs_analysis(runs_sim(seed=seed, **kw), is_gnac=gn, lam=280, log=lambda *a: None)


def test_runs_find_planted_response_not_score_effects():
    """A planted 3-point response after runs is found; a 'trailing teams play better' score effect with no run
    response isn't mistaken for one; and nothing shows up when nothing is planted."""
    key = "run (8+ unanswered)"
    yes = _runs(dict(response=3.0))["league"].set_index("term").loc[key]
    assert yes.p < 0.01 and 1.5 < yes.effect < 4
    sc = _runs(dict(trailing=0.15), seed=12)["league"].set_index("term")
    assert sc.loc[key].p > 0.10 and sc.loc["margin: down 15+"].effect > 0.4
    none = _runs({}, seed=12)["league"].set_index("term").loc[key]
    assert none.p > 0.10


def test_runs_team_trait_repeats_only_when_real():
    real = _runs(dict(team_response_sd=3.0, n_seasons=3), seed=13)
    assert real["team_tau"] > 1 and real["repeat"]["split_half"]["r"] > 0.3 and real["repeat"]["year_to_year"]["r"] > 0.3
    noise = _runs({}, seed=13)
    assert noise["repeat"]["split_half"]["p"] > 0.10
    assert {"team", "after_runs", "other", "raw", "shrunk", "lo90", "hi90", "runs"} <= set(real["teams"].columns)


def test_runs_scoring_moments_count_runs_once():
    """A run row is the first moment unanswered points reach the threshold; later points of the run are left
    out; an and-one free throw at the same second joins its basket."""
    import pandas as pd
    from gnac_lineups import runs as R
    ev = []

    def add(t, team, opp, pts, kind="shot"):
        ev.append(dict(season="2020-21", game="G", date="01/01/2021", period=1, clock=600 - t, elapsed=t, team=team,
                       opp=opp, home=team == "A", kind=kind, made=pts > 0, value=pts or 2, reb="", pts=pts))
    add(10, "A", "B", 2)
    add(40, "B", "A", 2)
    add(60, "B", "A", 3)
    add(80, "B", "A", 2)
    add(80, "B", "A", 1, "ft")
    add(100, "B", "A", 2)
    add(130, "B", "A", 2)
    add(150, "A", "B", 2)
    df = R.scoring_moments(pd.DataFrame(ev), {("G", "A"): 0.0, ("G", "B"): 0.0}, run=8, window=240)
    a = df[df.team == "A"].sort_values("elapsed")
    assert a.unanswered.tolist() == [2, 5, 8]
    assert a.run.tolist() == [0, 0, 1]
    assert a.iloc[-1].net == -4 + 2          # next 4 minutes after the run: B scores 2 + 2, A scores 2


def test_runs_cli(tmp_path, monkeypatch, capsys):
    from fake_league import runs_sim
    from gnac_lineups import bpm, cli
    from gnac_lineups import runs as R
    ev = runs_sim(seed=3, n_seasons=2, response=2.0)
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    monkeypatch.setattr(R, "load_events", lambda root, seasons: ev)
    monkeypatch.setattr(bpm, "built_seasons", lambda root: sorted(ev.season.unique()))
    monkeypatch.setattr(bpm, "complete_seasons", lambda root, s, log=print: s)
    cli.main(["runs"])
    out = root / "runs"
    for f in ("runs_report.html", "moments.csv", "league.csv", "teams.csv"):
        assert (out / f).exists(), f
    html = (out / "runs_report.html").read_text()
    assert "Is it a trait?" in html and "Does a timeout help?" in html
    assert "All at once (vs a moment at the same margin and time)" in capsys.readouterr().out


def test_possessions_built_from_events():
    """Possessions: and-one stays in one possession, offensive rebounds continue it, a steal starts the next one
    'after a steal', a defensive rebound 'after defensive rebound', a timeout (even a media one with no team)
    attaches to the next possession."""
    import pandas as pd
    from gnac_lineups import possessions as P
    ev = []

    def add(t, team, kind, made=None, pts=0, reb=""):
        ev.append(dict(season="2020-21", game="G", date="01/01/2021", period=1, clock=600 - t, elapsed=t, team=team,
                       opp={"A": "B", "B": "A"}.get(team), home=team == "A", kind=kind, made=made, value=2, reb=reb, pts=pts))
    add(10, "A", "shot", True, 2)
    add(10, "A", "ft", True, 1)            # and-one: same possession, 3 points
    add(25, "B", "shot", False)
    add(26, "B", "reb", reb="off")         # B keeps it
    add(30, "B", "shot", False)
    add(31, "A", "reb", reb="def")         # A: after defensive rebound
    add(45, "A", "to")
    add(45, "B", "stl")                    # B: after a steal
    add(50, None, "timeout")               # media timeout before B's first action
    add(52, "B", "shot", True, 2)
    add(70, "A", "shot", True, 3)          # A: after opponent score
    p = P.build_possessions(pd.DataFrame(ev))
    assert p.offense.tolist() == ["A", "B", "A", "B", "A"]
    assert p.points.tolist() == [3, 0, 0, 2, 3]
    assert p.start.tolist() == ["start of period", "after opponent score", "after defensive rebound", "after a steal",
                                "after opponent score"]
    assert p.timeout_by.tolist() == ["none", "none", "none", "unknown", "none"]


def _poss(kw, seed=1, shuffles=20):
    from fake_league import possession_sim
    from gnac_lineups import possessions as P
    gn = lambda t: str(t).startswith("T")  # noqa: E731
    return P.possession_analysis(possession_sim(seed=seed, **kw), is_gnac=gn, n_shuffles=shuffles, log=lambda *a: None)


def test_possessions_memory_found_only_when_planted():
    """A planted 5-per-100 boost after scoring is found; with big game-to-game swings and no memory, the shuffle
    comparison keeps it near zero."""
    yes = _poss(dict(memory=5.0), seed=2)["memory"].set_index("term").loc["scored on own previous possession"]
    assert yes.p < 0.05 and 2 < yes.effect < 8
    no = _poss(dict(game_sd=6.0), seed=7)["memory"].set_index("term").loc["scored on own previous possession"]
    assert no.p > 0.10 and abs(no.effect) < 3


def test_possessions_league_rates_and_team_edges():
    res = _poss(dict(steal_edge_sd=12.0), seed=3, shuffles=3)
    lg = res["league"].set_index("start")
    assert lg.per100["after a steal"] > lg.per100["after defensive rebound"] + 8 > lg.per100["after opponent score"]
    assert res["taus"]["offense after a steal"] > 6 and res["repeat"]["offense after a steal"]["r"] > 0.3
    # start mix doesn't fake team differences: nothing planted for these
    assert res["taus"]["offense after a defensive rebound"] < 3


def test_possessions_cli(tmp_path, monkeypatch, capsys):
    from fake_league import possession_sim
    from gnac_lineups import bpm, cli
    from gnac_lineups import runs as R
    ev = possession_sim(seed=4, n_seasons=2)
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "canonical_team", lambda t: t if str(t).startswith("T") else None)
    monkeypatch.setattr(R, "load_events", lambda root, seasons: ev)
    monkeypatch.setattr(bpm, "built_seasons", lambda root: sorted(ev.season.unique()))
    monkeypatch.setattr(bpm, "complete_seasons", lambda root, s, log=print: s)
    cli.main(["possessions", "--shuffles", "5"])
    out = root / "possessions"
    for f in ("possessions_report.html", "possessions.csv", "league.csv", "memory.csv", "teams.csv"):
        assert (out / f).exists(), f
    html = (out / "possessions_report.html").read_text()
    assert "the Markov question" in html and "Defense right after scoring" in html
    assert "Does the previous possession matter?" in capsys.readouterr().out