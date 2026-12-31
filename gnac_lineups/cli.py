"""Command line entry point.

Every command takes --season (default 2025-26). Results go to data/<season>/; downloaded
pages are shared in data/html/.

  python -m gnac_lineups run --season 2025-26            # discover + fetch + build + lineups
  python -m gnac_lineups discover --season 2024-25       # -> data/2024-25/games.csv
  python -m gnac_lineups fetch                           # download every game in games.csv
  python -m gnac_lineups build                           # parse -> segments.csv, issues.csv
  python -m gnac_lineups lineups --min-minutes 20        # -> lineups_5.csv (and 2/3-man)
  python -m gnac_lineups players --min-minutes 150       # -> players_rapm.csv (RAPM + on/off)
  python -m gnac_lineups teams                           # -> teams.csv, teams_ranks.csv, teams_report.html
  python -m gnac_lineups teamgames                       # all built seasons -> data/teamgames.csv (mixed model input)
  python -m gnac_lineups bpm                             # GNAC box plus-minus fitted on all seasons
  python -m gnac_lineups bpm --apply-season 2026-27      # score the current season with it
  python -m gnac_lineups momentum                        # do teams respond to wins and losses?
  python -m gnac_lineups runs                            # how do teams respond to opponent runs?
  python -m gnac_lineups possessions                     # possession chains: starts, team edges, memory
  python -m gnac_lineups stability                       # when do BPM, bpm_raw and RAPM become stable?
  python -m gnac_lineups inspect <url-or-file>           # check parsing of one game
  python -m gnac_lineups check --season 2024-25          # run those checks on every game of a season
  python -m gnac_lineups build --html-dir saved_pages/   # use pages you saved yourself
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from .aggregate import lineup_table, segment_rows
from .boxscore import parse_game
from .config import GNAC_TEAMS, canonical_team, norm
from .fetch import Fetcher
from .lineups import build_segments
from .schedule import discover

ROOT = Path("data")          # data/html = downloaded pages (shared); data/<season>/ = that season's results
DATA = ROOT / "2025-26"      # set from --season in main()
DEFAULT_SEASON = "2025-26"

# results files that used to live directly in data/ (before per-season folders)
_OLD_FILES = ["games.csv", "segments.csv", "events.csv", "issues.csv", "games_parsed.csv", "players.csv",
              "player_box.csv", "lineups_2.csv", "lineups_3.csv", "lineups_4.csv", "lineups_5.csv",
              "players_rapm.csv", "validate_top10.csv", "validate_prediction.csv", "teams.csv",
              "teams_ranks.csv", "teams_report.html"]


def _migrate_old_layout():
    """Move results written by older versions (data/*.csv) into data/<season>/ once.
    The season is read from the box score URLs in games.csv (".../stats/2025-26/...")."""
    old = [f for f in _OLD_FILES if (ROOT / f).exists()]
    if not old:
        return
    season = DEFAULT_SEASON
    if (ROOT / "games.csv").exists():
        m = re.search(r"/stats/(\d{4}-\d{2})/", (ROOT / "games.csv").read_text(errors="replace"))
        if m:
            season = m.group(1)
    dest = ROOT / season
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for f in old:
        if not (dest / f).exists():
            (ROOT / f).rename(dest / f)
            moved.append(f)
    if moved:
        print(f"(Moved {len(moved)} existing result files from data/ into data/{season}/ - "
              f"results are now kept per season. Downloaded pages stay in data/html/.)")


def cmd_discover(a):
    f = Fetcher(ROOT / "html", delay=a.delay)
    print(f"Finding {a.season} games ({'conference only' if not a.all_games else 'all games'})...")
    games = discover(f, a.season, conference_only=not a.all_games)
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(games).drop_duplicates("url").to_csv(DATA / "games.csv", index=False)
    print(f"{len(games)} box score links -> {DATA/'games.csv'}")


def cmd_fetch(a):
    """Download all box scores: one worker per site, run in parallel.
    Each site still gets at most one request every --delay seconds."""
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from urllib.parse import urlparse

    games = pd.read_csv(DATA / "games.csv")
    by_host = defaultdict(list)
    for url in games.url:
        by_host[urlparse(url).netloc].append(url)
    total, done, lock = len(games), [0], Lock()

    def worker(host, urls):
        f = Fetcher(ROOT / "html", delay=a.delay)   # own session + own timer per site
        failed = 0
        for url in urls:
            cached = f.path_for(url).exists()
            try:
                f.get(url)
                msg = "cached " if cached else "fetched"
            except Exception as ex:  # noqa: BLE001
                msg, failed = f"FAILED ({ex})", failed + 1
            with lock:
                done[0] += 1
                if not cached or msg.startswith("FAILED"):
                    print(f"[{done[0]}/{total}] {msg} {url}")
        return host, len(urls), failed

    print(f"Fetching {total} box scores from {len(by_host)} sites in parallel ({a.delay}s between requests per site)...")
    with ThreadPoolExecutor(max_workers=len(by_host) or 1) as ex:
        results = list(ex.map(lambda kv: worker(*kv), by_host.items()))
    for host, n, failed in sorted(results):
        print(f"  {host}: {n} pages" + (f", {failed} FAILED" if failed else ""))


def _load_pages(a):
    if a.html_dir:
        for p in sorted(Path(a.html_dir).iterdir()):
            if p.suffix.lower() in (".html", ".htm"):
                yield str(p), p.read_text(encoding="utf-8", errors="replace")
            elif p.suffix.lower() == ".pdf":
                from .pdfgame import pdf_to_html
                try:
                    yield str(p), pdf_to_html(str(p))
                except Exception as ex:  # noqa: BLE001
                    print(f"  ! could not read {p.name}: {ex}")
        return
    f = Fetcher(ROOT / "html")
    for url in pd.read_csv(DATA / "games.csv").url:
        p = f.path_for(url)
        if p.exists():
            yield url, p.read_text(encoding="utf-8", errors="replace")


def _norm_date(d):
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$", d or "")
    if not m:
        return ""
    y = int(m.group(3)) % 100
    return f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{y:02d}"


def build_all(pages, conference_only=True, keep_bad=False, log=print):
    """Parse every page; when a game appears on both schools' sites keep the better copy."""
    from collections import Counter
    copies = {}   # game signature -> list of parsed copies
    issues = []
    non_conf = Counter()
    for src, html in pages:
        try:
            g = parse_game(html, src)
        except Exception as ex:  # noqa: BLE001
            log(f"  ! could not parse {src}: {ex}")
            issues.append(dict(game=src, issue=f"parse failed: {ex}"))
            continue
        if conference_only and not (canonical_team(g.away) and canonical_team(g.home)):
            for name in (g.away, g.home):
                if not canonical_team(name):
                    non_conf[name] += 1
            continue
        segs, iss = build_segments(g, src)
        problems = game_problems(g, segs, iss)
        teams = tuple(sorted([(g.away_canon, g.away_pts), (g.home_canon, g.home_pts)], key=str))
        date = _norm_date(g.date)
        # date + teams + score identifies a game; without a date fall back to the opening plays
        sig = (teams, date) if date else (teams, tuple(norm(e.text) for e in g.events[:8]))
        copies.setdefault(sig, []).append(dict(g=g, segs=segs, iss=iss, problems=problems, src=src))

    if non_conf:
        log("Box scores skipped as non-conference because of these team names "
            "(add any GNAC ones to aliases in config.py):")
        for name, n in non_conf.most_common():
            log(f"   {n:3d}  {name!r}")
    results, summary = [], []
    for sig, cs in copies.items():
        cs.sort(key=lambda c: (len(c["problems"]), len(c["iss"])))
        best = cs[0]
        for c in cs:
            g, segs, iss, problems = c["g"], c["segs"], c["iss"], c["problems"]
            if c is best:
                status = "ok" if not problems else "EXCLUDED: " + "; ".join(problems)
                if not problems or keep_bad:
                    results.append((g, segs))
                issues.extend(dict(game=c["src"], issue=x) for x in iss)
            else:
                status = "duplicate (other site's copy used)" + ("" if not problems else " - this copy had: " + "; ".join(problems))
            subs = {s: sum(1 for e in g.events if e.play.kind == "sub"
                           for p in e.play.sub_in + e.play.sub_out if p.team == s) for s in ("away", "home")}
            summary.append(dict(game=c["src"], date=g.date, away=g.away_canon, home=g.home_canon,
                                away_pts=g.away_pts, home_pts=g.home_pts, events=len(g.events),
                                away_subs=subs["away"], home_subs=subs["home"], segments=len(segs),
                                issues=len(iss), status=status))
    return results, issues, summary


def game_problems(g, segs, iss):
    """Reasons a game's lineup data can't be trusted (empty list = fine)."""
    out = []
    if not g.events:
        return ["no play-by-play found"]
    if any("!=" in w and "final" in w for w in g.warnings):
        out.append("final PBP score doesn't match box score")
    if any("running-score" in w for w in g.warnings):
        out.append("running score not found")
    for s in ("away", "home"):
        if not any(p.team == s for e in g.events if e.play.kind == "sub" for p in e.play.sub_in + e.play.sub_out):
            out.append(f"no substitutions found for {s} team")
    from .boxscore import minutes_check
    # box MIN is computed from the same sub log (errors included), so lineup repairs can
    # move a player 2-4 minutes; parsing failures show up as much bigger gaps
    mins_bad = minutes_check(g, segs, tol=4)
    if len(mins_bad) >= 2:
        out.append(f"{len(mins_bad)} players' minutes differ from box score by >4")
    total = sum(sg.seconds for sg in segs) or 1
    bad = sum(sg.seconds for sg in segs if any(len(sg.lineup[s]) != 5 for s in ("away", "home")))
    if bad / total > 0.05:
        out.append(f"{100*bad/total:.0f}% of time without exactly 5 per side")
    unmatched = sum(1 for e in g.events if e.play.kind == "sub" and not (e.play.sub_in or e.play.sub_out))
    if unmatched > 3:
        out.append(f"{unmatched} substitutions name no known player")
    unmatched = sum(1 for e in g.events if e.play.kind != "timeout" and not e.team)
    if unmatched / len(g.events) > 0.15:
        out.append(f"{unmatched} plays not matched to a team")
    return out


def cmd_build(a):
    results, issues, summary = build_all(_load_pages(a), conference_only=not a.all_games,
                                         keep_bad=getattr(a, "keep_bad", False))
    seg_df, display = segment_rows(results)
    DATA.mkdir(parents=True, exist_ok=True)
    seg_df.to_csv(DATA / "segments.csv", index=False)
    pd.DataFrame(issues, columns=["game", "issue"]).to_csv(DATA / "issues.csv", index=False)
    pd.DataFrame(summary).to_csv(DATA / "games_parsed.csv", index=False)
    pd.Series(display).rename_axis("player_key").rename("name").to_csv(DATA / "players.csv")
    from .box import game_box
    box_rows = [r for g, _ in results for r in game_box(g)]
    pd.DataFrame(box_rows).to_csv(DATA / "player_box.csv", index=False)
    from .teams import tag_events
    ev = [r for g, _ in results for r in tag_events(g)]
    pd.DataFrame(ev).to_csv(DATA / "events.csv", index=False)
    sm = pd.DataFrame(summary)
    bad = sm[sm.status.str.startswith("EXCLUDED")] if len(sm) else sm
    dup = sm.status.str.startswith("duplicate").sum() if len(sm) else 0
    print(f"Read {len(sm)} pages = {len(sm) - dup} games ({dup} duplicate copies from the other school's site): "
          f"{len(results)} used, {len(bad)} excluded -> {DATA}/games_parsed.csv, issues.csv, segments.csv, events.csv, player_box.csv")
    if len(sm):
        per_team = pd.concat([sm[~sm.status.str.startswith("duplicate")].away,
                              sm[~sm.status.str.startswith("duplicate")].home]).value_counts()
        print("Conference games found per team: " + ", ".join(f"{t} {n}" for t, n in per_team.items()))
    if len(bad):
        print("Excluded games (run `inspect` on one to see why):")
        for r in bad.head(20).itertuples():
            print(f"  {r.away} @ {r.home} {r.away_pts}-{r.home_pts}: {r.status[10:]}\n     {r.game}")


def cmd_lineups(a):
    seg_df = pd.read_csv(DATA / "segments.csv")
    display = pd.read_csv(DATA / "players.csv").set_index("player_key").name.to_dict()
    for size in a.sizes:
        t = lineup_table(seg_df, display, size=size, min_minutes=a.min_minutes if size == 5 else a.min_minutes * 2)
        out = DATA / f"lineups_{size}.csv"
        t.drop(columns="lineup_key").to_csv(out, index=False)
        print(f"{len(t)} {size}-player groups -> {out}")
        if size == 5:
            with pd.option_context("display.width", 200, "display.max_colwidth", 80):
                print(f"\nTop {a.top} 5-player lineups by net rating (min {a.min_minutes} min):")
                print(t.head(a.top)[["team", "lineup", "minutes", "plus_minus", "off_rtg", "def_rtg", "net_rtg"]]
                      .to_string(index=False))


def cmd_players(a):
    if a.history:
        return cmd_players_history(a)
    from .players import player_table
    seg = pd.read_csv(DATA / "segments.csv")
    display = pd.read_csv(DATA / "players.csv").set_index("player_key").name.to_dict()
    if "side" not in seg.columns:
        print("  (segments.csv is from an older build: no home-court term. Re-run `build` to add it.)")
    box = None
    if a.prior == "box":
        if (DATA / "player_box.csv").exists():
            box = pd.read_csv(DATA / "player_box.csv")
        else:
            print("  (no data/player_box.csv yet: re-run `build` to use the box-score prior; fitting without it)")
    print("Fitting player model" + (" with box-score prior..." if box is not None else "..."))
    out, info = player_table(seg, display, lam=a.lam, model=a.model, box=box)
    if box is not None:
        co = info["box_coefs"]
        print("  box-score prior: points of RAPM per +1 per-100-possession of each stat:")
        print("    offense " + ", ".join(f"{s} {co[s]:+.2f}" for s in ("pts", "fga", "fg3a", "fta", "ast", "tov", "oreb"))
              + " | defense " + ", ".join(f"{s} {co[s]:+.2f}" for s in ("dreb", "stl", "blk", "pf")))
    out.insert(2, "gnac", out.team.map(lambda t: canonical_team(t) is not None))
    out.drop(columns="player_key").to_csv(DATA / "players_rapm.csv", index=False)
    n_other = int((~out.gnac).sum())
    print(f"  league average {info['intercept']} pts/100, home-court edge {info['home_adv']:+} per 100 for the home offense")
    print(f"{len(out)} players -> data/players_rapm.csv"
          + (f" ({n_other} from non-conference opponents: used in the fit, hidden below; --all-teams to show)"
             if n_other and not a.all_teams else ""))
    show = out[out.minutes >= a.min_minutes]
    if not a.all_teams:
        show = show[show.gnac]
    team = a.model == "team"
    rel_col = "rapm_rel" if team else "rapm_vs_team"
    cols = ["player", "team", "minutes", "rapm", "rapm_lo90", "rapm_hi90", "o_rapm", "d_rapm", rel_col, "team_net"]
    if box is not None:
        cols.insert(6, "box_prior")
    with pd.option_context("display.width", 220):
        tn = pd.Series(info["teams"]).sort_values(ascending=False)
        tn = tn[[t for t in tn.index if canonical_team(t) is not None or a.all_teams]]
        print("\nTeam ratings (net points per 100 possessions vs. average, home-court adjusted):")
        print("  " + ", ".join(f"{t} {v:+.1f}" for t, v in tn.items()))
        if team:
            print("  (--model team is experimental: its 90% ranges ran about 1.5x too narrow in simulated seasons)")
        print(f"\nTop {a.top} by RAPM (points per 100 possessions vs. an average player; min {a.min_minutes} min):")
        print(show.head(a.top)[cols].to_string(index=False))
        rel = show.sort_values(rel_col, ascending=False)
        print(f"\nTop {a.top} relative to their own teammates ({rel_col}: rating minus her team's average):")
        print(rel.head(a.top)[["player", "team", "minutes", rel_col, "rapm", "team_net"]].to_string(index=False))
        clear = show[show.rapm_lo90 > 0]
        print(f"\n{len(clear)} players whose whole 90% range is above zero (clearly above average): "
              + ", ".join(clear.player.head(15)))
        print("\nBest player on each team:")
        print(show.groupby("team").head(1)[cols].sort_values("rapm", ascending=False).to_string(index=False))

    if a.validate:
        from .validate import run
        summary, top_df, oos = run(seg, display, info["lam"], out, splits=a.splits,
                                   min_poss=a.min_poss, top=10, model=a.model, team_lam=info.get("team_lam"),
                                   box=box)
        top_df.to_csv(DATA / "validate_top10.csv", index=False)
        oos.to_csv(DATA / "validate_prediction.csv", index=False)
        s = summary
        rel_line = (f"\n  vs-teammates half-season vs half-season r = {s['rel_half_r']:.2f}  -> estimated full-season "
                    f"reliability {s['rel_full_reliability']:.2f}") if "rel_half_r" in s else ""
        with pd.option_context("display.width", 200):
            print(oos.drop(columns="stint_mse").to_string(index=False))
            print(f"""
Summary
  {'RAPM + prior' if box is not None else 'RAPM   '} half-season vs half-season r = {s['rapm_half_r']:.2f}  -> estimated full-season reliability {s['rapm_full_reliability']:.2f}{rel_line}
  on/off  half-season vs half-season r = {s['onoff_half_r']:.2f}  -> estimated full-season reliability {s['onoff_full_reliability']:.2f}
  ({s['players_compared']} GNAC players compared per split)
  Reliability reads like a test-retest score: ~0.7+ = rankings mostly signal, ~0.5 = tiers only,
  under ~0.3 = mostly noise.

How often each full-season top-10 player stays top 10 using only half the games:""")
            print(top_df[["player", "team", "pct_of_half_fits_in_top10"]].to_string(index=False))
        print("\n-> data/validate_prediction.csv, data/validate_top10.csv")


def cmd_teams(a):
    from .teams import METRIC_GROUPS, team_profiles, team_ranks
    ev = pd.read_csv(DATA / "events.csv", low_memory=False)
    if "zone" not in ev.columns:
        print("data/events.csv is from an older build: re-run `python -m gnac_lineups build` first.")
        return
    for col in ("paint", "fastbreak", "second_chance", "off_turnover", "home"):
        ev[col] = ev[col].fillna(False).astype(bool)
    seg = pd.read_csv(DATA / "segments.csv")
    prof = team_profiles(ev, seg, conference_only=not a.all_teams)
    prof = prof.sort_values("net_rtg", ascending=False)
    lg = prof.mean(numeric_only=True).round(1).rename("GNAC average")
    out = pd.concat([prof, lg.to_frame().T])
    out.to_csv(DATA / "teams.csv")
    team_ranks(prof).to_csv(DATA / "teams_ranks.csv")
    short = {t: t.replace("Washington", "Wash.").replace("Northwest Nazarene", "NNU").replace("Alaska Anchorage", "UAA")
             .replace("Seattle Pacific", "SPU").replace("Simon Fraser", "SFU").replace("Saint Martin's", "SMU")
             .replace("MSU Billings", "MSUB").replace("Western Oregon", "WOU").replace("Central Wash.", "CWU")
             .replace("Western Wash.", "WWU") for t in out.index}
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for group, cols in METRIC_GROUPS.items():
            cols = [c for c in cols if c in out.columns]
            print(f"\n{group}")
            print(out[cols].rename(index=short).to_string())
        if len(prof) >= 6:
            print("\nWhich team traits go with winning? Correlation of each trait with net rating across "
                  f"{len(prof)} teams (only {len(prof)} data points: treat as hints, not findings)")
            num = prof.select_dtypes("number").drop(columns=["net_rtg", "off_rtg", "def_rtg", "ppg", "opp_ppg", "games"],
                                                    errors="ignore")
            cor = num.corrwith(prof.net_rtg).dropna().sort_values()
            print("  most positive: " + ", ".join(f"{k} {v:+.2f}" for k, v in cor.tail(6)[::-1].items()))
            print("  most negative: " + ", ".join(f"{k} {v:+.2f}" for k, v in cor.head(6).items()))
    print("\n-> data/teams.csv (all metrics + GNAC average), data/teams_ranks.csv (1 = best in the GNAC)")
    if not a.no_charts:
        cmd_charts(a)


def cmd_teamgames(a):
    from .teamgames import EXEC, NEUTRAL, STYLE, build_teamgames
    print("Building the team-game table" + (" (with talent measures)" if not a.no_talent else "") + "...")
    df = build_teamgames(ROOT, seasons=a.seasons, talent=not a.no_talent)
    if df.empty:
        print("No seasons with a current build found under data/. Run `build --season <season>` first.")
        return
    if not a.all_games:
        # seasons built with --all-games also hold non-conference games; the mixed models are about GNAC teams
        conf = df.team.map(lambda t: canonical_team(t) is not None) & df.opponent.map(lambda t: canonical_team(t) is not None)
        if (~conf).any():
            print(f"  leaving out {int((~conf).sum() // 2)} non-conference games (use --all-games to keep them)")
        df = df[conf].reset_index(drop=True)
    out = ROOT / "teamgames.csv"
    df.to_csv(out, index=False)
    g = df.drop_duplicates("game")
    print(f"\n{len(df)} team-game rows ({len(g)} games, {df.groupby(['season', 'team']).ngroups} team-seasons) -> {out}")
    print("Games per season: " + ", ".join(f"{s} {n}" for s, n in g.groupby("season").size().items())
          + f" | tournament games: {int(g.tournament.sum())}")
    if "talent_returning" in df:
        miss = df.drop_duplicates(["season", "team"]).talent_returning.isna().sum()
        print(f"Talent measures: {df.drop_duplicates(['season', 'team']).shape[0] - miss} team-seasons have them; "
              f"{miss} don't (their previous season isn't built, e.g. the first season)")
    flagged = df[df.unusual != ""].drop_duplicates(["season", "team"])
    for r in flagged.itertuples():
        print(f"Flagged: {r.team} {r.season}: {r.unusual}")
    print(f"\nColumns: outcome margin_per100 (and win); style {', '.join(STYLE)}; neutral-state versions *_n "
          f"({', '.join(NEUTRAL[:3])}, ...); each style column also as *_season (between) and *_within; "
          f"execution {', '.join(EXEC)}; talent talent_returning, returning_min_pct, talent_roster, prev_team_net. "
          "See README 'Team-game table'.")


def _names(seasons):
    names = {}
    for s in seasons:
        p = ROOT / s / "players.csv"
        if p.exists():
            names.update(pd.read_csv(p).set_index("player_key").name.to_dict())
    return names


def cmd_bpm(a):
    from .bpm import BPMModel, apply_to_season, best_predictor, built_seasons, complete_seasons, fit_all
    model_path = ROOT / "bpm_model.json"
    seasons = a.seasons or complete_seasons(ROOT, [s for s in built_seasons(ROOT) if s != a.apply_season])
    if a.apply_season:
        if not model_path.exists():
            print("No saved BPM model yet: fitting one on the other seasons first...")
        else:
            model = BPMModel.load(model_path)
    if not a.apply_season or not model_path.exists():
        if len(seasons) < 2:
            print(f"Need at least 2 built seasons with player_box.csv; found {seasons}. Re-run `build` for each season.")
            return
        print(f"Fitting the GNAC box plus-minus on {len(seasons)} seasons: {', '.join(seasons)}")
        model, out, loso, yy, _ = fit_all(ROOT, seasons, min_poss=a.min_poss)
        if len(yy):
            # team-adjusted vs box-only BPM: keep whichever predicts next season better
            _, _, means = best_predictor(yy)
            model.recommended = "bpm_raw" if means.get("bpm_raw", -1) > means.get("bpm", -1) else "bpm"
        model.save(model_path)
        names = _names(seasons)
        out.insert(2, "player", out.player_key.map(lambda k: names.get(k, k.split("|")[1])))
        out.round(2).to_csv(ROOT / "bpm_player_seasons.csv", index=False)
        w = model.weights_per_stat()
        print("\nPoints of impact per 100 possessions for +1 of each stat per 100 possessions on the floor:")
        print("  offense: " + ", ".join(f"{s} {w[s]:+.2f}" for s in model.off["stats"]))
        print("  defense: " + ", ".join(f"{s} {w[s]:+.2f}" for s in model.dfn["stats"]))
        print(f"  (fitted on {model.off['n']} player-seasons with {a.min_poss}+ possessions)")
        with pd.option_context("display.width", 200):
            if len(loso):
                print("\nLeave-one-season-out: BPM from the other seasons' weights vs that season's lineup RAPM "
                      "(correlation, possession-weighted):")
                print(loso.round(2).to_string(index=False))
            if len(yy):
                print("\nYear to year: how well each rating predicts the same player's lineup RAPM next season "
                      "(same team, consecutive seasons):")
                print(yy.round(2).to_string(index=False))
                best, r, means = best_predictor(yy)
                print("  average: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(means.items(), key=lambda t: -t[1])))
                print(f"  -> best predictor of next season: {best} (r = {r:.2f}). Use it for preseason projections.")
                print("  (bpm = team-adjusted, bpm_raw = box score only, rapmXX_bpmYY = blends. Next season's lineup RAPM "
                      "is itself noisy, so even a perfect rating would score well below 1.)")
        rec = model.recommended
        print(f"\nUsing {'box-only BPM (bpm_raw)' if rec == 'bpm_raw' else 'team-adjusted BPM (bpm)'} as the headline "
              "rating: it predicted next season better in the year-to-year test.")
        last = out[out.season == seasons[-1]].sort_values(rec, ascending=False)
        last = last[last.possessions >= a.min_poss]
        print(f"\nTop {rec} in {seasons[-1]} ({a.min_poss}+ possessions):")
        cols = ["player", "team", "possessions", "bpm", "o_bpm", "d_bpm", "bpm_raw", "rapm"]
        print(last.head(a.top)[cols].round(1).to_string(index=False))
        print(f"\n-> {model_path} (the fitted weights), {ROOT / 'bpm_player_seasons.csv'} (every player-season)")
        left_out = [s for s in built_seasons(ROOT) if s not in seasons and s != a.apply_season]
        if left_out and not a.seasons:
            print(f"   Season(s) in progress left out of the fit: {', '.join(left_out)}. Score them with the saved "
                  f"weights: bpm --apply-season {left_out[-1]}")
    if a.apply_season:
        s = a.apply_season
        if not (ROOT / s / "player_box.csv").exists():
            print(f"No built data for {s} yet: run discover / fetch / build --season {s} (with --all-games early in the season).")
            return
        cur = apply_to_season(model, ROOT, s)
        names = _names([s])
        cur.insert(2, "player", cur.player_key.map(lambda k: names.get(k, k.split("|")[1])))
        cur = cur.sort_values(model.recommended, ascending=False)
        cur["gnac"] = cur.team.map(lambda t: canonical_team(t) is not None)
        cur.round(2).to_csv(ROOT / s / "bpm.csv", index=False)
        n_gnac = int(cur.gnac.sum())
        print(f"\n{s}: BPM from the saved weights for {n_gnac} GNAC players, sorted by {model.recommended} "
              "(lineup RAPM shown for comparison; early in the season it is very noisy)")
        if n_gnac < len(cur):
            print(f"  ({len(cur) - n_gnac} non-conference opponents' players are in bpm.csv, marked gnac=False, "
                  "but not listed: their numbers come from one or two games)")
        show = cur[(cur.possessions >= a.min_poss_apply) & (cur.gnac | (n_gnac == 0))]
        print(show.head(a.top)[["player", "team", "possessions", "bpm", "o_bpm", "d_bpm", "bpm_raw", "rapm"]]
              .round(1).to_string(index=False))
        print(f"-> {ROOT / s / 'bpm.csv'}")


def cmd_rosters(a):
    from .rosters import fetch_rosters
    print(f"Fetching {a.season} rosters (class year, position, height, previous school)...")
    f = Fetcher(ROOT / "html", delay=a.delay)
    ros = fetch_rosters(f, a.season)
    if ros.empty:
        print("No rosters found. The sites may not have posted them yet, or use a layout the parser doesn't know "
              "(send me one roster page's HTML).")
        return
    DATA.mkdir(parents=True, exist_ok=True)
    ros.to_csv(DATA / "roster.csv", index=False)
    with pd.option_context("display.width", 200):
        tab = ros.pivot_table(index="team", columns="class_name", values="player_key", aggfunc="count", fill_value=0)
        tab["players"] = tab.sum(axis=1)
        print(tab.to_string())
    missing = sorted(set(t["name"] for t in GNAC_TEAMS) - set(ros.team))
    if missing:
        print("No roster read for: " + ", ".join(missing))
    print(f"-> data/{a.season}/roster.csv")


def cmd_backtest(a):
    from .projections import DEFAULT_LAM, backtest
    targets = a.targets or [a.season]
    parts = []
    for t in targets:
        print(f"Backtesting {t}: rate players from the first part of the season, predict the rest")
        try:
            res, pm, _ = backtest(ROOT, t, fractions=tuple(a.fractions), Ks=tuple(a.K), lam=a.lam or DEFAULT_LAM,
                                  career=a.career)
        except (ValueError, FileNotFoundError) as e:
            print(f"  skipped: {e}")
            continue
        p = pm.p
        under = (lambda side: f" {p[side]['under']:+.2f} if Fr/So last season") if p["use_class"] else (lambda side: "")
        print(f"  projection: offense next season = {p['o']['a']:+.2f} + {p['o']['b']:.2f} x last season's BPM{under('o')}; "
              f"defense = {p['d']['a']:+.2f} + {p['d']['b']:.2f} x last season's BPM{under('d')} "
              f"({p['n_returning']} returning player-seasons)")
        parts.append(res.assign(season=t))
    if not parts:
        return
    r = pd.concat(parts, ignore_index=True)
    r.to_csv(ROOT / "backtest.csv", index=False)
    with pd.option_context("display.width", 200):
        print("\nError predicting the margin of each remaining game (RMSE, points; lower is better), by share of "
              "the season already played:")
        print(r.pivot_table(index="method", columns="fraction", values="margin_rmse").round(2).to_string())
        print("\nCorrelation of predicted and actual margins (higher is better):")
        print(r.pivot_table(index="method", columns="fraction", values="margin_corr").round(2).to_string())
        print("\nWinner picked correctly (%):")
        print(r.pivot_table(index="method", columns="fraction", values="winner_pct").round(1).to_string())
    hist = r[r.method.str.startswith("history")]
    if len(hist):
        best = hist.groupby("method").margin_rmse.mean().idxmin()
        print(f"\n-> best history setting: {best}. Use it with: players --history --season <current> "
              f"--K {best.split('=')[1]}")
    print(f"-> {ROOT / 'backtest.csv'}")


def cmd_players_history(a):
    from .early import opponent_adjusted_projections
    from .projections import DEFAULT_LAM, rate_upto, season_context
    print(f"Rating {a.season} players from history" + (f" with games through {a.as_of}" if a.as_of else "") + "...")
    try:
        ctx = season_context(ROOT, a.season, lam=a.lam or DEFAULT_LAM)
        # non-conference opponents' players start at their team's strength estimated from the games (as in
        # `early` and `weekly`), so beating weak non-conference teams isn't counted as beating GNAC-level ones
        proj, opp_tab = opponent_adjusted_projections(ctx, as_of=a.as_of, is_gnac=lambda t: canonical_team(t) is not None,
                                                      log=lambda *x: None)
        out, n_games, _ = rate_upto(ctx, as_of=a.as_of, K=a.K, proj=proj)
        fh = ctx["fh"]
    except ValueError as e:
        print(f"  {e}")
        return
    if opp_tab is not None:
        ng = opp_tab[~opp_tab.gnac]
        print(f"  non-conference opponents adjusted for: {len(ng)} teams, on average {ng.net.mean():+.1f} per 100 "
              "vs an average GNAC team")
    names = _names(fh["train"] + [a.season])
    if (DATA / "roster.csv").exists():
        ros = pd.read_csv(DATA / "roster.csv")
        names.update(ros.set_index("player_key").name.to_dict())
        keep = ["player_key", "class_name", "position", "previous_school"]
        out = out.merge(ros[[c for c in keep if c in ros]].drop_duplicates("player_key"), on="player_key", how="left")
    out["player"] = out.player_key.map(lambda k: names.get(k, k.split("|")[1]))
    out["gnac"] = out.team.map(lambda t: canonical_team(t) is not None)
    p = fh["pm"].p
    print(f"  {n_games} games so far. Projection: next season = {p['o']['a']:+.2f} + {p['o']['b']:.2f} x last season "
          f"(offense), {p['d']['a']:+.2f} + {p['d']['b']:.2f} x (defense); K = {a.K:g} possessions")
    cols = ["player", "team", "kind", "possessions", "rapm", "rapm_lo90", "rapm_hi90", "o_rapm", "d_rapm", "proj",
            "weight_on_projection"]
    if "class_name" in out:
        cols.insert(3, "class_name")
    out = out[cols + [c for c in out.columns if c not in cols]]
    out.round(2).to_csv(DATA / "players_history.csv", index=False)
    stamp = a.as_of or (str(pd.to_datetime(pd.read_csv(DATA / "segments.csv").date, errors="coerce", format="mixed")
                            .max().date()) if n_games else pd.Timestamp.today().strftime("%Y-%m-%d"))
    snap = DATA / "snapshots"
    snap.mkdir(exist_ok=True)
    out.round(2).to_csv(snap / f"players_{stamp}.csv", index=False)
    show = out[out.gnac & (out.possessions >= a.min_poss_history)] if n_games else out[out.gnac]
    with pd.option_context("display.width", 220):
        print(f"\nTop {a.top} ({'preseason projection' if not n_games else 'projection + games so far'}; "
              "points per 100 possessions vs. an average player):")
        print(show.head(a.top)[[c for c in cols if c in show]].round(1).to_string(index=False))
        print("\nTeam depth (sum of each team's 8 best current ratings; a rough guide, ignores who plays most):")
        top8 = out[out.gnac].groupby("team").head(8).groupby("team").rapm.sum().sort_values(ascending=False)
        print("  " + ", ".join(f"{t} {v:+.1f}" for t, v in top8.items()))
    print(f"\n-> data/{a.season}/players_history.csv, data/{a.season}/snapshots/players_{stamp}.csv "
          "(one per run: compare snapshots to see who is rising or falling)")


def _run_early(a):
    """Compute and write the early-season analysis (CSVs + report). Returns (res, ctx, style, through) or None."""
    from .earlycharts import build_early_report
    from .early import early_season, style_for
    from .projections import DEFAULT_LAM, season_context
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    if not (DATA / "segments.csv").exists():
        print(f"No games built for {a.season} yet. Early in the season include non-conference games:\n"
              f"  python -m gnac_lineups discover --season {a.season} --all-games\n"
              f"  python -m gnac_lineups fetch --season {a.season}\n  python -m gnac_lineups build --season {a.season} --all-games")
        return
    print(f"Early-season trends for {a.season}")
    try:
        ctx = season_context(ROOT, a.season, lam=a.lam or DEFAULT_LAM)
    except ValueError as e:
        print(f"  {e}")
        return
    res = early_season(ctx, K=a.K, weekly=not a.no_weekly, is_gnac=is_gnac)
    names = _names(ctx["fh"]["train"] + [a.season])
    if ctx["ros"] is not None:
        names.update(ctx["ros"].set_index("player_key").name.to_dict())
    for k in ("players", "player_weekly", "breakouts", "role_changes", "roles"):
        if len(res[k]):
            res[k]["player"] = res[k].player_key.map(lambda x: names.get(x, x.split("|")[1]))
    res["breakouts"] = res["breakouts"][res["breakouts"].possessions >= a.min_poss_early].reset_index(drop=True)
    style = None if a.no_style else style_for(ROOT, a.season, ctx["fh"]["train"], is_gnac=is_gnac)
    out = DATA / "early"
    out.mkdir(exist_ok=True)
    st = res["strength"]
    files = dict(team_strength=st, team_weekly=res["team_weekly"], opponents=res["opponents"],
                 player_breakouts=res["breakouts"], player_weekly=res["player_weekly"],
                 player_roles=res["role_changes"])
    if style is not None:
        files["style_changes"] = style
    for name, df in files.items():
        df.round(3).to_csv(out / f"{name}.csv", index=False)
    through = str(ctx["seg"].date_parsed.max().date())
    build_early_report(res, out / "early_report.html", a.season, through, style=style)
    return res, ctx, style, through


def cmd_early(a):
    r = _run_early(a)
    if r is None:
        return
    res, ctx, style, through = r
    st = res["strength"]
    cal, g = res["calibration"], res["group"]
    with pd.option_context("display.width", 220):
        print(f"\n{int(res['team_weekly'].games_so_far.max())} games through {through}. Average non-conference opponent: "
              f"{g['group_net']:+.1f} per 100 vs an average GNAC team (±{1.645 * g['group_se']:.1f}).")
        print(f"Each team's preseason projection counts as much as about {cal['lam_team'] / 70:.1f} games of evidence "
              f"(past projections missed by ~{cal['tau']:.1f} per 100 per side).")
        print("\nTeam strength (per 100 vs an average GNAC team; adjusted for opponents and home court):")
        print(st[["team", "net", "lo90", "hi90", "proj_net", "vs_proj", "p_above_proj", "raw_net", "sos", "games"]]
              .round(1).to_string(index=False))
        b = res["breakouts"]
        if len(b):
            cols = ["player", "team", "kind", "possessions", "rapm", "proj", "vs_proj", "p_above_proj"]
            print(f"\nAbove projection ({a.min_poss_early:g}+ possessions):")
            print(b.head(a.top)[cols].round(1).to_string(index=False))
            print("\nBelow projection:")
            print(b.tail(a.top).iloc[::-1][cols].round(1).to_string(index=False))
        rc = res["role_changes"]
        if len(rc):
            print("\nBiggest role changes (share of team possessions on the floor, last season -> now):")
            r = rc.reindex(rc.floor_pct_chg.abs().sort_values(ascending=False).index).head(a.top)
            print(r[["player", "team", "floor_pct_prev", "floor_pct", "usage_prev", "usage"]].round(1).to_string(index=False))
        if style is not None:
            sig = style[(style.z.abs() >= 1.645) & (style.kind != "results")].copy()
            sig = sig.reindex(sig.size_vs_typical.abs().sort_values(ascending=False).index)
            print("\nStyle changes bigger than early-season noise (largest relative to a normal year-to-year change):")
            print(sig.head(a.top)[["team", "label", "last_season", "current", "change", "typical_change"]]
                  .round(1).to_string(index=False) if len(sig) else "  none yet")
    print(f"\n-> data/{a.season}/early/early_report.html (open in a browser) and CSVs in data/{a.season}/early/")


def cmd_teamtrends(a):
    from . import teamtrends as TT
    from .teamtrendscharts import build_trends_report
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    print("Reading team games from every built season...")
    tg = TT.load_team_games(ROOT, a.seasons)
    if tg.empty:
        print("No seasons with events.csv found. Run `build` for each season first.")
        return
    focus = a.season if a.season in set(tg.season) else sorted(tg.season.unique())[-1]
    print(f"  {tg.game.nunique()} games in {tg.season.nunique()} seasons; focus season {focus}")
    print("Fitting opponent-adjusted team models (program level + season deviation, offense and defense):")
    res = TT.run(tg, focus=focus, is_gnac=is_gnac)
    out = ROOT / "team_trends"
    out.mkdir(exist_ok=True)
    res["effects"].round(3).to_csv(out / "team_effects.csv", index=False)
    res["breakdown"].round(3).to_csv(out / f"defense_breakdown_{focus}.csv", index=False)
    g = res["games"]
    g[["season", "game", "date", "opponent", "team", "home", "off_rtg", "expected", "vs_usual", "def_effect"]].rename(
        columns={"opponent": "defense", "team": "offense", "off_rtg": "offense_rtg", "expected": "offense_usual"}
    ).round(2).to_csv(out / "defense_games.csv", index=False)
    res["trends"].round(3).to_csv(out / "league_trends.csv", index=False)
    res["stability"].round(3).to_csv(out / "stability.csv", index=False)
    build_trends_report(res, out / "team_trends_report.html", focus)
    bd = res["breakdown"]
    bd = bd[bd.gnac]
    w = res["factor_weights"]
    with pd.option_context("display.width", 220):
        print(f"\nPoints per 100 per +1 of each factor (from past games, R^2 {res['factor_r2']:.2f}): "
              + ", ".join(f"{TT.FACTOR_NAME[f]} {w[f]:+.2f}" for f in TT.FACTORS))
        print(f"\nDefenses in {focus}: opponents' offensive rating vs their usual (negative = holds them below), "
              "and where it comes from (points per 100):")
        cols = ["team", "def_rtg_effect", "def_rtg_se", "shooting", "turnovers", "rebounding", "fouling", "factors_total", "games"]
        print(bd[[c for c in cols if c in bd]].round(1).to_string(index=False))
        e = res["effects"]
        cur = e[(e.season == focus) & e.gnac & (e.stat == "off_rtg")].assign(net=lambda d: d.off - d["def"])
        print(f"\nOffense / defense / net in {focus} (per 100 vs an average GNAC team, opponent-adjusted):")
        print(cur.sort_values("net", ascending=False)[["team", "off", "def", "net", "games"]].round(1).to_string(index=False))
        print("\nHow lasting is each trait (share of team differences that carry over between seasons):")
        print(res["stability"][["label", "side", "lasting_share"]].round(2).to_string(index=False))
    print("\n-> data/team_trends/team_trends_report.html and CSVs in data/team_trends/")


def cmd_coach(a):
    import re
    from . import teamtrends as TT
    from .bpm import built_seasons, complete_seasons
    from .coach import coach_analysis
    from .coachcharts import build_coach_report
    from .projections import fit_history
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    team = canonical_team(a.team) or a.team
    who = a.coach or "the new coach"
    print(f"{team}: seasons before {a.start} vs with {who}")
    tg = TT.load_team_games(ROOT, a.seasons, log=lambda *x: None)
    if tg.empty or team not in set(tg.team):
        print(f"No games for {team}. Check the name (e.g. \"Saint Martin's\") and that seasons are built.")
        return
    print(f"  {tg.game.nunique()} games in {tg.season.nunique()} seasons")
    eff, _, _ = TT.fit_stat(tg, "off_rtg", "poss", "side", is_gnac)
    eff = eff.assign(stat="off_rtg")
    train = complete_seasons(ROOT, [s for s in built_seasons(ROOT) if s in set(tg.season)])
    print("  player history and projections...")
    fh = fit_history(ROOT, train)
    try:
        res = coach_analysis(ROOT, tg, eff, fh, team, a.start, is_gnac=is_gnac, before=a.before, through=a.through)
    except ValueError as e:
        print(f"  {e}")
        return
    names = _names(train)
    for k in ("inherited_players", "player_resid"):
        if len(res[k]):
            res[k]["player"] = res[k].player_key.map(lambda x: names.get(x, x.split("|")[1]))
    slug = re.sub(r"[^a-z0-9]+", "_", team.lower()).strip("_")
    tag = (f"_before_{a.before[0]}-{a.before[-1][-2:]}" if a.before else "") + (f"_through_{a.through}" if a.through else "")
    out = ROOT / "coach" / f"{slug}_{a.start}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    v = res["verdicts"]
    v.drop(columns=["placebo"]).round(3).to_csv(out / "changes.csv", index=False)
    for k in ("strength", "raw", "team_players", "talent", "inherited", "inherited_players", "player_resid"):
        if len(res[k]):
            res[k].round(3).to_csv(out / f"{k}.csv", index=False)
    build_coach_report(res, out / "coach_report.html", coach_name=a.coach)
    st = res["strength"]
    f = st[st.team == team].sort_values("season")
    with pd.option_context("display.width", 220):
        print("\nNet rating by season (per 100 vs an average GNAC team, opponent-adjusted) and GNAC rank:")
        print(f[["season", "off", "def", "net", "rank", "games"]].round(1).to_string(index=False))
        print(f"\nChanges with {who}, beyond the rest of the GNAC's change over the same seasons "
              f"(verdict vs {v.n_teams.max() - 1 if len(v) else 0} placebo teams):")
        order = {"clear": 0, "suggestive": 1, "can't tell": 2}
        show = v.assign(o=v.verdict.map(order)).sort_values(["o", "group"])
        print(show[["group", "label", "focus_shift", "others_shift", "did", "verdict"]].round(2).to_string(index=False))
        print(f"  (by chance alone, expect about {0.02 * len(v):.0f} clear and {0.15 * len(v):.0f} suggestive of {len(v)})")
        inh = res["inherited"]
        if len(inh):
            print(f"\nSame players before and in {a.start} vs returning players elsewhere:")
            print(inh[["label", "focus_change", "others_change", "did", "n_focus", "verdict"]].round(2).to_string(index=False))
    print(f"\n-> {out / 'coach_report.html'} and CSVs in {out}/")


def cmd_weekly(a):
    """Everything for this week: early-season analysis, projected standings, power and player rankings,
    one page in data/<season>/site/ (plus the full early report next to it)."""
    import shutil
    from .standings import project_standings
    from .weeklycharts import build_weekly_page, player_rankings, team_power
    a.no_weekly, a.no_style = False, a.no_style
    r = _run_early(a)
    if r is None:
        return
    res, ctx, style, through = r
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    sched_path = DATA / "schedule.csv"
    schedule = pd.read_csv(sched_path) if sched_path.exists() else None
    if schedule is not None:
        schedule["home"] = schedule.home.map(lambda t: canonical_team(t) or t)
        schedule["away"] = schedule.away.map(lambda t: canonical_team(t) or t)
    print("Projecting the conference standings...")
    seg = ctx["seg"]
    st, odds, played, info = project_standings(seg, res["team_weekly"], res["calibration"], schedule=schedule,
                                               is_gnac=is_gnac, n_sims=a.sims, tourney_teams=a.tourney_teams,
                                               bye_teams=a.bye_teams)
    info["min_poss"] = a.min_poss_rank
    power, power_long = team_power(res["team_weekly"])
    power["lo"] = power.net - 1.645 * power.se_net
    power["hi"] = power.net + 1.645 * power.se_net
    players, players_long = player_rankings(res["player_weekly"], min_poss=a.min_poss_rank, top=a.top_players)
    site = DATA / "site"
    site.mkdir(exist_ok=True)
    n_games = int(res["team_weekly"].games_so_far.max())
    build_weekly_page(site / "index.html", a.season, through, st, odds, power, power_long, players, players_long,
                      info, res["group"], n_games)
    shutil.copy(DATA / "early" / "early_report.html", site / "early_report.html")
    st.round(2).to_csv(site / "standings.csv", index=False)
    odds.round(2).to_csv(site / "standings_by_week.csv", index=False)
    power.round(2).to_csv(site / "power_rankings.csv", index=False)
    if len(players):
        players.round(2).to_csv(site / "player_rankings.csv", index=False)
    with pd.option_context("display.width", 220):
        print(f"\nProjected standings ({info['schedule']}; {info['conference_games']} conference games played):")
        print(st[["team", "wins", "losses", "proj_wins", "proj_losses", "p_first", "p_bye", "p_tourney"]]
              .round(1).to_string(index=False))
        if len(players):
            print(f"\nTop {min(15, len(players))} players:")
            show = players.head(15).assign(move=players.change.map(
                lambda c: "new" if c != c else ("+%d" % c if c > 0 else ("%d" % c if c < 0 else "="))))
            print(show[["rank", "move", "player", "team", "rapm", "possessions"]].round(1).to_string(index=False))
    print(f"\n-> {site / 'index.html'} (open in a browser; this folder is what gets published)")


def cmd_career(a):
    import json
    from . import career as CR
    from .bpm import built_seasons, complete_seasons
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    seasons = a.seasons or complete_seasons(ROOT, built_seasons(ROOT))
    if len(seasons) < 2:
        print(f"Need at least 2 built seasons; found {seasons}")
        return
    print(f"Career model on {len(seasons)} seasons: {', '.join(seasons)}")
    rows = CR.load_rows(ROOT, seasons)
    levels = CR.class_levels(rows, ROOT, is_gnac)
    n_roster = sum((ROOT / s / "roster.csv").exists() for s in seasons)
    print(f"  {len(rows)} stints; class year from rosters for {n_roster} of {len(seasons)} seasons "
          "(otherwise from how many earlier seasons a player appears)")
    print("  choosing penalties by held-out games (single-season RAPM and the career model)...")
    ch = CR.choose_penalties(rows, levels, is_gnac, grid_season=(500, 1000, 2000, 4000, 8000, 16000),
                             grid_career=(250, 500, 1000, 2000, 4000), k=4, log=lambda *x: None)
    des = ch["career"]
    coef = des.solve(des.penalty(ch["lam_season"], ch["lam_career"]))
    cls = CR.class_effects(des, coef)
    (ROOT / "career_model.json").write_text(json.dumps(dict(
        lam_season=ch["lam_season"], lam_career=ch["lam_career"], lam_single=ch["lam_single"], seasons=seasons,
        class_effects=cls[["level", "o", "d", "total"]].to_dict("records")), indent=1))
    r = CR.ratings(des, coef, is_gnac)
    single = ch["single"]
    sr = CR.ratings(single, single.solve(single.penalty(ch["lam_single"], 1e9)), is_gnac)
    r = r.merge(sr[["season", "player_key", "rating"]].rename(columns={"rating": "single_season_rapm"}),
                on=["season", "player_key"], how="left")
    names = _names(seasons)
    r.insert(2, "player", r.player_key.map(lambda k: names.get(k, k.split("|")[1])))
    r = r[r.gnac].drop(columns=["gnac"])
    r.round(2).to_csv(ROOT / "career_ratings.csv", index=False)
    exp = CR.heldout_by_experience(rows, levels, single.y, single.w, ch["pred_single"], ch["pred_career"], is_gnac)
    bpm_path = ROOT / "bpm_player_seasons.csv"
    hist = pd.read_csv(bpm_path) if bpm_path.exists() else None
    print("  next-season test (refitting the career model on each season and the ones before it)...")
    _, yy = CR.year_to_year(rows, levels, ch["lam_single"], ch["lam_season"], ch["lam_career"], hist=hist,
                            is_gnac=is_gnac, log=lambda *x: None)
    with pd.option_context("display.width", 220):
        t = ch["table"]
        bs = t[t.model == "single-season"].mse.min() ** 0.5
        bc = t[t.model == "career"].mse.min() ** 0.5
        print(f"\nChosen: season deviations pulled toward the career level with {ch['lam_season']:g} possessions, "
              f"career levels toward average with {ch['lam_career']:g} (single-season RAPM: {ch['lam_single']:g}).")
        print(f"Held-out stints, error per 100 possessions: single-season {bs:.2f}, career model {bc:.2f} "
              "(stints are very noisy, so differences here are small even when ratings improve)")
        if len(exp):
            print("\nHeld-out error by how experienced the players on the floor were:")
            print(exp.round(3).to_string(index=False))
        print("\nExpected change with experience (points per 100 vs a first GNAC season / freshman, from players "
              "seen in several seasons):")
        print(cls[["label", "o", "d", "total"]].round(2).to_string(index=False))
        if len(yy):
            print("\nPredicting a returning player's next-season lineup RAPM (correlation, possession-weighted):")
            print(yy.round(3).to_string(index=False))
            print("  single_rapm = this season alone; career_rating = career model's rating this season; "
                  "career_projection = career level + next class effect; bpm = team-adjusted box plus-minus")
        last = seasons[-1]
        top = r[(r.season == last) & (r.possessions >= a.min_poss)].sort_values("rating", ascending=False)
        print(f"\nTop {a.top} in {last} by career-informed rating ({a.min_poss:g}+ possessions):")
        print(top.head(a.top)[["player", "team", "level", "possessions", "rating", "o", "d", "career",
                                "single_season_rapm"]].round(1).to_string(index=False))
    print(f"\n-> {ROOT / 'career_ratings.csv'} (every GNAC player-season), {ROOT / 'career_model.json'} "
          "(chosen settings; projections use them from now on)")


def cmd_momentum(a):
    from .bpm import built_seasons, complete_seasons
    from .momentum import game_table, momentum_analysis
    from .momentumcharts import build_momentum_report
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    seasons = a.seasons or complete_seasons(ROOT, built_seasons(ROOT))
    if not seasons:
        print("No built seasons found.")
        return
    print(f"Momentum: {', '.join(seasons)}")
    table = game_table(ROOT, seasons, is_gnac)
    res = momentum_analysis(table, is_gnac=is_gnac, n_sims=a.sims, conference_only=not a.all_games, leave=a.leave)
    out = ROOT / "momentum"
    out.mkdir(exist_ok=True)
    res["games"].round({c: 3 for c in res["games"].select_dtypes("number").columns}).to_csv(out / "games.csv", index=False)
    res["states"].round(3).to_csv(out / "states.csv", index=False)
    res["regression"].round(3).to_csv(out / "regression.csv", index=False)
    if len(res["teams"]):
        res["teams"].round(3).to_csv(out / "teams.csv", index=False)
    build_momentum_report(res, out / "momentum_report.html", seasons)
    rg = res["regression"].set_index("term")
    with pd.option_context("display.width", 220):
        print(f"\nTypical swing around expectation: {res['game_sd']:.1f} points per game. Effects below are points vs "
              f"expected, after removing what the method produces with no momentum ({res['n_sims']} simulated runs).")
        print("\nAfter each kind of game:")
        print("  (raw = straight from the data; chance = what no-momentum seasons give; adjusted = raw - chance)")
        print(res["states"].rename(columns={"surprise": "raw"})[["group", "state", "games", "raw", "chance", "adjusted", "lo90",
              "hi90", "win_pct", "expected_win_pct", "p"]].round(2).to_string(index=False))
        print("\nAll at once (regression):")
        print(rg.reset_index().rename(columns={"observed": "raw"})[["term", "raw", "chance", "effect", "lo90", "hi90", "p"]]
              .round(2).to_string(index=False))
        lag = res["lag"]
        print(f"\nConsecutive surprises correlate {lag['effect']:+.3f} (90% range {lag['lo90']:+.3f} to {lag['hi90']:+.3f}, p {lag['p']:.2f})")
        if "form" in res:
            f = res["form"]
            print(f"Hot/cold states vs none: held-out fit {f['effect']:+.4f} per game beyond chance (p {f['p']:.2f}); "
                  f"state means {f['states']['m'][0]:+.1f} / {f['states']['m'][1]:+.1f}, stay {100 * f['states']['stay']:.0f}%")
        if len(res["teams"]):
            print("\nBounce-back by team (after a loss minus after a win, pulled toward the league average):")
            print(res["teams"][["team", "after_loss", "after_win", "raw", "shrunk", "lo90", "hi90"]].round(1).to_string(index=False))
    print(f"\n-> {out / 'momentum_report.html'} and CSVs in {out}/")


def cmd_runs(a):
    from .bpm import built_seasons, complete_seasons
    from .runs import load_events, runs_analysis
    from .runscharts import build_runs_report
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    seasons = a.seasons or complete_seasons(ROOT, built_seasons(ROOT))
    if not seasons:
        print("No built seasons found.")
        return
    print(f"Runs: {', '.join(seasons)}")
    ev = load_events(ROOT, seasons)
    res = runs_analysis(ev, is_gnac=is_gnac, run=a.run, window=60 * a.minutes, conference_only=not a.all_games)
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    mom = res["moments"]
    mom.round({c: 3 for c in mom.select_dtypes("number").columns}).to_csv(out / "moments.csv", index=False)
    res["league"].round(3).to_csv(out / "league.csv", index=False)
    if len(res["teams"]):
        res["teams"].round(3).to_csv(out / "teams.csv", index=False)
    build_runs_report(res, out / "runs_report.html", seasons)
    lg = res["league"]
    rep = res["repeat"]
    with pd.option_context("display.width", 220):
        print(f"\n{res['n_runs']} runs of {a.run}+ unanswered points in {res['n_games']} games. Response = net points over the "
              f"next {a.minutes} minutes minus what the ratings expect (typical swing {res['sd']:.1f}).")
        print("\nBy size of the opponent's spurt (raw; every row is above zero because the team gets the next possession):")
        print(res["spurts"][["spurt", "moments", "win_net", "expected", "response", "lo90", "hi90"]].round(2).to_string(index=False))
        print("\nAll at once (vs a moment at the same margin and time):")
        print(lg[["term", "n", "effect", "lo90", "hi90", "p"]].round(2).to_string(index=False))
        if len(res["timeouts"]):
            print("\nAfter runs, timeout within a minute vs not:")
            print(res["timeouts"].round(2).to_string(index=False))
        if len(res["teams"]):
            print("\nBy team (after runs minus other moments, pulled toward the league average):")
            print(res["teams"][["team", "runs", "after_runs", "other", "raw", "shrunk", "lo90", "hi90"]].round(2).to_string(index=False))
        for k, name in (("split_half", "Odd vs even games"), ("year_to_year", "Season to next season")):
            c = rep[k]
            if c["r"] == c["r"]:
                extra = f", full-season reliability {c['full_season']:.2f}" if k == "split_half" else ""
                print(f"{name}: r {c['r']:+.2f} (90% range {c['lo90']:+.2f} to {c['hi90']:+.2f}, {c['n']} pairs, p {c['p']:.2f}{extra})")
    print(f"\n-> {out / 'runs_report.html'} and CSVs in {out}/")


def cmd_possessions(a):
    from .bpm import built_seasons, complete_seasons
    from .possessions import possession_analysis
    from .possessionscharts import build_possessions_report
    from .runs import load_events
    is_gnac = lambda t: canonical_team(t) is not None  # noqa: E731
    seasons = a.seasons or complete_seasons(ROOT, built_seasons(ROOT))
    if not seasons:
        print("No built seasons found.")
        return
    print(f"Possessions: {', '.join(seasons)}")
    ev = load_events(ROOT, seasons)
    res = possession_analysis(ev, is_gnac=is_gnac, conference_only=not a.all_games, n_shuffles=a.shuffles)
    out = ROOT / "possessions"
    out.mkdir(exist_ok=True)
    pos = res["possessions"]
    pos.round({c: 3 for c in pos.select_dtypes("number").columns}).to_csv(out / "possessions.csv", index=False)
    res["league"].round(2).to_csv(out / "league.csv", index=False)
    res["memory"].round(3).to_csv(out / "memory.csv", index=False)
    if res["teams"]:
        pd.concat([t.assign(measure=k) for k, t in res["teams"].items()]).round(2).to_csv(out / "teams.csv", index=False)
    build_possessions_report(res, out / "possessions_report.html", seasons)
    with pd.option_context("display.width", 220):
        print(f"\n{len(pos):,} possessions in {res['n_games']} games, {res['ppp']:.1f} points per 100.")
        print("\nBy how the possession started (points per 100):")
        print(res["league"][["start", "possessions", "share", "per100", "vs_all", "lo90", "hi90"]].round(1).to_string(index=False))
        print(f"\nDoes the previous possession matter? (per 100; chance = {res['n_shuffles']} shuffled copies)")
        print(res["memory"][["term", "observed", "chance", "effect", "lo90", "hi90", "p"]].round(2).to_string(index=False))
        for k, t in res["teams"].items():
            rep = res["repeat"].get(k, {})
            rtxt = f"; odd vs even games r {rep['r']:+.2f} (p {rep['p']:.2f})" if rep and rep.get("r") == rep.get("r") else ""
            print(f"\n{k[0].upper() + k[1:]} (per 100 vs the league's usual gap; teams differ by about "
                  f"±{res['taus'][k]:.1f}{rtxt}):")
            print(t[["team", "n", "raw", "shrunk", "lo90", "hi90"]].round(1).to_string(index=False))
    print(f"\n-> {out / 'possessions_report.html'} and CSVs in {out}/")


def cmd_stability(a):
    from .stability import save_constants, stability_analysis
    from .stabilitycharts import build_stability_report
    res = stability_analysis(ROOT, seasons=a.seasons, fractions=tuple(a.fractions), reps=a.reps, n_boot=a.boot)
    out = ROOT / "stability"
    out.mkdir(exist_ok=True)
    res["pairs"].round(3).to_csv(out / "pairs.csv", index=False)
    res["curve"].round(3).to_csv(out / "curve.csv", index=False)
    res["summary"].round(3).to_csv(out / "summary.csv", index=False)
    save_constants(res["summary"], out / "stabilization_points.json")
    build_stability_report(res, out / "stability_report.html")
    ctx = res["context"]
    spg = ctx["starter_per_game"]
    sm = res["summary"].copy()
    sm["games_starter"] = sm.M / spg
    with pd.option_context("display.width", 220):
        print("\nPossessions until each rating is half signal, half noise (M), and reliability at a few sample sizes.")
        print(f"A starter plays about {spg:.0f} possessions a game (offense + defense), {ctx['starter']:,.0f} a season.")
        print(sm[["metric", "M", "M_lo90", "M_hi90", "games_starter", "poss_r70", "r_at_250", "r_at_500", "r_at_1000",
                  "r_at_2000", "max_n"]].round(2).to_string(index=False))
        print("\nHow well each rating predicts the player's lineup RAPM in the other games (higher = better; all low because RAPM is noisy):")
        print(sm[["metric", "predicts_rapm_150", "predicts_rapm_400", "predicts_rapm_1000"]]
              .rename(columns={"predicts_rapm_150": "150-400 poss", "predicts_rapm_400": "400-1000", "predicts_rapm_1000": "1000+"})
              .round(2).to_string(index=False))
        over = sm[sm.M > sm.max_n]
        if len(over):
            print(f"  ({', '.join(over.metric)}: M is beyond the playing time in the data, so it's extrapolated)")
    print(f"\n-> {out / 'stability_report.html'} and CSVs in {out}/")


def cmd_charts(a):
    from .charts import build_report
    out = build_report(DATA / "teams.csv", DATA / "teams_ranks.csv", DATA / "teams_report.html",
                       season=getattr(a, "season_label", "") or f"{a.season} season.")
    print(f"-> {out}  (open it in a browser)")


def inspect_report(html, src):
    """Run every per-game check. Returns (report lines, metrics dict) - used by `inspect` and `check`."""
    from bs4 import BeautifulSoup
    from .boxscore import _find_pbp_tables, _txt, player_minutes
    out = []
    g = parse_game(html, src)
    out.append(f"{g.away} ({g.away_canon}) {g.away_pts} @ {g.home} ({g.home_canon}) {g.home_pts}  date={g.date}")
    for side in ("away", "home"):
        out.append(f"  {side} starters: {[p.name for p in g.roster(side) if p.starter]}")
        out.append(f"  {side} bench   : {[p.name for p in g.roster(side) if not p.starter]}")
    kinds = pd.Series([e.play.kind for e in g.events], dtype=object).value_counts().to_dict()
    out.append(f"  {len(g.events)} events by kind: {kinds}  periods: {sorted(g.period_len)}")
    out.append(f"  warnings: {g.warnings}")
    unmatched = [e for e in g.events if not e.team]
    out.append(f"  events with no team: {len(unmatched)}")
    for e in unmatched[:10]:
        out.append(f"     P{e.period} {e.clock//60}:{e.clock%60:02d} {e.text}")
    other = [e for e in g.events if e.play.kind == "other"]
    out.append(f"  unclassified plays: {len(other)}")
    for e in other[:10]:
        out.append(f"     {e.text}")
    unnamed = [e for e in g.events if e.play.kind == "sub" and not (e.play.sub_in or e.play.sub_out)]
    out.append(f"  substitution lines naming no known player: {len(unnamed)}")
    for e in unnamed[:12]:
        out.append(f"     P{e.period} {e.clock//60}:{e.clock%60:02d} {e.text}")
    tabs = _find_pbp_tables(BeautifulSoup(html, "lxml"))
    if tabs:
        out.append("  raw cells of first 4 play-by-play rows (to check the page layout):")
        shown = 0
        for tr in tabs[0].find_all("tr"):
            cells = [_txt(c) for c in tr.find_all(["th", "td"])]
            if any(cells):
                out.append(f"     {cells}")
                shown += 1
            if shown >= 4:
                break
    out.append("  first 15 events:")
    for e in g.events[:15]:
        names = [p.name for p in (e.play.players or e.play.sub_in + e.play.sub_out)]
        out.append(f"     P{e.period} {e.clock//60:2d}:{e.clock%60:02d} {str(e.team):5} {e.play.kind:7} {names} | {e.text}")
    segs, iss = build_segments(g, src)
    secs = sum(s.seconds for s in segs)
    out.append(f"  {len(segs)} segments covering {secs/60:.1f} min; {len(iss)} lineup issues")
    for x in iss[:15]:
        out.append(f"     - {x}")
    pm_ = player_minutes(segs)
    out.append("  minutes check (box MIN vs rebuilt):")
    diffs = []
    for p in g.players:
        if p.minutes is not None:
            mine = pm_.get((p.team, p.name), 0)
            d = abs(mine - p.minutes)
            diffs.append(d)
            flag = "  <-- off (parsing problem?)" if d > 4 else ("  <- lineup repair" if d > 1.5 else "")
            out.append(f"     {p.team:4} {p.name:24} box {p.minutes:5.1f}  rebuilt {mine:5.1f}{flag}")
    probs = game_problems(g, segs, iss)
    out.append(f"  verdict: {'OK - used in rankings' if not probs else 'EXCLUDED: ' + '; '.join(probs)}")
    named_subs = sum(len(e.play.sub_in) + len(e.play.sub_out) for e in g.events if e.play.kind == "sub")
    total = secs or 1
    not5 = sum(s.seconds for s in segs if any(len(s.lineup[x]) != 5 for x in ("away", "home")))
    metrics = dict(
        away=g.away_canon, home=g.home_canon, away_pts=g.away_pts, home_pts=g.home_pts, date=g.date,
        events=len(g.events), periods=len(g.period_len), unclassified=len(other), no_team=len(unmatched),
        named_subs=named_subs, unnamed_subs=sum(1 for e in g.events if e.play.kind == "sub" and not (e.play.sub_in or e.play.sub_out)),
        score_matches=not any("!=" in w for w in g.warnings), lineup_issues=len(iss),
        repairs=sum(1 for x in iss if "repaired" in x or "swapped" in x),
        pct_time_not_5=round(100 * not5 / total, 1), minutes_covered=round(secs / 60, 1),
        max_minutes_diff=round(max(diffs), 1) if diffs else None,
        players_off_1_5=sum(d > 1.5 for d in diffs), players_off_4=sum(d > 4 for d in diffs),
        verdict="OK" if not probs else "EXCLUDED", problems="; ".join(probs),
        _unclassified_texts=[e.text for e in other], _no_team_texts=[e.text for e in unmatched],
        _unnamed_sub_texts=[e.text for e in unnamed])
    return out, metrics


def cmd_inspect(a):
    src = a.target
    if src.lower().endswith(".pdf") and not src.startswith("http"):
        from .pdfgame import pdf_to_html
        html = pdf_to_html(src)
    else:
        html = Fetcher(ROOT / "html").get(src) if src.startswith("http") else Path(src).read_text(encoding="utf-8", errors="replace")
    lines, _ = inspect_report(html, src)
    print("\n".join(lines))


def _play_pattern(text):
    """Play text with names and numbers removed, so the same wording groups together."""
    t = re.sub(r"\bby\b.*", "by <player>", text, flags=re.I)
    t = re.sub(r"\d+", "#", t)
    return re.sub(r"\s+", " ", t).strip()[:70]


def cmd_check(a):
    """Run the inspect checks on every downloaded game of a season."""
    from collections import Counter
    from urllib.parse import urlparse
    pages = []
    if a.html_dir:
        pages = [(str(p), p) for p in sorted(Path(a.html_dir).iterdir()) if p.suffix.lower() in (".html", ".htm", ".pdf")]
    else:
        f = Fetcher(ROOT / "html")
        games = pd.read_csv(DATA / "games.csv")
        missing = 0
        for url in games.url:
            p = f.path_for(url)
            if p.exists():
                pages.append((url, p))
            else:
                missing += 1
        if missing:
            print(f"({missing} games in games.csv aren't downloaded yet; run `fetch --season {a.season}` to include them)")
    print(f"Checking {len(pages)} games for {a.season}...")
    rows, details = [], []
    unclassified, no_team, unnamed_subs = Counter(), Counter(), Counter()
    examples = {}
    for i, (src, path) in enumerate(pages, 1):
        site = urlparse(src).netloc if src.startswith("http") else Path(src).parent.name
        try:
            if str(path).lower().endswith(".pdf"):
                from .pdfgame import pdf_to_html
                html = pdf_to_html(str(path))
            else:
                html = Path(path).read_text(encoding="utf-8", errors="replace")
            lines, m = inspect_report(html, src)
        except Exception as ex:  # noqa: BLE001
            rows.append(dict(site=site, game=src, status="FAILED", problems=f"could not parse: {ex}"))
            details.append(f"=== FAILED  {src}\n  could not parse: {ex}\n")
            continue
        for t in m.pop("_unclassified_texts"):
            unclassified[(site, _play_pattern(t))] += 1
            examples.setdefault((site, _play_pattern(t)), t)
        for t in m.pop("_unnamed_sub_texts"):
            unnamed_subs[(site, t)] += 1
            examples.setdefault((site, t), t)
        for t in m.pop("_no_team_texts"):
            no_team[(site, _play_pattern(t))] += 1
            examples.setdefault((site, _play_pattern(t)), t)
        if m["verdict"] != "OK":
            status = "EXCLUDED"
        elif m["players_off_1_5"] >= 2 or m["unclassified"] > 0 or m["repairs"] >= 3 or m["no_team"] > 3:
            status = "CHECK"
        else:
            status = "OK"
        rows.append(dict(site=site, game=src, status=status, **m))
        if status != "OK" or a.all_details:
            details.append(f"=== {status}  {src}\n" + "\n".join(lines) + "\n")
        if i % 25 == 0:
            print(f"  {i}/{len(pages)}")
    df = pd.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / "check_games.csv", index=False)
    (DATA / "check_details.txt").write_text("\n".join(details), encoding="utf-8")
    if df.empty:
        print("No games to check.")
        return
    print("\nStatus: " + ", ".join(f"{k} {v}" for k, v in df.status.value_counts().items())
          + "   (OK = clean; CHECK = used, but worth a look; EXCLUDED = left out of rankings; FAILED = couldn't parse)")
    agg = df.groupby("site").agg(games=("game", "size"), ok=("status", lambda s: (s == "OK").sum()),
                                 check=("status", lambda s: (s == "CHECK").sum()),
                                 excluded=("status", lambda s: (s == "EXCLUDED").sum()),
                                 failed=("status", lambda s: (s == "FAILED").sum()))
    if "max_minutes_diff" in df:
        agg["median_max_min_diff"] = df.groupby("site").max_minutes_diff.median().round(1)
        agg["unclassified_plays"] = df.groupby("site").unclassified.sum().astype("Int64")
    with pd.option_context("display.width", 200):
        print("\nBy site (a site with many CHECK/EXCLUDED games usually has a layout or wording the parser misses):")
        print(agg.sort_values(["failed", "excluded", "check"], ascending=False).to_string())
        if unclassified:
            print("\nMost common unrecognized play wording (add these to classify() in pbp.py, or send them to me):")
            for (site, pat), n in unclassified.most_common(12):
                print(f"  {n:4d}  {site:28}  {examples[(site, pat)][:70]}")
        if unnamed_subs:
            by_site = Counter()
            for (site, _), n in unnamed_subs.items():
                by_site[site] += n
            print("\nSubstitution lines naming no known player (the usual cause of missing subs), by site: "
                  + ", ".join(f"{s} {n}" for s, n in by_site.most_common()))
            for (site, t), n in unnamed_subs.most_common(10):
                print(f"  {n:4d}  {site:28}  {t[:70]}")
        if no_team:
            print("\nMost common plays not tied to a team:")
            for (site, pat), n in no_team.most_common(8):
                print(f"  {n:4d}  {site:28}  {examples[(site, pat)][:70]}")
        bad = df[df.status.isin(["EXCLUDED", "FAILED"])]
        if len(bad):
            print("\nExcluded / failed games:")
            for r in bad.head(25).itertuples():
                print(f"  {r.status:8} {str(r.problems)[:90]}\n           {r.game}")
        if "max_minutes_diff" in df:
            worst = df[df.status != "FAILED"].sort_values("max_minutes_diff", ascending=False).head(5)
            print("\nLargest minutes gaps vs the box score (over ~4 usually means a parsing problem):")
            for r in worst.itertuples():
                print(f"  {r.max_minutes_diff:5.1f} min  {r.away} @ {r.home}  {r.game}")
    print(f"\n-> data/{a.season}/check_games.csv (one row per game), data/{a.season}/check_details.txt "
          f"(full inspect report for every game not OK)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gnac_lineups", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, season=True):
        p.add_argument("--all-games", action="store_true", help="include non-conference games")
        p.add_argument("--delay", type=float, default=1.5, help="seconds between requests")

    p = sub.add_parser("discover"); common(p); p.set_defaults(fn=cmd_discover)
    p = sub.add_parser("fetch"); common(p); p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("build"); common(p); p.add_argument("--html-dir", help="folder of saved .html and/or .pdf box scores")
    p.add_argument("--keep-bad", action="store_true", help="keep games that fail the quality checks")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("lineups")
    p.add_argument("--min-minutes", type=float, default=20)
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 3, 2])
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(fn=cmd_lineups)
    p = sub.add_parser("inspect"); p.add_argument("target"); p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("check", help="run the inspect checks on every downloaded game of a season")
    p.add_argument("--html-dir", help="check a folder of saved .html/.pdf box scores instead")
    p.add_argument("--all-details", action="store_true", help="write the full report for every game, not just problems")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("teams", help="compare every team: efficiency, four factors, shot mix, rotation, game flow")
    p.add_argument("--all-teams", action="store_true", help="include non-conference opponents")
    p.add_argument("--no-charts", action="store_true", help="skip writing teams_report.html")
    p.set_defaults(fn=cmd_teams)
    p = sub.add_parser("teamgames", help="one row per team per game across all built seasons -> data/teamgames.csv")
    p.add_argument("--seasons", nargs="+", default=None, help="limit to these seasons (default: every built season)")
    p.add_argument("--no-talent", action="store_true", help="skip the previous-season talent measures (faster)")
    p.add_argument("--all-games", action="store_true", help="keep non-conference games (default: GNAC vs GNAC only)")
    p.set_defaults(fn=cmd_teamgames)
    p = sub.add_parser("bpm", help="GNAC box plus-minus fitted on every built season; --apply-season to score a new one")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to fit on (default: every built season)")
    p.add_argument("--apply-season", default=None, help="score this season with the saved weights, e.g. 2026-27")
    p.add_argument("--min-poss", type=float, default=300, help="possessions needed to be used in the fit")
    p.add_argument("--min-poss-apply", type=float, default=100, help="possessions needed to be listed for --apply-season")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(fn=cmd_bpm)
    p = sub.add_parser("charts", help="rebuild teams_report.html from teams.csv for a season")
    p.add_argument("--season-label", default="", help='text for the report subtitle, e.g. "2025-26"')
    p.set_defaults(fn=cmd_charts)
    p = sub.add_parser("players", help="player value: RAPM (offense/defense) and on/off")
    p.add_argument("--min-minutes", type=float, default=150, help="only display players with this many minutes")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--lam", type=float, default=None, help="ridge strength (default: chosen by cross-validation)")
    p.add_argument("--all-teams", action="store_true", help="also show non-conference opponents' players")
    p.add_argument("--prior", choices=["box", "none"], default="box",
                   help="box (default): shrink toward what each player's own stats suggest; none: toward average")
    p.add_argument("--model", choices=["plain", "team"], default="plain",
                   help="plain (default): pull everyone toward league average; team (experimental): toward own team")
    p.add_argument("--validate", action="store_true", help="split-half reliability + out-of-sample prediction")
    p.add_argument("--splits", type=int, default=10, help="random half-season splits for --validate")
    p.add_argument("--min-poss", type=float, default=150, help="possessions per half needed to be compared")
    p.add_argument("--history", action="store_true",
                   help="start from preseason projections (past seasons) and update with this season's games")
    p.add_argument("--K", type=float, default=1000,
                   help="with --history: possessions at which games so far count as much as the projection")
    p.add_argument("--as-of", default=None, help="with --history: only use games on or before this date (YYYY-MM-DD)")
    p.add_argument("--min-poss-history", type=float, default=100, help="with --history: possessions needed to be listed")
    p.add_argument("--refresh", action="store_true",
                   help="relearn from past seasons instead of reusing data/cache (normally automatic when they change)")
    p.set_defaults(fn=cmd_players)
    p = sub.add_parser("rosters", help="download each GNAC roster (class year etc.) -> data/<season>/roster.csv")
    p.add_argument("--delay", type=float, default=1.5)
    p.set_defaults(fn=cmd_rosters)
    p = sub.add_parser("momentum", help="do teams respond to wins and losses? results after each kind of game vs expected")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every complete built season)")
    p.add_argument("--sims", type=int, default=40, help="simulated no-momentum runs for calibration")
    p.add_argument("--all-games", action="store_true", help="study all games, not just conference games")
    p.add_argument("--leave", choices=["one", "neighbours"], default="one",
                   help="ratings for each game leave out just that game (default) or also the games before and after")
    p.set_defaults(fn=cmd_momentum)
    p = sub.add_parser("runs", help="how do teams respond to runs? next few minutes after conceding a run, vs expected")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every complete built season)")
    p.add_argument("--run", type=int, default=8, help="unanswered points that count as a run (default 8)")
    p.add_argument("--minutes", type=int, default=4, help="minutes of game time after the run to measure (default 4)")
    p.add_argument("--all-games", action="store_true", help="study all games, not just conference games")
    p.set_defaults(fn=cmd_runs)
    p = sub.add_parser("possessions", help="possession chains: points by how possessions start, team edges, does the last one matter?")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every complete built season)")
    p.add_argument("--shuffles", type=int, default=100, help="shuffled copies for the memory test")
    p.add_argument("--all-games", action="store_true", help="study all games, not just conference games")
    p.set_defaults(fn=cmd_possessions)
    p = sub.add_parser("stability", help="when do BPM, bpm_raw and RAPM become stable? split-half reliability vs possessions")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every complete built season)")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5],
                   help="size of each set of games, as a share of the season")
    p.add_argument("--reps", type=int, default=3, help="shuffles per season and size")
    p.add_argument("--boot", type=int, default=200, help="bootstrap resamples of seasons for the ranges")
    p.set_defaults(fn=cmd_stability)
    p = sub.add_parser("career", help="career-informed RAPM: all seasons in one lineup model -> data/career_ratings.csv")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every complete built season)")
    p.add_argument("--min-poss", type=float, default=300)
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(fn=cmd_career)
    p = sub.add_parser("weekly", help="this week's page: projected standings, power and player rankings -> data/<season>/site/")
    p.add_argument("--K", type=float, default=2000, help="player ratings: possessions at which games count as much as the projection")
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--min-poss-early", type=float, default=100)
    p.add_argument("--min-poss-rank", type=float, default=100, help="possessions a player needs to be ranked")
    p.add_argument("--top-players", type=int, default=25)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--sims", type=int, default=10000)
    p.add_argument("--tourney-teams", type=int, default=6, help="teams in the GNAC tournament")
    p.add_argument("--bye-teams", type=int, default=2, help="teams with a first-round bye")
    p.add_argument("--no-style", action="store_true")
    p.add_argument("--refresh", action="store_true",
                   help="relearn from past seasons instead of reusing data/cache (normally automatic when they change)")
    p.set_defaults(fn=cmd_weekly)
    p = sub.add_parser("coach", help="before vs with a coach: style, game management, roster use, results vs talent")
    p.add_argument("--team", required=True, help="team name, e.g. \"Saint Martin's\"")
    p.add_argument("--start", required=True, help="the coach's first season, e.g. 2023-24")
    p.add_argument("--coach", default=None, help="coach's name for the report")
    p.add_argument("--before", nargs="+", default=None,
                   help="seasons that count as 'before' (default: every season before --start), e.g. the predecessor's last two")
    p.add_argument("--through", default=None, help="last season that counts for the coach, e.g. 2025-26 to leave out a season in progress")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every built season)")
    p.set_defaults(fn=cmd_coach)
    p = sub.add_parser("teamtrends", help="opponent-adjusted team offense/defense, style and trends across seasons")
    p.add_argument("--seasons", nargs="+", default=None, help="seasons to use (default: every built season)")
    p.set_defaults(fn=cmd_teamtrends)
    p = sub.add_parser("early", help="trends so far this season, before or during conference play -> data/<season>/early/")
    p.add_argument("--K", type=float, default=1000, help="player ratings: possessions at which games count as much as the projection")
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--min-poss-early", type=float, default=100, help="possessions a player needs to be listed")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--no-weekly", action="store_true", help="skip the week-by-week replay (faster)")
    p.add_argument("--no-style", action="store_true", help="skip style changes")
    p.add_argument("--refresh", action="store_true",
                   help="relearn from past seasons instead of reusing data/cache (normally automatic when they change)")
    p.set_defaults(fn=cmd_early)
    p = sub.add_parser("backtest", help="replay past seasons: how well do projections + games so far predict the rest?")
    p.add_argument("--targets", nargs="+", default=None, help="seasons to replay (default: --season)")
    p.add_argument("--K", type=float, nargs="+", default=[250, 500, 1000, 2000])
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.35, 0.5, 0.75])
    p.add_argument("--career", action="store_true", help="also test the career model (all seasons in one fit)")
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--refresh", action="store_true",
                   help="relearn from past seasons instead of reusing data/cache (normally automatic when they change)")
    p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("run"); common(p)
    p.add_argument("--min-minutes", type=float, default=20)
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 3, 2])
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--html-dir", default=None)
    p.add_argument("--keep-bad", action="store_true")
    p.set_defaults(fn=lambda a: (cmd_discover(a), cmd_fetch(a), cmd_build(a), cmd_lineups(a)))

    for name, sp in sub.choices.items():
        if name != "inspect":
            sp.add_argument("--season", default=DEFAULT_SEASON,
                            help="season to work on, e.g. 2024-25 (results go to data/<season>/)")

    a = ap.parse_args(argv)
    from . import cache
    cache.REFRESH = bool(getattr(a, "refresh", False))
    global DATA
    _migrate_old_layout()
    DATA = ROOT / getattr(a, "season", DEFAULT_SEASON)
    if a.cmd not in ("discover", "inspect", "run", "teamgames", "bpm", "rosters", "backtest", "teamtrends", "coach", "weekly", "career", "momentum", "runs", "possessions", "stability") and not DATA.exists() and not getattr(a, "html_dir", None):
        print(f"No results for {a.season} yet (data/{a.season}/ doesn't exist). "
              f"Start with: python -m gnac_lineups discover --season {a.season}")
        return
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])