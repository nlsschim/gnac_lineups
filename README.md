# gnac_lineups

Reads Sidearm basketball box score pages (the `/stats/<season>/<opponent>/boxscore/<id>` pages
used by GNAC schools), rebuilds which five players were on the floor for every second of each
game, and ranks 5-player lineups (plus 2- and 3-player combinations) across the conference.

## Setup

```bash
pip install requests beautifulsoup4 lxml pandas pdfplumber pytest
```

## Quick start

```bash
# 1. Check the parser on one real game first
python -m gnac_lineups inspect "https://smusaints.com/sports/womens-basketball/stats/2025-26/<opponent>/boxscore/<id>"

# 2. Full run for last season, conference games only
python -m gnac_lineups run --season 2025-26 --min-minutes 20
```

`run` = `discover` -> `fetch` -> `build` -> `lineups`. You can run each step on its own:

| command | does | writes |
|---|---|---|
| `discover --season 2025-26 [--all-games]` | reads each team's schedule page, collects box score links (GNAC opponents only unless `--all-games`) | `data/games.csv` |
| `fetch [--delay 1.5]` | downloads each box score once, cached by URL; one worker per site in parallel, each site gets at most one request per `--delay` seconds | `data/html/` |
| `build [--html-dir DIR]` | parses every cached page (or a folder of pages you saved), skips duplicate copies of the same game, rebuilds lineups | `segments.csv`, `events.csv`, `issues.csv`, `games_parsed.csv`, `players.csv` |
| `lineups [--min-minutes 20] [--sizes 5 3 2]` | aggregates lineups and prints the top 15 | `lineups_5.csv`, `lineups_3.csv`, `lineups_2.csv` |
| `inspect URL_or_FILE` (.html or .pdf) | shows teams, starters, how plays were classified, and any lineup problems for one game | stdout |

Each conference game appears on both schools' sites; `build` keeps one copy.
The 2- and 3-player tables use twice the minutes cutoff.

## Seasons and folders

Every command takes `--season` (default `2025-26`). Each season's results live in their own folder,
and downloaded pages are shared:

```
data/html/          downloaded box score pages (cache, all seasons)
data/2025-26/       games.csv, segments.csv, events.csv, player_box.csv, lineups_*.csv, players_rapm.csv, teams.csv, ...
data/2024-25/       same files for 2024-25
```

So `data/segments.csv` elsewhere in this README means `data/<season>/segments.csv`. Results from older
versions of the module (written straight into `data/`) are moved into `data/<season>/` automatically the
first time any command runs; the season is read from the box score URLs.

Adding a past season:

```bash
python -m gnac_lineups discover --season 2024-25
python -m gnac_lineups inspect "<one box score URL from each school>"   # check old page layouts parse
python -m gnac_lineups fetch --season 2024-25
python -m gnac_lineups build --season 2024-25
```

Before a past season, check that year's GNAC membership against `config.py`.

### Checking every game: `check`

```bash
python -m gnac_lineups check --season 2024-25
```

Runs the `inspect` checks on every downloaded game of the season (it only reads pages already
fetched, so it doesn't contact the schools' sites) and sorts each game into:

* **OK**: clean
* **CHECK**: used, but worth a look (2+ players' minutes off the box score by more than 1.5, unrecognized
  play wording, 3+ lineup repairs, or several plays not tied to a team)
* **EXCLUDED**: left out of the rankings by the quality checks
* **FAILED**: the page couldn't be parsed

It prints a summary by site (a site with many CHECK/EXCLUDED games usually has a layout or wording the
parser misses), the most common unrecognized play wording with an example, and the games with the largest
minutes gaps. `data/<season>/check_games.csv` has one row per game and `data/<season>/check_details.txt`
has the full `inspect` report for every game that isn't OK (`--all-details` for all games,
`--html-dir` to check a folder of saved pages or PDFs).

## Output columns (`lineups_5.csv`)

`team, lineup, games, minutes, share_of_team_min, possessions, pts_for, pts_against, plus_minus,
off_rtg, def_rtg, net_rtg, pace_per40`

* possessions = average of both teams' `FGA - OREB + TOV + 0.44*FTA` while the lineup was on the floor
* off/def rating = points per 100 possessions; net = off - def
* sorted by net rating; filter with `--min-minutes` so small samples don't dominate

`segments.csv` has one row per team per stretch of unchanged lineups (game, period, clock
start/end, lineup, points and possession counts). Load it yourself for anything custom,
e.g. on/off splits or lineup performance against a specific opponent.

## Player value: `players`

```bash
python -m gnac_lineups players --min-minutes 150             # -> data/players_rapm.csv
python -m gnac_lineups players --validate                     # + reliability checks on your games
python -m gnac_lineups players --all-teams                    # also show non-conference opponents
```

Players from non-conference opponents (when built with `--all-games`) are used in the fit, since
their minutes help pin down the GNAC players' values, but are hidden from the printed rankings.
`players_rapm.csv` keeps everyone, with a `gnac` True/False column.

Built from `segments.csv` (re-run `build` first so it includes the home/away column).

| column | meaning |
|---|---|
| `rapm` | regularized adjusted plus-minus: points per 100 possessions she adds vs. an average GNAC player, controlling for every teammate and opponent on the floor |
| `o_rapm`, `d_rapm` | offense and defense parts (`d_rapm` > 0 = opponents score less with her on the floor) |
| `rapm_lo90`, `rapm_hi90`, `rapm_se` | 90% range and standard error |
| `rapm_vs_team` | her `rapm` minus her team's possession-weighted average: better or worse than her own teammates |
| `team_net` | her team's rating (net points per 100 vs. average, home-court adjusted) from a team-only model |
| `on_net`, `off_net`, `on_off` | team net rating with her on vs. off the floor, in games she played (noisy: see `--validate`) |
| `plus_minus`, `minutes`, `possessions`, `games` | raw exposure |

How it works: each segment gives two rows (one per team on offense) with +1 for the five
offensive players, +1 for the five defenders, and a home-court term. The outcome is points per 100
possessions, weighted by possessions. Ridge regression pulls everyone toward average, with the
strength chosen by holding out whole games. The 90% ranges are Bayesian posterior
intervals, so they account for that pull as well as noise.

What to expect at ~18 games per team (from simulated leagues with known player values):
RAPM correlates about 0.55 with true value for rotation players (about 0.65 at 36 games), and a
typical 90% range is about ±5 points. Treat it as tiers (clearly positive / average / clearly
negative), not an exact order.

### Box-score prior (on by default)

Plain RAPM pulls every player toward average, which mostly hurts players with few minutes.
With the prior, each player is pulled toward what her own stats suggest instead:

1. `build` derives per-player, per-game stats from the play-by-play (`data/player_box.csv`): points,
   FGA, 3PA, FTA, assists, turnovers, offensive/defensive rebounds, steals, blocks, fouls. On the
   Western Washington @ Saint Martin's game these matched the official box score exactly, apart
   from rebounds and turnovers credited to TEAM, which belong to no player.
2. Each player's rates per 100 possessions on the floor are computed, shrunk toward league
   average with 200 possessions of average play so tiny samples don't give wild rates.
3. A regression learns how those rates relate to RAPM (offensive stats -> `o_rapm`, defensive stats
   -> `d_rapm`). It is cross-fitted over players: a player's own RAPM never helps set her own prior.
   The learned weights are printed, for example how much a steal per 100 is worth.
4. RAPM is refitted, pulling each player toward her prior instead of 0 (`box_prior` column).

In simulated seasons (18 games/team) where stats partly reflect true value, accuracy for rotation
players rose from about 0.55 to 0.74 and for bench players from 0.47 to 0.66, with 90% ranges still
covering the truth about 93% of the time. When the stats were made nearly useless, it matched the
no-prior model rather than hurting. `--prior none` turns it off; `--validate` includes
"RAPM + box-score prior" in the prediction test (with each fold's prior built from training games
only), and `--validate --prior none` gives the no-prior reliability to compare.

### Player vs. team

`rapm` already credits the team's results to the players who produced them. `rapm_vs_team`
answers a different question: who stands out from her own teammates (a strong player on a weak
team can rank high there).

`--model team` is an experimental alternative that pulls each player toward her own team's level
instead of the league average (giving `rapm_rel`, plus the combined `rapm`). In simulated seasons
it was no more accurate than the default, and its 90% ranges came out about 1.5x too narrow when
teams really differed in strength, so the default is kept and `rapm_vs_team` is the recommended
"vs teammates" number. `--validate` compares both models on your games.

Note on the prediction test: when most minutes go to each team's starters, team ratings already
capture most of a game, so RAPM only beats a team-only model by a little even when player
differences are real. Split-half reliability is the better check of whether the player ratings
are signal.

### `--validate`: checks on your own games

* **Split-half reliability.** Games are split at random into two halves (10 times by default),
  each half is fitted separately, and the two sets of ratings are correlated. That gives a half-season
  reliability `r`; the full-season estimate is `2r/(1+r)`. Done for RAPM and on/off. Read it like a
  test-retest score: about 0.7+ means the order is mostly signal, about 0.5 means tiers only, under
  about 0.3 means mostly noise.
* **Top-10 stability.** How often each full-season top-10 player is still top 10 using only half the
  games (`validate_top10.csv`).
* **Out-of-sample prediction.** Whole games are held out (5 folds). Each held-out game's final
  margin is predicted from the lineups that actually played, using (a) a league average plus home
  court, (b) a team-only model, (c) RAPM. If RAPM doesn't beat the team-only model, the player-level
  detail is mostly noise (`validate_prediction.csv`).
More minutes help: adding non-conference games (`discover/fetch/build --all-games`) is the
easiest gain. Bench players with few minutes stay near 0 by design.

## Team comparison: `teams`

```bash
python -m gnac_lineups build      # re-run once: writes the tagged data/events.csv
python -m gnac_lineups teams      # -> data/teams.csv, data/teams_ranks.csv
```

Every GNAC team (conference games), with a GNAC-average row:

| group | metrics |
|---|---|
| Efficiency | pace (possessions per 40), offensive / defensive / net rating per 100, points for/against per game |
| Four factors | shooting (eFG%), turnover %, offensive rebound %, free-throw rate, for the offense and for opponents (`opp_*`, `dreb_pct`) |
| Shot mix | share of shots at the rim, other paint shots, midrange and threes, with FG% for each; opponents' three and rim share |
| Points by source | paint, fast-break, second-chance, off-turnover and bench points per game, scored and allowed |
| Ball movement / disruption | assist rate (assists per made shot), steal % and block % |
| Rotation | players averaging 10+ minutes, share of minutes played by the top 5, distinct lineups per game, most-used lineup's share of minutes |
| Game flow | net points per game by quarter, net rating in close games (last 5 minutes of the 4th/OT within 5), 8-0 runs made and allowed per game |

It also prints how each trait correlates with net rating across teams. With only 10 teams that is
a hint, not a finding.

How it's measured: the play-by-play has shot types, not locations, so "rim" = layups, dunks, tip-ins and
putbacks; "paint" = other twos tagged "(in the paint)"; "mid" = other two-point jumpers. Second-chance
points and points off turnovers aren't tagged in the text, so they're derived from how each possession
started; fast-break points use the "(fastbreak)" tag. On the Western Washington @ Saint Martin's game,
paint, fast-break, second-chance, off-turnover and bench points, eFG%, free-throw rate, 3P% and
offensive rebound % all matched the official box score exactly.

### Charts: `data/teams_report.html`

`teams` also writes a self-contained HTML report (open it in any browser, no internet needed);
`python -m gnac_lineups charts` rebuilds it from `teams.csv`. It has:

* offense vs defense scatter with GNAC-average lines, and net rating ranked bars
* a report card: every team's rank (1-10) on 16 measures
* four factors as small multiples, each team's difference from the GNAC average
* shot mix stacked bars and shooting accuracy by shot type
* where the scoring edge comes from (paint, fast break, 2nd chance, off turnovers), results by quarter,
  close games, and rotation
* "does a style go with winning?": pick any trait to plot against net rating, plus every trait's
  correlation with net rating

Hover any mark for details, use "Highlight a team" to follow one team through every chart, switch
light/dark, and open "Table view" under any chart for the exact numbers. Teams share one color and
are labelled by name; blue/red means better/worse than average only where better and worse are defined.

## Team-game table: `teamgames` (input for a mixed model)

```bash
python -m gnac_lineups teamgames                 # every built season -> data/teamgames.csv
python -m gnac_lineups teamgames --no-talent     # skip the talent measures (faster)
```

One row per team per game (two rows per game, one from each side), conference games that passed
the quality checks, across every season under `data/`.

| group | columns |
|---|---|
| ids | `season, game, date, team, opponent, home, tournament, meeting` (`tournament` = 3rd+ meeting of the same two teams in a season, i.e. GNAC tournament; often a neutral site, so don't trust `home` there) |
| outcome | `poss, pts, opp_pts, margin, margin_per100` (use this, weighted by `poss`), `win` |
| style | `pace, three_rate, rim_rate, paint_rate, mid_rate` (% of FGA), `ft_rate` (FTA per FGA), `oreb_pct, dreb_pct, ast_rate` (assists per made FG), `stl_rate` (per opponent possession), `fb_share` (% of points on fast breaks), `bench_share` (% of player-minutes by non-starters), `players_used, top5_share` |
| neutral-state style | `*_n`: the same for the first eleven, counted only while the margin is within 10 and outside the last 2 minutes of the 4th/OT, so trailing teams chasing with threes or leading teams slowing down don't drive them |
| within / between | every style column also as `*_season` (team-season average, possession-weighted: the between-team effect) and `*_within` (game value minus that average: the within-team effect) |
| execution | `exec_efg, exec_tov_pct, exec_opp_efg, exec_opp_tov_pct, exec_dreb_pct`. These mostly *are* the margin (the four factors), so leave them out of a "which styles go with winning" model; use them to study paths (style -> execution -> margin) |
| talent | `talent_returning` (sum over returning players of last season's rating x last season's share of floor time), `returning_min_pct`, `talent_roster` (this season's roster, last-season ratings weighted by this season's minutes, newcomers counted as average), `prev_team_net`. Empty for the first season built. |
| flags | `unusual` (set in `config.py` `UNUSUAL_TEAM_SEASONS`, e.g. Western Oregon 2023-24), `team_season_games` |

Notes:

* Player ratings for the talent measures are RAPM with the box-score prior, fitted per season and saved as
  `data/<season>/player_ratings.csv`.
* "Returning" means the same player on the same team in consecutive seasons (matched on team, surname and
  first initial). A player who transferred between GNAC schools counts as a newcomer at her new school, and a
  name change (e.g. marriage) also breaks the match.
* `talent_returning` uses only last season's information, so it is a clean pre-season talent measure.
  `talent_roster` uses this season's minutes, which coaches partly base on how players perform, so treat it
  as a sensitivity check.
* Checked on the Western Washington @ Saint Martin's game: points, eFG%, 3PA rate, FT rate and offensive
  rebound % (with team rebounds) match the official box score, and players used match the box score.

## GNAC box plus-minus: `bpm`

```bash
python -m gnac_lineups bpm                              # fit on every built season
python -m gnac_lineups bpm --apply-season 2026-27       # score the current season with the saved weights
```

A box plus-minus fitted on GNAC games only, pooled over every built season:

1. For each season, lineup RAPM (no box-score prior) gives each player's offensive and defensive impact, and her
   per-100-possession box rates are computed while she was on the floor.
2. Pooled regressions learn what each stat is worth: offense from points, shot attempts, threes, free throws,
   assists, turnovers and offensive rebounds; defense from defensive rebounds, steals, blocks and fouls. Only
   player-seasons with 300+ possessions are used (`--min-poss`).
3. Team adjustment (`bpm`): a constant per team-season so its players' BPMs, weighted by share of floor time, add
   up to the team's net rating. `bpm_raw` is the box score alone.

Because it only needs box scores, it rates every player from the first week of a season, before lineup data has
built up. Prints the stat weights, a leave-one-season-out check, and a **year-to-year test**: for players on the
same team in consecutive seasons, how well lineup RAPM, `bpm`, `bpm_raw` and blends predict next season's lineup
RAPM. The better of `bpm` and `bpm_raw` becomes the headline rating (saved with the model) and is the one to use for
preseason projections.

Files: `data/bpm_model.json` (weights), `data/bpm_player_seasons.csv` (every player-season), and with
`--apply-season`, `data/<season>/bpm.csv`. Early in 2026-27 build that season with `--all-games`, since most early
games are non-conference.

Tested on five simulated seasons where players carry over and their true value drifts: BPM correlated 0.73-0.83
with true value, vs 0.48 for single-season lineup RAPM; in that simulation box-only BPM predicted next season
best. Real box scores are a weaker guide to impact than the simulated ones, so expect smaller gains; the
year-to-year test on your seasons is the honest measure.

## In-season ratings from history: `rosters`, `backtest`, `players --history`

```
python -m gnac_lineups rosters --season 2026-27            # class year, position, height -> data/2026-27/roster.csv
python -m gnac_lineups rosters --season 2025-26            # (also for past seasons: lets projections use class year)
python -m gnac_lineups backtest --targets 2024-25 2025-26  # how well does this work on seasons we can check?
python -m gnac_lineups players --history --season 2026-27  # preseason projection + games so far
python -m gnac_lineups players --history --season 2026-27 --as-of 2026-12-15   # as things stood on a date
```

**Preseason projection** (offense and defense separately), learned from consecutive seasons you have built:

- returning player: `a + b x last season's BPM` (plus a Fr/So adjustment when rosters exist);
- GNAC transfer (same name, different GNAC team): the same formula on last season's box-only BPM;
- newcomer: the historical average for a first GNAC season (freshmen and others separately with rosters).

**In-season rating**: lineup RAPM pulled toward a prior that starts at the projection and moves to this season's
BPM as she plays: `prior = w x projection + (1 - w) x current BPM`, `w = K / (K + possessions so far)`. Home-court
edge and league scoring level come from the last two seasons, so a few early games can't swing them. Before any
games are built, the output is the projection alone, with a 90% range from how far projections missed in the past.

Each run writes `data/<season>/players_history.csv` and a dated copy in `data/<season>/snapshots/` (named by the
last game used, or `--as-of`). Run it weekly and compare snapshots to see who is rising. `weight_on_projection`
shows how much each rating still leans on last season.

**`backtest`** replays a past season using only earlier seasons: at 10%, 20%, 35%, 50% and 75% of the way through,
it rates players from the games so far and predicts the margins of the remaining games from the lineups that
played them. It compares plain lineup RAPM, RAPM with the in-season box prior (the `players` default), projection
only, and the history method at several K, then names the best K (default 1000). On simulated seasons (RMSE of
remaining-game margins, mean of 3 leagues):

| method | 10% | 20% | 35% | 50% | 75% |
|---|---|---|---|---|---|
| history, K=1000 | 14.6 | 13.6 | 13.6 | 13.2 | 13.9 |
| projection only | 15.5 | 15.2 | 15.7 | 15.8 | 15.9 |
| RAPM + in-season box prior | 21.0 | 17.6 | 14.9 | 14.1 | 14.1 |
| plain lineup RAPM | 21.0 | 17.6 | 15.9 | 14.6 | 14.6 |

The history method wins at every point; early on it's mostly the projection, and by mid-season the gap
narrows. K between 250 and 2000 made little difference. Run `backtest` on your own seasons to check this holds
for real GNAC data (needs at least 2 built seasons before the one replayed).

## Weekly page: projected standings and rankings (`weekly`, `weekly_update.sh`)

```
python -m gnac_lineups weekly --season 2026-27          # -> data/2026-27/site/index.html
bash weekly_update.sh                                    # new games + bpm + weekly, in one go
PAGES_DIR=~/code/gnac-weekly bash weekly_update.sh       # ... and publish to GitHub Pages
```

`weekly` runs the early-season analysis (all of `early`) and adds one page:

- **Projected conference standings**: the rest of the conference schedule played out 10,000 times from each
  team's current rating and its uncertainty: projected record with an 80% range, chance of finishing first, of a
  first-round bye (top 2) and of making the GNAC tournament (top 6). Change with `--bye-teams` /
  `--tourney-teams` if the format changes. The remaining schedule is a double round robin minus the
  conference games already played, unless you put the real one in `data/<season>/schedule.csv` (columns
  `home`, `away`). Ties are broken at random, not by the real tiebreakers.
- **Odds week by week**: tournament and first-place chances with games through each Sunday.
- **Power rankings**: opponent-adjusted team ratings with places moved since last week and a weekly trend.
- **Player rankings**: top 25 players (100+ possessions) by rating: preseason projection updated with this
  season's games, K = 2000 by default. That's the method that predicted best in the backtest on real seasons.
  Shows places moved since last week and each player's weekly trend.

The site folder holds `index.html`, the full `early_report.html`, and CSVs of the standings, odds by week,
power rankings and player rankings.

**weekly_update.sh**: discover, fetch and build the season with non-conference games (only new pages are
downloaded), check, `bpm --apply-season`, `weekly`, and, if `PAGES_DIR` is set, copy the site into that git repo,
keep a dated copy in `archive/<date>/`, commit and push. If any step before publishing fails, nothing is
published. Logs go to `logs/`.

**One-time GitHub Pages setup**

1. On GitHub, create a new public repository, e.g. `gnac-weekly`. (Anyone with the link can see the page.)
2. Clone it next to your project: `git clone https://github.com/<you>/gnac-weekly ~/code/gnac-weekly`
3. In the repository on GitHub: Settings → Pages → Build and deployment → Deploy from a branch → `main`,
   folder `/ (root)`.
4. Run `PAGES_DIR=~/code/gnac-weekly bash weekly_update.sh`. A minute or two later the page is at
   `https://<you>.github.io/gnac-weekly/`, with earlier weeks under `archive/<date>/`.

**Running it every week on a Mac** (optional): `crontab -e` and add one line, e.g. Mondays at 7am:

```
0 7 * * 1 cd /path/to/gnac_lineups && PY=/path/to/env/bin/python PAGES_DIR=$HOME/code/gnac-weekly /bin/bash weekly_update.sh >> logs/cron.log 2>&1
```

Use the full path to your environment's Python (`which python` with the environment active). The Mac
has to be awake at that time. If the project is under Documents, macOS may block cron until you add
`/usr/sbin/cron` under System Settings → Privacy & Security → Full Disk Access. Running the script by hand
each week works just as well.

## Before vs with a coach: `coach`

```
python -m gnac_lineups coach --team "Saint Martin's" --start 2023-24 --coach "Natalie Marlowe"
python -m gnac_lineups coach --team "Saint Martin's" --start 2023-24 --through 2025-26
python -m gnac_lineups coach --team "Saint Martin's" --start 2023-24 --before 2021-22 2022-23 --through 2025-26
```

`--start` is the coach's first season. By default every built season before it is "before" and every season
from it on is "with". `--before` chooses the comparison seasons (e.g. only the predecessor's last two: the team
the new coach inherited), and `--through` sets the last season that counts for the coach (e.g. 2025-26 to leave
out a season in progress). Every built season still goes into the models either way; these options only choose
what is compared. Each combination gets its own output folder. Open `data/coach/<team>_<start>/coach_report.html`.

Every comparison is a difference-in-differences: how much the team moved from before to with the coach, minus how
much the rest of the GNAC moved over the same seasons. Each other GNAC team gets the same calculation as if it had
changed coaches that season (placebos). Verdicts: **clear** = bigger than every placebo and at least 2.5 placebo
spreads; **suggestive** = bigger than 75% of placebos and at least 1.5 spreads; otherwise **can't tell**. On
simulated seasons with no real change, ~2% of measures came out clear and ~15% suggestive by chance (the report
says how many to expect from noise for the number of measures compared).

Measured:
- **Results and style** (opponent-adjusted, teamtrends models with every team's level split at `--start` so the
  eras don't pull toward each other): offensive/defensive/net rating; shot mix, eFG%, turnovers, rebounding,
  free throws, fouls, assisted FGs and fast breaks, on offense and allowed on defense; pace.
- **Rotation**: lineups used and lineup changes per game, players used, minutes share of the top 5.
- **Game management**: points per 100 on possessions right after the team's own timeouts (vs its overall rate;
  media timeouts and defensive timeouts excluded), and 3rd-quarter net minus 1st-half net (halftime adjustments).
- **Same players, new coach**: players on the team both the season before and the coach's first season; change in
  their floor time, usage, shot mix, scoring, assists, rebounds, steals+blocks vs returners elsewhere that year.
- **Results vs talent**: opponent-adjusted net rating minus the preseason roster projection, for every GNAC
  team-season, with the team's seasons highlighted.
- **Players**: returning players and newcomers vs their projections; share of possessions returning.

CSVs next to the report: `changes.csv` (every measure with shifts, placebo spread and verdict), `strength.csv`,
`raw.csv`, `talent.csv`, `team_players.csv`, `inherited.csv`, `inherited_players.csv`, `player_resid.csv`.
Run `rosters --season` for past seasons first if you want class year in the projections.

## Rebuilding history in one go: `rebuild_history.sh`

```
bash rebuild_history.sh                  # backup, rebuild 2021-22..2025-26 with non-conference games,
                                         # add 2017-18..2019-20, current season, all analyses, comparison
bash rebuild_history.sh mixed            # also the PyMC mixed models (slow)
bash rebuild_history.sh old analyze      # just some steps
PY=python3 OLD_SEASONS="2016-17 2017-18 2018-19 2019-20" bash rebuild_history.sh
```

Steps: `backup` (season folders to `data_backup/<time>/`), `recent`, `old`, `current` (each: discover, fetch,
build with `--all-games`, check), `analyze` (teamgames, bpm, backtest, teamtrends, players --history, early),
`compare` (backtest and bpm trained with vs without the older seasons, same target seasons, with a table of the
difference), `mixed`. 2020-21 is skipped unless `INCLUDE_2020_21=1`. A failing season is reported at the end
and the rest still runs; everything is logged to `logs/`. `teamgames` keeps only GNAC-vs-GNAC games unless
given `--all-games`, so the mixed models stay about conference play after seasons are rebuilt with
non-conference games.

## Team trends across seasons, adjusted for opponents: `teamtrends`

```
python -m gnac_lineups teamtrends                       # every built season; focus = the latest
python -m gnac_lineups teamtrends --season 2025-26      # focus on another season
```

Open `data/team_trends/team_trends_report.html`. For each stat (offensive rating, eFG%, turnover %, offensive
rebound %, free-throw rate, fouls, 3-point / rim / midrange share, pace) one model is fit to every game of every
built season:

    team A's offense vs team B's defense = league level (that season) + home edge
        + A's offense effect (program level + this season's deviation)
        + B's defense effect (program level + this season's deviation) + noise

- **The defense effect answers "how much does this defense lower what opponents normally do?"** A defensive
  effect of -6 on offensive rating means opponents score 6 fewer points per 100 against this team than they
  usually do. The report shows each game (the opponent's rating minus that opponent's usual) behind the estimate.
- **Where it comes from**: each defense's effect on opponents' eFG%, turnovers, offensive rebounds and
  free-throw rate, converted to points per 100 with weights fitted on past games. The four add up to
  (close to) the effect measured directly. Separate tables show the shot mix, fouls and rebounding each
  defense allows, and what each offense does against an average defense.
- **History**: each team-season is pulled toward its program's long-run level, and the strength of that pull is
  estimated from the data (spread between programs vs year-to-year spread, fitted by REML). Early in a season
  the estimate leans on the program's history; with more games it follows this season. "Which team traits
  last?" shows, per stat, how much of the difference between teams carries over from season to season.
- **Trends**: offense and defense per team per season, and league-wide levels per season (shot mix, pace,
  fouling...).
- Non-conference opponents (a season built with `--all-games`) get their own effects plus a shared
  non-GNAC level; a season with no GNAC-vs-GNAC games yet shares the previous season's league level.
  Conference tournament games (third meeting) count as neutral-site.

CSVs in `data/team_trends/`: `team_effects.csv` (every team-season × stat: offense/defense effects, SEs and
program levels), `defense_breakdown_<season>.csv`, `defense_games.csv` (every game: what the offense usually
scores and how far the defense held it from that), `league_trends.csv`, `stability.csv`.

Checked on simulated seasons with known effects: defensive effects in the latest season tracked the truth
(correlation ~0.8 for offensive rating) with 90% ranges covering ~90-97%; fitting the same early season with
its history cut the error vs fitting it alone (2.2 vs 2.7 points per 100 on offensive rating); the four-factor
weights were recovered. With ten programs, the "lasting share" of each trait is a rough estimate.

## Early-season trends (before conference play): `early`

```
python -m gnac_lineups discover --season 2026-27 --all-games
python -m gnac_lineups fetch --season 2026-27
python -m gnac_lineups build --season 2026-27 --all-games
python -m gnac_lineups early --season 2026-27
```

Open `data/2026-27/early/early_report.html`. Every game so far is non-conference, so scoreboard numbers mostly
say who a team has played. The report adjusts for that and leans on the preseason projections where this
season's evidence is thin:

- **Team strength vs preseason**: offense/defense ratings (per 100, vs an average GNAC team) for every team in
  the data. GNAC teams are pulled toward their preseason projection (players' projections weighted by expected
  floor time: last season's share for returners and transfers, the typical newcomer share otherwise). Non-conference
  opponents share a group level the model estimates, plus an individual deviation pulled toward it. Home court and
  league scoring come from past seasons. How strongly the projection pulls is learned from past seasons
  (how far team projections missed vs game-to-game noise). "% likely above" is the chance a team is better
  than projected. Also: the scoreboard (raw net) vs the adjusted rating and each team's schedule strength.
- **Week by week**: team ratings with games through each Sunday (and player ratings for the biggest movers).
- **Player breakouts**: in-season rating (as in `players --history`) minus the projection. Opponents' players
  start from their team's estimate, so a weak schedule doesn't make anyone look like a breakout.
- **Role changes**: share of team possessions on the floor, usage, scoring, shot mix, this season vs last.
- **Style changes**: each team's style this season vs last, in close-game minutes where possible. A change
  is shaded only when it's bigger than early-season noise (bootstrap over games), and darker means bigger
  than a normal year-to-year change. The GNAC row shows the whole conference's shift, which is partly the
  non-conference schedule, so compare a team with that row. Shooting and turnovers are shown separately
  because they depend most on opponent quality.

CSVs in `data/2026-27/early/`: `team_strength`, `team_weekly`, `opponents`, `player_breakouts`, `player_weekly`,
`player_roles`, `style_changes`. Options: `--no-weekly` (faster), `--no-style`, `--min-poss-early`, `--K`.

What to keep in mind:

- The gap between the GNAC and its opponents is estimated from the games. An opponent seen once or twice is
  estimated mostly from the average opponent, since there is little else to go on.
- Neutral-site games (holiday tournaments) are recorded as home/away from the box score, so they get a home-court
  adjustment they shouldn't. That's about 1.5 points per 100, small next to early-season noise.
- Newcomers' projections now include a program term: players joining a program that was strong last season
  are projected higher (learned from past seasons). In simulated seasons this cut the error predicting
  remaining-game margins at 10% of the season from 15.5 to 13.8 (projection only) and from 14.6 to 13.2
  (projection + games).

Checked on simulated seasons (10 GNAC teams, 24 non-conference opponents of mixed strength, 8 games each):
after four weeks the adjusted ratings missed true team strength by 5–6 per 100, vs 6–7 for the scoreboard
(after removing its overall level) and 6–10 for the projection alone; the 90% ranges covered 80–100% of
teams, and the opponent level was recovered.

## Mixed model, step 1: `analysis/baseline_model.py`

```bash
pip install pymc arviz
python analysis/baseline_model.py                      # reads data/teamgames.csv
python analysis/baseline_model.py --exclude-unusual    # without flagged team-seasons
```

A random-effects-only (Bayesian, PyMC) model of game margins, before any style variables: how much
of a game's margin is lasting program strength, that season's team, and game-to-game noise.

* One row per game (home team's margin), since `teamgames.csv` has each game twice with opposite margins.
* Home margin per 100 = home court + strength(home team-season) - strength(away team-season) + noise;
  strength = program effect + team-season deviation; noise shrinks with more possessions.
* No season effects: the outcome is a difference between two teams in the same season, so league-wide
  season shifts cancel. Tournament games count as neutral site.

Prints each variance component with a 90% interval, the share of a game's margin variance each explains,
program strengths and the strongest team-seasons, plus sampler checks (want 0 divergences, R-hat < 1.01).
Writes `data/baseline_team_seasons.csv` and `data/baseline_variance.csv`. Takes about 20 seconds.

Tested on five simulated seasons with known values: home court, team-season spread and noise were recovered
within their intervals, and estimated program strengths correlated 0.98 with the true ones. With only 10
programs, the program-spread estimate always has a wide interval.

## Mixed model, step 2: `analysis/style_model.py`

```bash
python analysis/style_model.py                      # reads data/teamgames.csv, ~1 minute
python analysis/style_model.py --exclude-unusual
python analysis/style_model.py --traits pace_n three_rate_n rim_rate_n   # a different trait list
```

Adds a pre-chosen list of style traits (default: pace, three-point rate, rim rate, offensive rebounding,
free-throw rate, all in neutral game states, plus bench minutes share) and returning talent to the step-1
model. Each trait is split three ways for every team-game:

| level | what it compares | data | how to read it |
|---|---|---|---|
| game | this game vs the team's season norm | ~900 team-games | most power; still shaped by opponent and score |
| season | a season vs the program's usual (program held constant) | ~50 team-seasons | "in seasons when a program did more X, was it stronger?" |
| program | lasting program differences | 10 programs | description only, tangled with recruiting and coaching |

Effects are points per 100 possessions for being 1 SD higher than the opponent on that part of the trait.
Season and program averages leave out the game being explained, so a game's own result can't leak into
its season or program part (`--no-loo` includes it, for comparison). Defensive rebounding (`dreb_pct_n`) is
available as an optional trait: add it with `--traits ... dreb_pct_n` to see whether it's rebounding overall
(size/athleticism) or offensive crashing specifically that goes with winning. Pace is shared by both teams, so its game-level term is tempo control: whether the game was played closer
to the home team's usual pace than the away team's. The output marks effects whose 90% interval excludes 0,
and compares variance components with step 1 (how much of the season-to-season and game-to-game variation
style and talent explain). Writes `data/style_effects.csv`.

Tested on 13 simulated GNACs with known effects: about 80% of real game- and season-level effects were
detected, and effects that were truly zero came out "clear" 0 of 36 times when no season effects existed and
6.5% of the time otherwise (about 10% expected from 90% intervals). Season-level pace was among those false
alarms twice, so treat a season-level pace result with extra caution.

Cautions: observational. Free-throw rate and offensive rebounding are partly results of playing well;
game-level style partly reflects how teams respond to opponents. Trust effects that are large, make
basketball sense, and hold up with `--exclude-unusual` and a different trait list.

## PDF box scores

The "PDF version" link on each box score works too. Put PDFs (and/or saved .html pages) in a
folder and run `build --html-dir that_folder`, or `inspect game.pdf` for one game. The PDF has
the complete play log, including plays shown with `--` for the time, so it's a good cross-check
when a web page looks wrong.

## How lineups are rebuilt

1. Period 1 starts with the box score starters (`*` in the GS column).
2. Every later period starts with players inferred from the log itself: anyone who records a play
   or is subbed out before being subbed in was on the floor at the start. Gaps are filled from the
   previous period's closing five. This covers logs that skip the subs made between quarters.
3. Subs at the same clock time are applied as one batch, so lineups never briefly show 6 players.
4. Points come from the running score column and are checked against the final score.
5. Scorer errors are repaired from what happens next in the log:
   * a sub leaves 4 or 6 on the floor -> add the player who acts next without being subbed in,
     or drop the player who is next subbed *in*;
   * a player makes a play while "off" the floor (her sub-in was never logged) -> swap her in for
     the teammate whose next appearance is a sub-in (or who isn't seen again). A play logged just
     before that player's sub at the same clock is left alone.
   Every repair is written to `issues.csv`.
6. Names the play-by-play keeps using that match nobody in the box score (a player missing from one
   site's box score table, or listed under another name) are linked to the one box score player on that
   team who never appears in the play-by-play, or added to the roster if there's no such player. The
   game's warnings (shown by `inspect`) say which.
7. Rebuilt minutes are compared with each player's MIN in the box score. MIN is calculated from
   the same sub log, errors included, so repairs can move a player 2-4 minutes; a gap over 4
   minutes for 2+ players means the page wasn't parsed properly and the game is excluded.

Anything odd (a player in a play who isn't on the floor, a lineup with 4 or 6 players, a final
score mismatch) is written to `data/issues.csv`. Lineups without exactly 5 players are excluded
from the rankings.

### Game quality check

`build` leaves a game out of the rankings, and says why in `games_parsed.csv` (`status` column)
and on screen, when:

* the final play-by-play score doesn't match the box score, or no running score was found
* 2+ players' rebuilt minutes are more than 4 off their box score MIN
* either team has no recognised substitutions (usually a name-format mismatch; this is what
  credits starters with a full 40 minutes)
* more than 5% of the game has a side without exactly 5 players
* several substitution lines name no known player, or >15% of plays can't be tied to a team

Use `build --keep-bad` to include them anyway. Jersey numbers, `*` and `(C)` are stripped from
player names, and the running score is taken from the two columns whose values only increase
through the game and end at the final score, so a jersey-number column is never read as the score.

## If something doesn't parse

* Run `inspect` on that game. "unclassified plays" and "events with no team" show which wording
  the parser didn't recognize; add the phrase to `classify()` in `gnac_lineups/pbp.py`.
* A school's site URL changed or a team was added: edit `gnac_lineups/config.py`.
* If a site blocks scripted requests, save the box score pages from your browser
  (File > Save Page As) into a folder and run `build --html-dir that_folder`.

## Tests

`python -m pytest -q tests` simulates games with known lineups, renders them in both Sidearm
play-by-play styles (modern "Jane Doe made layup." and legacy "GOOD! LAYUP by DOE,JANE"), and
checks that minutes and plus-minus are recovered exactly.

Please keep the default delay between requests to avoid putting load on the schools' sites.
