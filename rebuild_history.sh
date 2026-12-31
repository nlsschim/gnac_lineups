#!/usr/bin/env bash
# Rebuild GNAC history with non-conference games, add older seasons, then rerun every analysis.
#
# Run from the project folder (the one containing gnac_lineups/ and data/):
#   bash rebuild_history.sh                 # everything except the PyMC mixed models
#   bash rebuild_history.sh recent old      # only some steps (see STEPS below)
#   bash rebuild_history.sh mixed           # just the mixed models (slow)
#   PY=python3 OLD_SEASONS="2016-17 2017-18 2018-19 2019-20" bash rebuild_history.sh
#
# Steps, in order:
#   backup   copy every existing data/<season>/ to data_backup/<timestamp>/ (downloaded pages are not copied;
#            they stay in data/html and are reused, so rebuilding is quick)
#   recent   RECENT_SEASONS: discover + fetch + build with --all-games (adds non-conference games), then check
#   old      OLD_SEASONS: the same, for seasons before 2021-22
#   current  CURRENT season so far, with --all-games
#   analyze  teamgames (conference only), bpm, backtest, teamtrends, players --history and early for CURRENT
#   compare  backtest + bpm trained on RECENT_SEASONS only vs OLD + RECENT, on the same target seasons
#   mixed    baseline and style mixed models on the new teamgames.csv (PyMC; not run unless asked)
#
# Everything is logged to logs/rebuild_<timestamp>.log. A failing season or step is reported at the end and
# the script carries on with the rest.

set -u -o pipefail

PY="${PY:-$(command -v python >/dev/null 2>&1 && echo python || echo python3)}"
RECENT_SEASONS="${RECENT_SEASONS:-2021-22 2022-23 2023-24 2024-25 2025-26}"
OLD_SEASONS="${OLD_SEASONS:-2017-18 2018-19 2019-20}"
INCLUDE_2020_21="${INCLUDE_2020_21:-0}"      # 1 = also build 2020-21 (COVID-disrupted; check it before trusting it)
CURRENT="${CURRENT:-2026-27}"
BACKTEST_TARGETS="${BACKTEST_TARGETS:-2023-24 2024-25 2025-26}"
COMPARE_TARGETS="${COMPARE_TARGETS:-2024-25 2025-26}"
DELAY="${DELAY:-1.5}"                        # seconds between requests to the same site

STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(backup recent old current analyze compare)
fi
if [ "$INCLUDE_2020_21" = "1" ]; then
  OLD_SEASONS="$OLD_SEASONS 2020-21"
fi

PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT" || exit 1
if [ ! -d gnac_lineups ]; then
  echo "Run this from the project folder (it needs gnac_lineups/ next to it)." >&2
  exit 1
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs
LOG="logs/rebuild_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1

FAILED=()
want() { local s; for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=================================================================="; echo "== $*"; echo "== $(date '+%Y-%m-%d %H:%M:%S')"; echo "=================================================================="; }
run() {   # run <label> <command...>: log it, keep going on failure
  echo; echo "--- $1"; shift
  echo "\$ $*"
  if ! "$@"; then
    echo "!!! FAILED: $*"
    FAILED+=("$*")
    return 1
  fi
}
gl() { "$PY" -m gnac_lineups "$@"; }

build_season() {   # discover, fetch, build (all games), check
  local s="$1"
  banner "Season $s (all games)"
  run "discover $s" gl discover --season "$s" --all-games --delay "$DELAY" || return 1
  run "fetch $s" gl fetch --season "$s" --all-games --delay "$DELAY" || return 1
  run "build $s" gl build --season "$s" --all-games --delay "$DELAY" || return 1
  run "check $s" gl check --season "$s"
}

echo "GNAC history rebuild, $(date)"
echo "python: $PY ($("$PY" --version 2>&1))"
echo "steps: ${STEPS[*]}"
echo "recent: $RECENT_SEASONS | old: $OLD_SEASONS | current: $CURRENT"
echo "log: $LOG"

# ------------------------------------------------------------------ backup
if want backup; then
  banner "Backing up existing season results"
  BK="data_backup/$STAMP"
  n=0
  for d in data/*/; do
    s="$(basename "$d")"
    case "$s" in
      [0-9][0-9][0-9][0-9]-[0-9][0-9]) mkdir -p "$BK"; cp -R "$d" "$BK/$s"; n=$((n + 1)) ;;
    esac
  done
  for f in data/teamgames.csv data/bpm_model.json data/backtest.csv; do
    [ -f "$f" ] && { mkdir -p "$BK"; cp "$f" "$BK/"; }
  done
  if [ "$n" -gt 0 ]; then echo "copied $n season folders to $BK"; else echo "nothing to back up"; fi
fi

# ------------------------------------------------------------------ builds
if want recent; then
  for s in $RECENT_SEASONS; do build_season "$s"; done
fi
if want old; then
  for s in $OLD_SEASONS; do build_season "$s"; done
  echo
  echo "Older seasons: look at the 'check' output above for each one (CHECK / EXCLUDED games, unmatched subs)."
  echo "Seasons before 2021 use the older StatCrew play-by-play text more often."
fi
if want current; then
  build_season "$CURRENT"
fi

# ------------------------------------------------------------------ analyses
if want analyze; then
  banner "Analyses on every built season"
  run "team-game table (conference games only, for the mixed models)" gl teamgames
  run "pooled BPM (weights + year-to-year test)" gl bpm
  # shellcheck disable=SC2086
  run "backtest: projections + games so far vs the rest of each season" gl backtest --targets $BACKTEST_TARGETS
  run "team trends across seasons (offense/defense, defense breakdown, style)" gl teamtrends
  if [ -d "data/$CURRENT" ]; then
    run "player ratings for $CURRENT from history" gl players --history --season "$CURRENT"
    run "early-season report for $CURRENT" gl early --season "$CURRENT"
    run "team trends focused on $CURRENT" gl teamtrends --season "$CURRENT"
  else
    echo "(no data/$CURRENT yet: skipping players --history and early)"
  fi
fi

# ------------------------------------------------------------------ compare training sets
if want compare; then
  banner "Do the older seasons help? Same targets, two training sets"
  echo "Targets: $COMPARE_TARGETS. Each backtest replays a target season using only seasons before it,"
  echo "so the only difference between the two runs is whether $OLD_SEASONS are available to learn from."
  CMP="compare_runs/$STAMP"
  for setname in recent_only with_old; do
    root="$CMP/$setname/data"
    mkdir -p "$root"
    seasons="$RECENT_SEASONS"
    [ "$setname" = "with_old" ] && seasons="$OLD_SEASONS $RECENT_SEASONS"
    for s in $seasons; do
      [ -d "data/$s" ] && ln -s "$PROJECT/data/$s" "$root/$s"
    done
    echo; echo "##### training set: $setname ($(ls "$root" | tr '\n' ' '))"
    (
      cd "$CMP/$setname" || exit 1
      export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
      rc=0
      # shellcheck disable=SC2086
      run "backtest ($setname)" "$PY" -m gnac_lineups backtest --targets $COMPARE_TARGETS --K 500 1000 2000 || rc=1
      run "bpm ($setname)" "$PY" -m gnac_lineups bpm || rc=1
      exit $rc
    ) || FAILED+=("compare $setname (backtest or bpm)")
  done
  "$PY" - "$CMP" <<'PYEOF' || FAILED+=("compare summary")
import sys
from pathlib import Path
import pandas as pd
cmp = Path(sys.argv[1])
parts = []
for name in ("recent_only", "with_old"):
    f = cmp / name / "data" / "backtest.csv"
    if f.exists():
        parts.append(pd.read_csv(f).assign(training=name))
if len(parts) < 2:
    print("comparison incomplete (see errors above)")
    sys.exit(0)
r = pd.concat(parts)
r = r[r.method.isin(["projection only", "history, K=1000", "plain lineup RAPM"])]
print("\n==== Error predicting the rest of each target season (RMSE, points; lower is better) ====")
print("rows: method / training set; columns: share of the season already played\n")
t = r.pivot_table(index=["method", "training"], columns="fraction", values="margin_rmse").round(2)
print(t.to_string())
d = (r[r.training == "with_old"].groupby(["method", "fraction"]).margin_rmse.mean()
     - r[r.training == "recent_only"].groupby(["method", "fraction"]).margin_rmse.mean()).unstack().round(2)
print("\nwith_old minus recent_only (negative = the older seasons help):\n")
print(d.to_string())
print("\nThe plain lineup RAPM row doesn't use history, so it should barely change; it's a sanity check.")
PYEOF
fi

# ------------------------------------------------------------------ mixed models (slow)
if want mixed; then
  banner "Mixed models (PyMC) on data/teamgames.csv"
  [ -f data/teamgames.csv ] || run "team-game table" gl teamgames
  run "baseline model" "$PY" analysis/baseline_model.py
  run "style model" "$PY" analysis/style_model.py
fi

# ------------------------------------------------------------------ summary
banner "Done"
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "All steps finished without errors."
else
  echo "${#FAILED[@]} step(s) failed:"
  for f in "${FAILED[@]}"; do echo "  - $f"; done
  echo "Search the log for '!!! FAILED' to see each error."
fi
echo
echo "Reports:"
echo "  data/team_trends/team_trends_report.html"
[ -d "data/$CURRENT" ] && echo "  data/$CURRENT/early/early_report.html"
echo "Full log: $LOG"
[ ${#FAILED[@]} -eq 0 ]
