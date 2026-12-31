#!/usr/bin/env bash
# Weekly update: pull in the newest games, rebuild ratings, standings and rankings, and optionally publish.
#
# Run from the project folder (the one containing gnac_lineups/ and data/):
#   bash weekly_update.sh
#   PAGES_DIR=~/code/gnac-weekly bash weekly_update.sh       # also publish to a GitHub Pages repo
#   PY=/opt/miniconda3/envs/college_bb/bin/python bash weekly_update.sh   # a specific Python (needed for cron)
#
# Steps
#   1. discover + fetch + build the current season with non-conference games (pages already downloaded are
#      reused, so only new games are fetched), then check it
#   2. score this season's players with the saved box plus-minus weights (bpm --apply-season)
#   3. weekly: early-season analysis, projected standings, power and player rankings
#      -> data/<season>/site/index.html (+ early_report.html and CSVs)
#   4. if PAGES_DIR is set: copy the site into that git repo (a clone of your GitHub Pages repo), keep a dated
#      copy of this week's page in archive/<date>/, commit and push
#
# Steps 1-3 stop the script if they fail (so a broken week never overwrites the published page).
# Everything is logged to logs/weekly_<timestamp>.log.

set -u -o pipefail

PY="${PY:-$(command -v python >/dev/null 2>&1 && echo python || echo python3)}"
SEASON="${SEASON:-2026-27}"
DELAY="${DELAY:-1.5}"
PAGES_DIR="${PAGES_DIR:-}"
WEEKLY_ARGS="${WEEKLY_ARGS:-}"          # extra options for `weekly`, e.g. "--tourney-teams 6 --bye-teams 2"

PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT" || exit 1
if [ ! -d gnac_lineups ]; then
  echo "Run this from the project folder (it needs gnac_lineups/ next to it)." >&2
  exit 1
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
TODAY="$(date +%Y-%m-%d)"
mkdir -p logs
LOG="logs/weekly_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1

gl() { "$PY" -m gnac_lineups "$@"; }
step() { echo; echo "=== $1  ($(date '+%H:%M:%S'))"; }
fail() { echo; echo "!!! $1 failed. Nothing was published. See $LOG"; exit 1; }

echo "Weekly update for $SEASON, $(date)"
echo "python: $PY ($("$PY" --version 2>&1))"

step "1/4 new games"
gl discover --season "$SEASON" --all-games --delay "$DELAY" || fail "discover"
gl fetch --season "$SEASON" --all-games --delay "$DELAY" || fail "fetch"
gl build --season "$SEASON" --all-games --delay "$DELAY" || fail "build"
gl check --season "$SEASON" || echo "(check reported problems; continuing; see above)"

step "2/4 box plus-minus with the saved weights"
if [ -f data/bpm_model.json ]; then
  gl bpm --apply-season "$SEASON" || echo "(bpm --apply-season failed; continuing)"
else
  echo "(no data/bpm_model.json yet: run 'python -m gnac_lineups bpm' once; skipping)"
fi

step "3/4 standings and rankings"
# shellcheck disable=SC2086
gl weekly --season "$SEASON" $WEEKLY_ARGS || fail "weekly"
SITE="data/$SEASON/site"
[ -f "$SITE/index.html" ] || fail "weekly (no $SITE/index.html)"

step "4/4 publish"
if [ -z "$PAGES_DIR" ]; then
  echo "PAGES_DIR not set: not publishing. Open $SITE/index.html in a browser."
else
  if [ ! -d "$PAGES_DIR/.git" ]; then
    fail "publish: $PAGES_DIR is not a git repository (clone your GitHub Pages repo there first)"
  fi
  cp "$SITE"/*.html "$SITE"/*.csv "$PAGES_DIR"/ || fail "copying the site"
  mkdir -p "$PAGES_DIR/archive/$TODAY"
  cp "$SITE/index.html" "$PAGES_DIR/archive/$TODAY/index.html"
  cp "$SITE/early_report.html" "$PAGES_DIR/archive/$TODAY/early_report.html"
  (
    cd "$PAGES_DIR" || exit 1
    git add -A
    if git diff --cached --quiet; then
      echo "Nothing changed since the last publish."
    else
      git commit -q -m "Weekly update $TODAY ($SEASON)" && git push -q && echo "Published: pushed to $(git remote get-url origin)"
    fi
  ) || fail "git commit/push in $PAGES_DIR"
fi

echo
echo "Done. Page: $SITE/index.html   Log: $LOG"
