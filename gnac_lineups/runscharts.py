"""Run-response report: one self-contained HTML page from runs.runs_analysis results.

Same conventions as the momentum report: every value is points over the next few minutes compared with what
the teams' ratings expect, drawn as a dot with its 90% range around zero, in one color.
"""

from html import escape

from .earlycharts import CSS, EXTRA_CSS, JS, _key, _tbl
from .momentumcharts import MORE, _verdict, dot_rows


def _corr_text(c, what):
    if c["r"] != c["r"]:
        return f"{what}: not enough data."
    return (f"{what}: r = {c['r']:+.2f} (90% range {c['lo90']:+.2f} to {c['hi90']:+.2f}, {c['n']} pairs, "
            f"p = {c['p']:.2f}: {_verdict(c['p'])}).")


def build_runs_report(res, out_html, seasons, title="How do GNAC teams respond to runs?"):
    sections = []
    run, mins = res["run"], res["window"] // 60
    art = "an" if str(run).startswith("8") or run in (11, 18) else "a"

    def card(h, sub, body, table=""):
        sections.append(f'<section class="card"><h2>{h}</h2><p class="sub">{sub}</p>{body}{table}</section>')

    lg = res["league"].set_index("term")
    key = f"run ({run}+ unanswered)"
    rr = lg.loc[key]
    rep = res["repeat"]
    sh, yy = rep["split_half"], rep["year_to_year"]
    trait = "yes" if (sh["p"] == sh["p"] and sh["p"] < 0.05 and sh["r"] > 0) else ("maybe" if sh["p"] == sh["p"] and sh["p"] < 0.10 and sh["r"] > 0 else "no")
    scope = "conference games" if res.get("conference_only", True) else "all games"
    callout = (f'<div class="callout"><div class="stat"><b>{rr.effect:+.1f}</b><span>points over the next {mins} minutes '
               f'after conceding {art} {run}-0 run, vs the same margin and time without one: {_verdict(rr.p)}</span></div>'
               f'<div class="stat"><b>{res["n_runs"]}</b><span>runs of {run}+ unanswered points in {res["n_games"]} '
               f'{scope}</span></div>'
               f'<div class="stat"><b>{trait}</b><span>evidence that run response is a repeatable team trait '
               f'(odd vs even games)</span></div>'
               f'<div class="stat"><b>{res["sd"]:.1f}</b><span>points: typical swing over {mins} minutes around '
               f'expectation</span></div></div>')

    st = res["spurts"]
    items = [("row", r.spurt, r.response, r.lo90, r.hi90,
              f"{r.spurt}\n{r.moments} moments · next {mins} min: {r.win_net:+.2f} net points, {r.expected:+.2f} expected\n"
              f"{r.response:+.2f} vs expected (90% range {r.lo90:+.2f} to {r.hi90:+.2f})", None) for r in st.itertuples()]
    card(f"What happens in the next {mins} minutes",
         f"Every moment a team is scored on, grouped by how many unanswered points the opponent has just reached. "
         f"Each row: the team's net points over the next {mins} minutes minus what the teams' ratings expect "
         f"(ratings from the rest of the season, without this game). These are raw averages: every row sits above zero "
         f"because the team that was just scored on gets the next possession. Compare the rows with each other, and "
         f"see the next chart for the comparison at the same margin and time.",
         _key([("dot", "average"), ("range", "90% range")]) + dot_rows(items, unit=f"net points in the next {mins} min vs expected", aria="Response by spurt size"),
         _tbl(st, ["spurt", "moments", "win_net", "expected", "response", "lo90", "hi90"],
              ["Opponent's spurt", "Moments", "Net pts", "Expected", "Vs expected", "90% low", "90% high"], nd=2))

    items = []
    for t, r in lg.iterrows():
        items.append(("row", t, r.effect, r.lo90, r.hi90,
                      f"{t}\n{r.effect:+.2f} points (90% range {r.lo90:+.2f} to {r.hi90:+.2f}), p = {r.p:.2f} → {_verdict(r.p)}\n{r.n} moments", None))
    card("All at once",
         f"One regression of the next-{mins}-minute response on the run, smaller spurts, timeouts, the score margin "
         f"(trailing teams always do a bit better, since leaders ease off), how the game has gone against "
         f"expectation so far (a run partly signals an off night), the half and home court. The run row is the "
         f"answer: points after {art} {run}-0 run compared with a moment at the same margin and time without one. "
         f"Positive = teams bounce back; negative = runs carry on. Standard errors account for moments in the same game "
         f"being related.",
         dot_rows(items, unit="points vs a comparable moment", aria="Regression effects"),
         _tbl(lg.reset_index(), ["term", "n", "effect", "lo90", "hi90", "p"], ["Effect", "Moments", "Points", "90% low", "90% high", "p"], nd=2))

    tm = res["teams"]
    if len(tm):
        items = [("row", r.team, r.shrunk, r.lo90, r.hi90,
                  f"{r.team}\nAfter runs {r.after_runs:+.2f}, other moments {r.other:+.2f} (raw difference {r.raw:+.2f})\n"
                  f"Estimate {r.shrunk:+.2f}, pulled toward the league average · {r.runs} runs in {r.games} games", r.team)
                 for r in tm.itertuples()]
        tau = res["team_tau"]
        sub = ("Each team's response after runs minus its response at other moments (so a team that is simply better "
               "than its rating doesn't count as resilient), all seasons, pulled toward the league average by how much "
               "teams genuinely differ. ")
        sub += ("The data show no differences between teams beyond chance, so every team is shown at the league average."
                if not tau or tau != tau or tau < 1e-6 else f"Teams' true differences are estimated at about ±{tau:.1f} points.")
        card("Which teams answer runs?", sub, dot_rows(items, unit="points: after runs minus other moments", aria="Run response by team"),
             _tbl(tm, ["team", "runs", "after_runs", "other", "raw", "shrunk", "lo90", "hi90"],
                  ["Team", "Runs faced", "After runs", "Other moments", "Raw difference", "Estimate", "90% low", "90% high"], nd=2))

    full = sh.get("full_season", float("nan"))
    card("Is it a trait?",
         "A real trait shows up again: in odd and even games of the same season, and from one season to the next. "
         + _corr_text(sh, "Odd vs even games of each team-season")
         + (f" Stepped up to a full season, that's a reliability of about {full:.2f} (1 = perfectly repeatable, 0 = noise)."
            if full == full else "")
         + " " + _corr_text(yy, "One season vs the next (same team; rosters change, so this is the stricter test)")
         + " If neither is clearly positive, team-to-team differences in run response are mostly luck.", "")

    to = res["timeouts"]
    if len(to):
        items = [("row", r.after_run, r.response, r.lo90, r.hi90,
                  f"{r.after_run}\n{r.moments} runs · {r.response:+.2f} (90% range {r.lo90:+.2f} to {r.hi90:+.2f})", None)
                 for r in to.itertuples()]
        tr = lg.loc["timeout after a run"] if "timeout after a run" in lg.index else None
        extra = (f" In the regression, a timeout after a run is worth {tr.effect:+.2f} points (p = {tr.p:.2f}: "
                 f"{_verdict(tr.p)}).") if tr is not None else ""
        card("Does a timeout help?",
             f"After runs: the response when the team called a timeout within a minute (before the next score) vs when it "
             f"didn't, adjusted for margin and time.{extra} Coaches choose when to call timeouts, often at the worst "
             f"moment of a run, so this is a comparison, not proof of cause.",
             dot_rows(items, unit=f"net points in the next {mins} min vs expected", aria="Timeouts after runs"),
             _tbl(to, ["after_run", "moments", "response", "lo90", "hi90"], ["After the run", "Runs", "Vs expected", "90% low", "90% high"], nd=2))

    sections.append('<section class="card"><h2>How much could this detect?</h2><p class="sub">'
                    "On simulated seasons (3 seasons, 10 teams, conference games), a league-wide response of 2 points "
                    "after runs was found every time, and real team differences with a spread of 3 points showed up "
                    "every time in both repeatability checks. With no effect planted, nothing showed up, and a "
                    "built-in \"trailing teams play better\" effect wasn't mistaken for a run effect.</p></section>")
    teams = sorted(tm.team) if len(tm) else []
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}{EXTRA_CSS}{MORE}</style></head><body><div class="viz-root">
<h1>{escape(title)}</h1><p class="sub">{escape(', '.join(seasons))}. {res['n_games']} {scope}. A run = the opponent reaching
{run} unanswered points; the response = net points over the next {mins} minutes vs what the teams' ratings expect. Hover any
mark for details; every chart has a table view.</p>
{callout}
<div class="bar"><label>Highlight a team <select id="hl"><option value="">None</option>{''.join(f'<option value="{escape(t)}">{escape(t)}</option>' for t in teams)}</select></label><button id="theme" type="button">Light / dark</button></div>
{''.join(sections)}
</div><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html