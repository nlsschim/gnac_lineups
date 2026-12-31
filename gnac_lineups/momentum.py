"""Do teams respond to wins and losses? Results after each kind of game, compared with what was expected.

1. Expected margin of every game, from team ratings fitted on the rest of that season, leaving out only
   that game. Ridge ratings tuned on the data are the best guess from everything else known, so with no
   momentum nothing else known before the game (the last result, the streak, the last game's surprise) can
   predict its surprise; the previous game is judged with these same ratings, so it never sees this game.
   (The older option, --leave neighbours, also leaves out the games just before and after; a loss there then
   hints the team is weaker than its ratings say, which biases the next game and needed a large correction.)
   Strength is otherwise assumed steady within a season; drifting strength ("form") is tested separately below.
       margin per 100 possessions = home edge x (+1 home / -1 away / 0 neutral) + rating(team) - rating(opp)
   Ridge-fitted per season; non-GNAC opponents share a group level. The penalty is chosen by how well
   left-out games are predicted.
2. Surprise = actual margin - expected margin (points, from the team's side), and win - expected win chance.
3. State of the previous game: won/lost, as favourite/underdog, by how much, the streak, days of rest, home/road.
   Average surprise after each state; with no response to results, every average is about zero.
4. League-wide regression of surprise on: lost last game, last game's surprise, 3+ game losing/winning
   streak, back-to-back (standard errors clustered by team-season).
5. Each team's bounce-back (surprise after a loss minus after a win), pulled toward the league average by
   how much teams genuinely differ (empirical Bayes).
Every result is still calibrated (the correction should now be near zero, a check in itself): the same analysis is run on many simulated seasons with the real schedule and
no momentum at all, and what those produce by chance is subtracted, with their spread as the uncertainty.

6. Form: (a) correlation of consecutive surprises; (b) a two-state hidden Markov model ("hot"/"cold", each
   with its own mean surprise, staying in a state with some probability) against no states at all,
   compared on held-out team-seasons. If the hidden states don't predict held-out games better, game-to-
   game swings look like noise.
"""

from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .config import canonical_team
from .early import team_game_rows
from .players import offense_rows


def is_gnac_default(team):
    return canonical_team(team) is not None


def _phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ------------------------------------------------------------------ games

def game_table(root, seasons, is_gnac=is_gnac_default):
    """One row per team per game: season, game, date, team, opponent, home (+1 / -1 / 0 neutral), points for
    and against, possessions (average of both teams), margin in points and per 100."""
    parts = []
    for s in seasons:
        seg = pd.read_csv(Path(root) / s / "segments.csv")
        g = team_game_rows(offense_rows(seg))
        d = pd.to_datetime(seg.drop_duplicates("game").set_index("game").date, errors="coerce", format="mixed")
        opp = g.rename(columns={"team": "opponent", "opponent": "team", "pts": "pts_against", "poss": "poss_against"})
        m = g.merge(opp[["game", "team", "pts_against", "poss_against"]], on=["game", "team"])
        m["season"] = s
        m["date"] = m.game.map(d)
        parts.append(m)
    t = pd.concat(parts, ignore_index=True)
    return finish_table(t, is_gnac)


def finish_table(t, is_gnac=is_gnac_default):
    """Common columns from a table with season, game, date, team, opponent, home, pts, pts_against, poss,
    poss_against."""
    t = t.rename(columns={"pts": "pts_for"}).copy()
    t["poss_game"] = (t.poss + t.poss_against) / 2
    t["margin"] = t.pts_for - t.pts_against
    t["margin100"] = 100 * (t.pts_for / t.poss - t.pts_against / t.poss_against)
    # GNAC teams meeting a third time in a season = conference tournament: neutral site
    gn = t.team.map(is_gnac) & t.opponent.map(is_gnac)
    pair = t.apply(lambda r: (r.season,) + tuple(sorted((r.team, r.opponent))), axis=1)
    order = t.sort_values("date").assign(pair=pair).drop_duplicates("game").groupby("pair").cumcount() + 1
    meeting = t.game.map(dict(zip(t.sort_values("date").drop_duplicates("game").game, order)))
    t.loc[gn & (meeting >= 3), "home"] = 0.0
    return t.sort_values(["season", "date", "game"]).reset_index(drop=True)


# ------------------------------------------------------------------ expected margins from the rest of the season

class SeasonModel:
    """Ridge on one row per game (home side's margin per 100): home edge + rating(home) - rating(away).
    Supports refitting with some games left out cheaply (subtract their rows from the normal equations)."""

    def __init__(self, games, lam, is_gnac=is_gnac_default, lam_group=5.0):
        g = games[games.home >= 0].drop_duplicates("game")      # one row per game, from the home (or first) side
        self.g = g.reset_index(drop=True)
        teams = sorted(set(games.team) | set(games.opponent))
        self.idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        self.n = n
        gn = np.array([is_gnac(t) for t in teams])
        self.gn = gn
        X = np.zeros((len(self.g), n + 2))
        r = np.arange(len(self.g))
        X[r, self.g.team.map(self.idx).to_numpy()] = 1.0
        X[r, self.g.opponent.map(self.idx).to_numpy()] = -1.0
        X[:, n] = self.g.home.to_numpy(float)                  # home edge (0 for neutral)
        # non-GNAC teams' shared level: +1 when the "home" side is non-GNAC, -1 when the other side is
        X[:, n + 1] = (~gn[self.g.team.map(self.idx).to_numpy()]).astype(float) - \
            (~gn[self.g.opponent.map(self.idx).to_numpy()]).astype(float)
        self.X = X
        self.y = self.g.margin100.to_numpy(float)
        self.w = self.g.poss_game.to_numpy(float)
        pen = np.full(n + 2, lam)
        pen[n] = 1e-3
        pen[n + 1] = lam_group
        self.A = X.T @ (X * self.w[:, None]) + np.diag(pen)
        self.b = X.T @ (self.w * self.y)
        self.row_of = {gid: i for i, gid in enumerate(self.g.game)}

    def coef_without(self, games_out):
        rows = [self.row_of[g] for g in games_out if g in self.row_of]
        if not rows:
            return np.linalg.solve(self.A, self.b)
        Xo, wo, yo = self.X[rows], self.w[rows], self.y[rows]
        A = self.A - Xo.T @ (Xo * wo[:, None])
        b = self.b - Xo.T @ (wo * yo)
        return np.linalg.solve(A, b)

    def expected100(self, coef, team, opp, home):
        it, io = self.idx[team], self.idx[opp]
        lvl = coef[self.n + 1]
        rt = coef[it] + (0 if self.gn[it] else lvl)
        ro = coef[io] + (0 if self.gn[io] else lvl)
        return home * coef[self.n] + rt - ro


def choose_lambda(table, grid=(35, 70, 140, 280, 560, 1120), is_gnac=is_gnac_default):
    """Penalty (in possessions) that best predicts each game from the rest of its season."""
    best = None
    for lam in grid:
        err, wsum = 0.0, 0.0
        for s, d in table.groupby("season"):
            m = SeasonModel(d, lam, is_gnac)
            for r in m.g.itertuples():
                c = m.coef_without([r.game])
                e = r.margin100 - m.expected100(c, r.team, r.opponent, r.home)
                err += r.poss_game * e ** 2
                wsum += r.poss_game
        mse = err / wsum
        if best is None or mse < best[1]:
            best = (lam, mse)
    return best[0]


def surprises(table, lam, focus=None, is_gnac=is_gnac_default, conference_only=True, leave="one"):
    """For every game of the focus teams (default: GNAC teams): expected margin from ratings fitted without
    this game; surprise in points; expected win chance.

    leave="one": leave out only the game being predicted. The ratings then use everything else known,
    including the previous game, so (with the penalty tuned to the data) the previous result carries no
    leftover information about team strength and can't fake a bounce-back. leave="neighbours": also leave out
    the team's previous and next games (the original version); a loss there then hints the team is weaker
    than its ratings, which makes the next game look worse than it was.

    conference_only: study the sequence of conference games only (non-conference games still go into the
    ratings). Non-conference opponents are seen once to three times a season, so their games' expectations
    are too rough to measure game-to-game responses reliably."""
    focus = focus or is_gnac
    out = []
    for s, d in table.groupby("season"):
        m = SeasonModel(d, lam, is_gnac)
        sel = d[d.team.map(focus)]
        if conference_only:
            sel = sel[sel.opponent.map(is_gnac)]
        for t, tg in sel.groupby("team"):
            tg = tg.sort_values(["date", "game"]).reset_index(drop=True)
            gl = tg.game.tolist()
            for k, r in tg.iterrows():
                drop = [r.game] if leave == "one" else gl[max(k - 1, 0):k + 2]
                c = m.coef_without(drop)
                e100 = m.expected100(c, r.team, r.opponent, r.home)
                row = dict(season=s, team=t, game=r.game, date=r.date, k=k, opponent=r.opponent, home=r.home,
                           margin=r.margin, poss_game=r.poss_game, expected=e100 * r.poss_game / 100,
                           won=float(r.margin > 0))
                if k > 0:
                    # the previous game judged with these same ratings (which know its result but not this
                    # game's): "was it an upset, how far above expectation" without using this game at all
                    p = tg.iloc[k - 1]
                    row["prev_expected_here"] = m.expected100(c, p.team, p.opponent, p.home) * p.poss_game / 100
                out.append(row)
    df = pd.DataFrame(out)
    df["surprise"] = df.margin - df.expected
    sd = float(df.surprise.std())
    df["p_win"] = [_phi(e / sd) for e in df.expected]
    df["win_surprise"] = df.won - df.p_win
    return df.reset_index(drop=True), sd


# ------------------------------------------------------------------ states of the previous game

def add_states(df):
    """Previous-game state for each team-game (the first game of a team-season has none)."""
    df = df.sort_values(["season", "team", "date", "game"]).reset_index(drop=True)
    g = df.groupby(["season", "team"])
    df["prev_won"] = g.won.shift(1)
    df["prev_margin"] = g.margin.shift(1)
    if "prev_expected_here" in df:        # leave-one-out: judge the previous game without this game's result
        df["prev_expected"] = df.prev_expected_here
        df["prev_surprise"] = df.prev_margin - df.prev_expected
    else:
        df["prev_expected"] = g.expected.shift(1)
        df["prev_surprise"] = g.surprise.shift(1)
    df["prev_home"] = g.home.shift(1)
    df["rest_days"] = (df.date - g.date.shift(1)).dt.days
    # streak ending with the previous game: +n wins / -n losses in a row
    streak = []
    for _, d in g:
        cur = 0
        for w in d.won:
            streak.append(cur)
            cur = (cur + 1 if cur >= 0 else 1) if w == 1 else (cur - 1 if cur <= 0 else -1)
    df["streak"] = streak
    has = df.prev_won.notna()
    df = df[has].copy()
    df["prev_result"] = np.where(df.prev_won == 1, "after a win", "after a loss")
    fav = df.prev_expected > 0
    df["prev_type"] = np.select(
        [(df.prev_won == 1) & fav, (df.prev_won == 1) & ~fav, (df.prev_won == 0) & fav, (df.prev_won == 0) & ~fav],
        ["won as favourite", "won as underdog (upset win)", "lost as favourite (upset loss)", "lost as underdog"], "")
    pm = df.prev_margin
    df["prev_by"] = np.select([pm <= -15, pm <= -6, pm < 0, pm <= 5, pm <= 14],
                              ["lost by 15+", "lost by 6-14", "lost by 1-5", "won by 1-5", "won by 6-14"], "won by 15+")
    st = df.streak.clip(-3, 3)
    df["streak_state"] = st.map({3: "3+ wins in a row", 2: "2 wins in a row", 1: "1 win", -1: "1 loss",
                                 -2: "2 losses in a row", -3: "3+ losses in a row"})
    rd = df.rest_days
    df["rest"] = np.select([rd <= 1, rd <= 3, rd <= 7], ["0-1 days (back-to-back)", "2-3 days", "4-7 days"], "8+ days")
    df["location"] = np.select([(df.home < 0) & (df.prev_home < 0), df.home < 0, df.home > 0],
                               ["2nd+ road game in a row", "away", "home"], "neutral")
    return df.reset_index(drop=True)


def _cluster_se(x, cluster):
    """Standard error of a mean with clustering (team-seasons)."""
    x = np.asarray(x, float)
    dev = x - x.mean()
    sums = pd.Series(dev).groupby(np.asarray(cluster)).sum()
    return float(np.sqrt((sums ** 2).sum()) / len(x)) if len(x) > 1 else np.nan


STATE_ORDER = {
    "prev_result": ["after a win", "after a loss"],
    "prev_type": ["won as favourite", "won as underdog (upset win)", "lost as favourite (upset loss)", "lost as underdog"],
    "prev_by": ["won by 15+", "won by 6-14", "won by 1-5", "lost by 1-5", "lost by 6-14", "lost by 15+"],
    "streak_state": ["3+ wins in a row", "2 wins in a row", "1 win", "1 loss", "2 losses in a row", "3+ losses in a row"],
    "rest": ["0-1 days (back-to-back)", "2-3 days", "4-7 days", "8+ days"],
    "location": ["home", "away", "2nd+ road game in a row", "neutral"],
}
STATE_TITLE = {"prev_result": "Last game", "prev_type": "Last game vs expectation", "prev_by": "Last game's margin",
               "streak_state": "Streak", "rest": "Days since last game", "location": "Where"}


def state_table(df):
    rows = []
    cl = df.season + "|" + df.team
    for var, levels in STATE_ORDER.items():
        for lv in levels:
            m = df[var] == lv
            if m.sum() < 15:
                continue
            d = df[m]
            rows.append(dict(group=STATE_TITLE[var], state=lv, games=int(m.sum()), surprise=float(d.surprise.mean()),
                             se=_cluster_se(d.surprise, cl[m]), win_pct=100 * float(d.won.mean()),
                             expected_win_pct=100 * float(d.p_win.mean())))
    t = pd.DataFrame(rows)
    t["lo90"] = t.surprise - 1.645 * t.se
    t["hi90"] = t.surprise + 1.645 * t.se
    return t


def regression(df):
    """surprise ~ lost last game + last game's surprise (per 10 pts, capped at +-30) + 3+ game streaks +
    back-to-back + home/away; clustered (team-season) standard errors."""
    X = pd.DataFrame({
        "intercept": 1.0,
        "lost last game": (df.prev_won == 0).astype(float),
        "last game's surprise (per 10 pts)": df.prev_surprise.clip(-30, 30) / 10,
        "3+ game losing streak": (df.streak <= -3).astype(float),
        "3+ game winning streak": (df.streak >= 3).astype(float),
        "back-to-back": (df.rest_days <= 1).astype(float),
    })
    y = df.surprise.to_numpy(float)
    Xm = X.to_numpy(float)
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    beta = XtX_inv @ Xm.T @ y
    resid = y - Xm @ beta
    cl = (df.season + "|" + df.team).to_numpy()
    meat = np.zeros((Xm.shape[1], Xm.shape[1]))
    for c in np.unique(cl):
        m = cl == c
        s = Xm[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(np.unique(cl))
    adj = G / max(G - 1, 1) * (len(y) - 1) / max(len(y) - Xm.shape[1], 1)
    se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv) * adj)
    used = X.columns[(X != 0).sum() >= 15]          # leave out situations that (almost) never happen
    out = pd.DataFrame({"term": X.columns, "effect": beta, "se": se})
    out = out[out.term.isin(used)]
    out["lo90"] = out.effect - 1.645 * out.se
    out["hi90"] = out.effect + 1.645 * out.se
    out["z"] = out.effect / out.se
    return out[out.term != "intercept"].reset_index(drop=True)


def team_bounce_back(df, is_gnac=is_gnac_default, min_games=10):
    """Per team (all seasons): surprise after a loss minus after a win, pulled toward the league average by
    how much teams really differ. Returns (table, tau = spread of true team differences)."""
    rows = []
    for t, d in df[df.team.map(is_gnac)].groupby("team"):
        a, b = d[d.prev_won == 0].surprise, d[d.prev_won == 1].surprise
        if len(a) < min_games or len(b) < min_games:
            continue
        rows.append(dict(team=t, after_loss=a.mean(), after_win=b.mean(), raw=a.mean() - b.mean(),
                         se=float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))), losses=len(a), wins=len(b)))
    t = pd.DataFrame(rows)
    if t.empty:
        return t, np.nan
    w = 1 / t.se ** 2
    mu = float(np.sum(w * t.raw) / np.sum(w))
    tau2 = max(float(np.var(t.raw, ddof=1) - np.mean(t.se ** 2)), 0.0)
    if tau2 > 0:
        k = tau2 / (tau2 + t.se ** 2)
        t["shrunk"] = mu + k * (t.raw - mu)
        t["shrunk_se"] = np.sqrt(1 / (1 / tau2 + 1 / t.se ** 2))
    else:
        t["shrunk"] = mu
        t["shrunk_se"] = float(np.sqrt(1 / np.sum(w)))
    t["lo90"] = t.shrunk - 1.645 * t.shrunk_se
    t["hi90"] = t.shrunk + 1.645 * t.shrunk_se
    return t.sort_values("shrunk", ascending=False).reset_index(drop=True), float(np.sqrt(tau2))


# ------------------------------------------------------------------ form: autocorrelation and hidden Markov model

def lag_correlation(df):
    """Correlation of the previous game's surprise with this game's, pooled, with a standard error clustered
    by team-season (so streaky stretches within a season count once, not game by game)."""
    d = df.dropna(subset=["prev_surprise"])
    x = (d.prev_surprise - d.prev_surprise.mean()) / d.prev_surprise.std()
    y = (d.surprise - d.surprise.mean()) / d.surprise.std()
    r = float(np.mean(x * y) * len(d) / (len(d) - 1))
    e = (y - r * x).to_numpy()
    cl = (d.season + "|" + d.team).to_numpy()
    s = pd.Series(x.to_numpy() * e).groupby(cl).sum()
    se = float(np.sqrt((s ** 2).sum()) / np.sum(x.to_numpy() ** 2))
    return dict(r=r, se=se, n=len(d))


def _pad(seqs):
    T = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), T))
    M = np.zeros((len(seqs), T), bool)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
        M[i, :len(s)] = True
    return X, M


def _forward_backward(X, M, m, sd, stay):
    """All sequences at once (padded; padded steps carry no information). Returns gamma, xi-stay counts,
    total transitions and the log-likelihood."""
    S, T = X.shape
    A = np.array([[stay, 1 - stay], [1 - stay, stay]])
    e = np.exp(-0.5 * ((X[:, :, None] - m[None, None, :]) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) + 1e-300
    e = np.where(M[:, :, None], e, 1.0)
    al = np.zeros((S, T, 2))
    c = np.ones((S, T))
    al[:, 0] = 0.5 * e[:, 0]
    c[:, 0] = al[:, 0].sum(1)
    al[:, 0] /= c[:, 0, None]
    for t in range(1, T):
        al[:, t] = (al[:, t - 1] @ A) * e[:, t]
        c[:, t] = al[:, t].sum(1)
        al[:, t] /= c[:, t, None]
    be = np.ones((S, T, 2))
    for t in range(T - 2, -1, -1):
        be[:, t] = ((e[:, t + 1] * be[:, t + 1]) @ A.T) / c[:, t + 1, None]
    gam = al * be
    gam /= gam.sum(2, keepdims=True)
    ll = float(np.log(c[M]).sum())
    stay_n, trans_n = 0.0, 0.0
    for t in range(T - 1):
        valid = M[:, t] & M[:, t + 1]
        if not valid.any():
            continue
        xi = al[valid, t][:, :, None] * A[None] * (e[valid, t + 1] * be[valid, t + 1])[:, None, :] / c[valid, t + 1][:, None, None]
        xi /= xi.sum((1, 2), keepdims=True)
        stay_n += float((xi[:, 0, 0] + xi[:, 1, 1]).sum())
        trans_n += float(valid.sum())
    return gam, stay_n, trans_n, ll


def _hmm_fit(seqs, iters=200, tol=1e-6):
    """Two-state Gaussian HMM shared by all sequences: means m0 < m1, common sd, symmetric stay probability."""
    X, M = _pad(seqs)
    allx = X[M]
    m = np.array([np.percentile(allx, 30), np.percentile(allx, 70)])
    sd = float(allx.std())
    stay = 0.8
    prev = -np.inf
    ll = prev
    for _ in range(iters):
        gam, stay_n, trans_n, ll = _forward_backward(X, M, m, sd, stay)
        g = gam[M]
        x = X[M]
        m = (g * x[:, None]).sum(0) / g.sum(0)
        sd = float(np.sqrt((g * (x[:, None] - m[None, :]) ** 2).sum() / g.sum()))
        stay = float(np.clip(stay_n / max(trans_n, 1e-9), 0.5, 0.995))
        if ll - prev < tol:
            break
        prev = ll
    o = np.argsort(m)
    return dict(m=m[o], sd=sd, stay=stay, loglik=ll)


def _hmm_loglik(seqs, p):
    X, M = _pad(seqs)
    return _forward_backward(X, M, np.asarray(p["m"]), p["sd"], p["stay"])[3]


def form_test(surp, folds=5, seed=0):
    """Hidden 'hot/cold' states vs none: held-out log-likelihood per game (folds by team-season). Returns
    dict with the gain (positive = states predict better), the fitted states on all data, and per-fold gains."""
    seqs = [d.sort_values(["date", "game"]).surprise.to_numpy(float) for _, d in surp.groupby(["season", "team"])
            if len(d) >= 5]
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(seqs))
    gains, per_game, n_games = [], [], 0
    for f in range(folds):
        tr = [s for s, k in zip(seqs, fold) if k != f]
        te = [s for s, k in zip(seqs, fold) if k == f]
        if not tr or not te:
            continue
        p = _hmm_fit(tr)
        allx = np.concatenate(tr)
        mu, sd = allx.mean(), allx.std()
        xt = np.concatenate(te)
        ll0 = float(np.sum(-0.5 * ((xt - mu) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi))))
        gains.append(_hmm_loglik(te, p) - ll0)
        per_game.append(gains[-1] / len(xt))
        n_games += len(xt)
    full = _hmm_fit(seqs)
    se = float(np.std(per_game, ddof=1) / np.sqrt(len(per_game))) if len(per_game) > 1 else np.nan
    return dict(gain_per_game=float(np.sum(gains) / max(n_games, 1)), fold_gains=gains, se=se, states=full,
                gap=float(full["m"][1] - full["m"][0]), sequences=len(seqs))


# ------------------------------------------------------------------ calibration against no momentum

def run_stats(table, lam, is_gnac=is_gnac_default, hmm=True, hmm_folds=5, conference_only=True, leave="one"):
    surp, sd = surprises(table, lam, is_gnac=is_gnac, conference_only=conference_only, leave=leave)
    # measure each game against the team's own average surprise that season: ratings are pulled toward
    # average, so a team can run a little above (or below) expectation all season; that steady offset isn't
    # a response to results and would otherwise look like a "hot" or "cold" spell
    # With leave="one" the surprises are used as they are: ratings tuned to the data are already the best
    # guess from everything else, so nothing else known before the game predicts its surprise when there is no
    # momentum. (Centering within team-season would put this game's own result back into the comparison.)
    # With leave="neighbours", each game is measured against the team's own average surprise that season, since
    # those ratings are pulled toward average and a team can run steadily above (or below) them.
    surp["surprise_raw"] = surp.surprise
    centred = surp.surprise - surp.groupby(["season", "team"]).surprise.transform("mean")
    if leave != "one":
        surp["surprise"] = centred
    df = add_states(surp)
    teams, _ = team_bounce_back(df, is_gnac)
    out = dict(surp=surp, sd=sd, games=df, states=state_table(df), regression=regression(df), teams=teams,
               lag=lag_correlation(df))
    if hmm:
        # hot/cold spells are about swings around a team's own level, so the hidden Markov model always sees
        # surprises measured from the team-season average (and is calibrated against no-momentum runs)
        out["form"] = form_test(surp.assign(surprise=centred), folds=hmm_folds)
    return out


def _null_means(d, lam, is_gnac=is_gnac_default):
    """Expected margin of each game for the no-momentum simulations. Ratings fitted with a penalty are pulled
    toward average, so simulating from them would give teams less real spread than they have (and make the
    method's own rating errors look smaller than in the data). Instead: nearly unpenalized ratings, shrunk
    only by as much as their own noise, so their spread matches the spread the data supports."""
    m = SeasonModel(d, lam, is_gnac)
    c = m.coef_without([])
    pred_pen = np.array([m.expected100(c, r.team, r.opponent, r.home) for r in m.g.itertuples()])
    v = float(np.sum(m.w * (m.y - pred_pen) ** 2) / len(m.y))       # noise variance per unit of possessions
    sd100 = float(np.sqrt(v / np.mean(m.w)))
    mu = SeasonModel(d, 5.0, is_gnac)
    cu = mu.coef_without([])
    teams = list(mu.idx)
    r_u = np.array([mu.expected100(cu, t, teams[0], 0.0) for t in teams])   # rating vs the same reference team
    poss = d.groupby("team").poss_game.sum().reindex(teams).fillna(1.0).to_numpy()
    samp = v / poss
    r_new = r_u.copy()
    for grp in (mu.gn, ~mu.gn):
        if grp.sum() < 3:
            continue
        x = r_u[grp]
        tot = float(np.var(x, ddof=1))
        true = max(tot - float(np.mean(samp[grp])), 0.0)
        r_new[grp] = x.mean() + (x - x.mean()) * np.sqrt(true / tot) if tot > 0 else x.mean()
    rating = dict(zip(teams, r_new))
    pred = np.array([cu[mu.n] * r.home + rating[r.team] - rating[r.opponent] for r in mu.g.itertuples()])
    return sd100, pred


def null_tables(table, lam, n_sims=40, is_gnac=is_gnac_default, seed=0, log=print, hmm=True, conference_only=True,
                leave="one"):
    """Simulate every season again with the same schedule, home courts and possessions, margins drawn from
    the fitted team ratings plus game-to-game noise and NO momentum, and run the identical analysis on each.
    Whatever these produce is what the method finds by chance."""
    rng = np.random.default_rng(seed)
    base = []
    for s, d in table.groupby("season"):
        sd100, pred = _null_means(d, lam, is_gnac)
        m = SeasonModel(d, lam, is_gnac)
        base.append((m.g[["game", "team"]].assign(pred=pred), sd100))
    sims = []
    for b in range(n_sims):
        t = table.copy()
        new = {}
        for g, sd100 in base:
            draw = g.pred.to_numpy() + rng.normal(0, sd100, len(g))
            new.update({(gid, tm): v for gid, tm, v in zip(g.game, g.team, draw)})
        m100 = np.array([new[(gid, tm)] if (gid, tm) in new else -new[(gid, op)]
                         for gid, tm, op in zip(t.game, t.team, t.opponent)])
        t["margin100"] = m100
        t["margin"] = m100 * t.poss_game / 100
        sims.append(run_stats(t, lam, is_gnac, hmm=hmm, hmm_folds=3, conference_only=conference_only,
                              leave=leave))
        if (b + 1) % 10 == 0:
            log(f"    {b + 1}/{n_sims} no-momentum seasons done")
    return sims


def _p_two_sided(z):
    return float(2 * (1 - _phi(abs(z)))) if z == z and np.isfinite(z) else np.nan


def _div(a, b):
    return a / b if b and b == b and b > 0 else np.nan


def calibrate(obs, sims):
    """Observed minus what the no-momentum runs produce on average (the method's own bias). Uncertainty: the
    larger of the no-momentum runs' spread and the data's own spread (clustered by team-season), so the
    calibration can only make results more cautious."""
    out = {}
    reg = obs["regression"].set_index("term")
    nul = pd.concat([s["regression"].set_index("term").effect.rename(i) for i, s in enumerate(sims)], axis=1)
    r = pd.DataFrame({"observed": reg.effect, "chance": nul.mean(axis=1), "chance_sd": nul.std(axis=1), "data_se": reg.se})
    r["se"] = r[["chance_sd", "data_se"]].max(axis=1)
    r["effect"] = r.observed - r.chance
    r["lo90"] = r.effect - 1.645 * r.se
    r["hi90"] = r.effect + 1.645 * r.se
    r["p"] = [_p_two_sided(_div(e, s)) for e, s in zip(r.effect, r.se)]
    out["regression"] = r.reset_index()
    st = obs["states"].set_index(["group", "state"])
    ns = pd.concat([s["states"].set_index(["group", "state"]).surprise.rename(i) for i, s in enumerate(sims)], axis=1)
    ns = ns.reindex(st.index)
    st = st.rename(columns={"se": "data_se", "lo90": "raw_lo90", "hi90": "raw_hi90"})
    st = st.assign(chance=ns.mean(axis=1), chance_sd=ns.std(axis=1))
    st["se"] = st[["chance_sd", "data_se"]].max(axis=1)
    st["adjusted"] = st.surprise - st.chance
    st["lo90"] = st.adjusted - 1.645 * st.se
    st["hi90"] = st.adjusted + 1.645 * st.se
    st["p"] = [_p_two_sided(_div(e, s)) for e, s in zip(st.adjusted, st.se)]
    out["states"] = st.reset_index()
    lags = np.array([s["lag"]["r"] for s in sims])
    lse = max(float(lags.std()), obs["lag"]["se"])
    eff = float(obs["lag"]["r"] - lags.mean())
    out["lag"] = dict(observed=obs["lag"]["r"], chance=float(lags.mean()), chance_sd=float(lags.std()), se=lse,
                      effect=eff, lo90=eff - 1.645 * lse, hi90=eff + 1.645 * lse, p=_p_two_sided(_div(eff, lse)),
                      n=obs["lag"]["n"])
    tm = obs["teams"].set_index("team") if len(obs["teams"]) else pd.DataFrame()
    if len(tm):
        nt = pd.concat([s["teams"].set_index("team").raw.rename(i) for i, s in enumerate(sims) if len(s["teams"])], axis=1)
        nt = nt.reindex(tm.index)
        t = tm.assign(chance=nt.mean(axis=1).fillna(0.0), chance_sd=nt.std(axis=1))
        t["adjusted"] = t.raw - t.chance
        se = pd.concat([t.chance_sd, t.se], axis=1).max(axis=1)
        # pull toward the league average by how much teams genuinely differ beyond chance
        w = 1 / se ** 2
        mu = float(np.sum(w * t.adjusted) / np.sum(w))
        tau2 = max(float(np.var(t.adjusted, ddof=1) - np.mean(se ** 2)), 0.0)
        if tau2 > 0:
            t["shrunk"] = mu + tau2 / (tau2 + se ** 2) * (t.adjusted - mu)
            t["shrunk_se"] = np.sqrt(1 / (1 / tau2 + 1 / se ** 2))
        else:
            t["shrunk"] = mu
            t["shrunk_se"] = float(np.sqrt(1 / np.sum(w)))
        t["lo90"] = t.shrunk - 1.645 * t.shrunk_se
        t["hi90"] = t.shrunk + 1.645 * t.shrunk_se
        out["teams"] = t.sort_values("shrunk", ascending=False).reset_index()
        out["team_tau"] = float(np.sqrt(tau2))
    else:
        out["teams"], out["team_tau"] = pd.DataFrame(), np.nan
    if "form" in obs and all("form" in s for s in sims):
        g = np.array([s["form"]["gain_per_game"] for s in sims])
        fse = max(float(g.std()), obs["form"]["se"] if obs["form"]["se"] == obs["form"]["se"] else 0.0)
        eff = float(obs["form"]["gain_per_game"] - g.mean())
        out["form"] = dict(observed=obs["form"]["gain_per_game"], chance=float(g.mean()), chance_sd=float(g.std()),
                           se=fse, effect=eff, p=float(1 - _phi(eff / fse)) if fse > 0 else np.nan,
                           states=obs["form"]["states"], gap=obs["form"]["gap"], sequences=obs["form"]["sequences"])
    return out


# ------------------------------------------------------------------ everything

def momentum_analysis(table, is_gnac=is_gnac_default, lam=None, n_sims=40, hmm=True, log=print, seed=0,
                      conference_only=True, leave="one"):
    if lam is None:
        log("  choosing how much to trust each season's games for team ratings...")
        lam = choose_lambda(table, is_gnac=is_gnac)
    what = "each game" if leave == "one" else "each game and its neighbours"
    log(f"  expected margins (penalty {lam:g} possessions), leaving out {what}...")
    obs = run_stats(table, lam, is_gnac, hmm=hmm, conference_only=conference_only, leave=leave)
    log(f"  the same analysis on {n_sims} simulated seasons with no momentum (what chance alone produces)...")
    sims = null_tables(table, lam, n_sims, is_gnac, seed=seed, log=log, hmm=hmm, conference_only=conference_only,
                       leave=leave)
    cal = calibrate(obs, sims)
    return dict(lam=lam, game_sd=obs["sd"], games=obs["games"], all_games=obs["surp"], n_sims=n_sims,
                conference_only=conference_only, leave=leave, **cal)