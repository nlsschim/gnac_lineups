"""Player value from lineup segments: on/off splits and regularized adjusted plus-minus.

RAPM (offense/defense split)
----------------------------
Default ("plain") model: every player is pulled toward the league average. Extra columns:
`rapm_vs_team` = her rating minus her team's possession-weighted average (better or worse
than her teammates) and `team_net` = the team's own rating from a team-only model.

`--model team` (experimental) adds team columns so each player is pulled toward her own
team instead. In simulated seasons it was no more accurate than the plain model, and its 90%
ranges came out about 1.5x too narrow, so treat its ranges with caution.

Every segment gives two observations, one per team on offense:
    y = 100 * points / possessions        weight = possessions
    X = +1 for each of the 5 offensive players (offense columns)
        +1 for each of the 5 defensive players (defense columns)
        +1 home-court column when the home team is on offense, -1 when away
Ridge regression (intercept unpenalized) then gives, per 100 possessions vs. an average player:
    o_rapm  = offense coefficient                (points she adds to her team's scoring)
    d_rapm  = -defense coefficient               (points she takes off the opponent's scoring)
    rapm    = o_rapm + d_rapm
The ridge strength is chosen by cross-validation with whole games held out. The 90%
ranges are Bayesian posterior intervals (ridge = a normal prior centered on average),
which account for both noise and the pull toward zero.
"""

import numpy as np
import pandas as pd

SIDES = ("away", "home")


def _poss(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.44 * fta


def offense_rows(seg):
    """One row per segment per team on offense: off/def player keys, points, possessions."""
    seg = seg.copy()
    if "seg" not in seg.columns:
        # older segments.csv: rows were written as (away, home) pairs, one pair per segment
        seg["seg"] = np.arange(len(seg)) // 2
    seg = seg[seg.n_players == 5]
    key = ["game", "seg"]
    seg["poss"] = _poss(seg.fga, seg.oreb, seg.tov, seg.fta)
    other = seg[key + ["team", "lineup_key"]].rename(columns={"team": "opp_team", "lineup_key": "def_key"})
    m = seg.merge(other, on=key)
    m = m[m.team != m.opp_team]
    m = m[m.poss > 0]
    out = pd.DataFrame({
        "game": m.game, "team": m.team, "opponent": m.opp_team,
        "off": m.lineup_key.str.split(";"), "def": m.def_key.str.split(";"),
        "pts": m.pts_for, "poss": m.poss, "seconds": m.seconds,
        "home": np.where(m.side == "home", 1.0, -1.0) if "side" in m.columns else 0.0,
    })
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ on/off

def on_off(seg, display):
    """Team net rating with each player on vs off the floor, within the games she played."""
    seg = seg[seg.n_players == 5].copy()
    seg["poss"] = (_poss(seg.fga, seg.oreb, seg.tov, seg.fta) + _poss(seg.opp_fga, seg.opp_oreb, seg.opp_tov, seg.opp_fta)) / 2
    seg["players"] = seg.lineup_key.str.split(";")
    rows = []
    ex = seg.explode("players")
    for (team, pkey), on in ex.groupby(["team", "players"]):
        games = on.game.unique()
        team_rows = seg[(seg.team == team) & seg.game.isin(games)]
        off = team_rows[~team_rows.players.apply(lambda ps: pkey in ps)]

        def rate(d):
            p = d.poss.sum()
            return (100 * (d.pts_for.sum() - d.pts_against.sum()) / p) if p > 0 else np.nan

        rows.append(dict(
            player_key=pkey, player=display.get(pkey, pkey.split("|")[1]), team=team, games=len(games),
            minutes=round(on.seconds.sum() / 60, 1), on_poss=round(on.poss.sum(), 1),
            plus_minus=int(on.pts_for.sum() - on.pts_against.sum()),
            on_net=round(rate(on), 1), off_net=round(rate(off), 1), off_minutes=round(off.seconds.sum() / 60, 1),
        ))
    df = pd.DataFrame(rows)
    df["on_off"] = (df.on_net - df.off_net).round(1)
    return df


# ------------------------------------------------------------------ RAPM

def team_of(player_key):
    return player_key.split("|")[0]


class Design:
    """Columns: [player offense k][player defense k]([team offense m][team defense m])[home].

    teams=True adds team columns that are only lightly penalized, so each player is pulled
    toward her own team's level instead of toward the league average."""

    def __init__(self, rows, players=None, teams=False):
        self.players = players or sorted({p for col in ("off", "def") for ps in rows[col] for p in ps})
        idx = {p: i for i, p in enumerate(self.players)}
        k = len(self.players)
        self.team_names = sorted({team_of(p) for p in self.players}) if teams else []
        tidx = {t: i for i, t in enumerate(self.team_names)}
        m = len(self.team_names)
        n = len(rows)
        X = np.zeros((n, 2 * k + 2 * m + 1))
        for r, (o, d) in enumerate(zip(rows["off"], rows["def"])):
            for p in o:
                X[r, idx[p]] = 1.0
            for p in d:
                X[r, k + idx[p]] = 1.0
            if teams:
                X[r, 2 * k + tidx[team_of(o[0])]] = 1.0
                X[r, 2 * k + m + tidx[team_of(d[0])]] = 1.0
        X[:, -1] = rows["home"].to_numpy(dtype=float) if np.ndim(rows["home"]) else 0.0
        self.X, self.k, self.m = X, k, m
        self.y = (100 * rows.pts / rows.poss).to_numpy()
        self.w = rows.poss.to_numpy()

    def penalty(self, lam, team_lam=100.0):
        """Players get lam, teams get team_lam, home court is (almost) unpenalized."""
        return np.concatenate([np.full(2 * self.k, lam), np.full(2 * self.m, team_lam), [1e-3]])


def ridge(X, y, w, lam):
    """Weighted ridge with an unpenalized intercept; lam is a scalar or one value per column."""
    sw = w.sum()
    xm = (w[:, None] * X).sum(0) / sw
    ym = (w * y).sum() / sw
    Xc, yc = X - xm, y - ym
    pen = np.diag(np.broadcast_to(np.asarray(lam, dtype=float), (X.shape[1],)))
    A = Xc.T @ (w[:, None] * Xc) + pen
    b = np.linalg.solve(A, Xc.T @ (w * yc))
    return ym - xm @ b, b


TEAM_GRID = (100, 1000, 10000, 100000)


def choose_lambda(rows, grid=(250, 500, 1000, 2000, 4000, 8000, 16000), folds=5, seed=0,
                  teams=True, team_lam=None, team_grid=TEAM_GRID, prior=None):
    """Pick ridge strengths by possession-weighted error on held-out games.
    With teams=True both the player strength and the team strength are chosen (a very large
    team strength switches the team columns off, i.e. falls back to the plain model).
    Returns (player_lam, errors_by_player_lam) and, for teams, sets choose_lambda.team_lam."""
    rng = np.random.default_rng(seed)
    games = rows.game.unique()
    fold_of = dict(zip(games, rng.permutation(len(games)) % folds))
    f = rows.game.map(fold_of).to_numpy()
    D = Design(rows, teams=teams)
    y = D.y - D.X @ prior_vector(D, prior) if prior else D.y
    tgrid = [team_lam] if (team_lam is not None or not teams) else list(team_grid)
    errs = {}
    for tl in tgrid:
        for lam in grid:
            pen = D.penalty(lam, tl if tl is not None else 0.0)
            se = 0.0
            for k in range(folds):
                tr, te = f != k, f == k
                if te.sum() == 0:
                    continue
                a, b = ridge(D.X[tr], y[tr], D.w[tr], pen)
                se += (D.w[te] * (y[te] - (a + D.X[te] @ b)) ** 2).sum()
            errs[(lam, tl)] = se / D.w.sum()
    best_lam, best_tl = min(errs, key=errs.get)
    choose_lambda.team_lam = best_tl
    by_lam = {lam: e for (lam, tl), e in errs.items() if tl == best_tl}
    return best_lam, by_lam


def prior_vector(D, prior):
    """Coefficient vector for a prior {player_key: (o_prior, d_prior)}: offense columns get o_prior,
    defense columns get -d_prior (a negative defense coefficient is good defense)."""
    pv = np.zeros(D.X.shape[1])
    for i, pk in enumerate(D.players):
        o, d = prior.get(pk, (0.0, 0.0))
        pv[i], pv[D.k + i] = o, -d
    return pv


OFF_STATS = ["pts", "fga", "fg3a", "fta", "ast", "tov", "oreb"]
DEF_STATS = ["dreb", "stl", "blk", "pf"]


def player_rates(box, rows, shrink_poss=200.0):
    """Per-100-possession rates for each player while on the floor, shrunk toward the league rate
    with `shrink_poss` possessions of average play (so tiny samples don't produce wild rates).
    Offensive stats are per 100 team offensive possessions, defensive stats per 100 defensive."""
    games = set(rows.game)
    box = box[box.game.isin(games)]
    off_poss, def_poss = {}, {}
    for o, d, p in zip(rows["off"], rows["def"], rows.poss):
        for pl in o:
            off_poss[pl] = off_poss.get(pl, 0.0) + p
        for pl in d:
            def_poss[pl] = def_poss.get(pl, 0.0) + p
    tot = box.groupby("player_key")[OFF_STATS + DEF_STATS].sum()
    keys = sorted(set(off_poss) | set(def_poss))
    tot = tot.reindex(keys).fillna(0.0)
    op = pd.Series(off_poss).reindex(keys).fillna(0.0)
    dp = pd.Series(def_poss).reindex(keys).fillna(0.0)
    out = pd.DataFrame(index=keys)
    for s in OFF_STATS:
        lg = tot[s].sum() / max(op.sum(), 1)
        out[s] = 100 * (tot[s] + lg * shrink_poss) / (op + shrink_poss)
    for s in DEF_STATS:
        lg = tot[s].sum() / max(dp.sum(), 1)
        out[s] = 100 * (tot[s] + lg * shrink_poss) / (dp + shrink_poss)
    out["off_poss"], out["def_poss"] = op, dp
    out.index.name = "player_key"
    return out


def _wls(X, y, w, ridge_lam=1.0):
    """Weighted least squares on standardized features with a tiny ridge; returns a predict fn."""
    mu, sd = np.average(X, axis=0, weights=w), X.std(0) + 1e-9
    Z = (X - mu) / sd
    a0, b = ridge(Z, y, w, ridge_lam)
    return lambda Xn: a0 + ((Xn - mu) / sd) @ b, b / sd


def box_prior(fit, rates, folds=5, min_poss=300, seed=0):
    """Learn box stats -> RAPM (offense from offensive rates, defense from defensive rates) and
    predict each player's prior from her own stats. Cross-fitted over players: a player's own
    RAPM never helps set her own prior. Returns DataFrame player_key, o_prior, d_prior and the
    full-data coefficients (for reporting)."""
    df = fit.set_index("player_key")[["o_rapm", "d_rapm", "possessions"]].join(rates, how="inner")
    train_ok = (df.possessions >= min_poss).to_numpy()
    if train_ok.sum() < 15:
        # too few players with enough possessions to learn the stat weights (e.g. a partly built
        # season): no prior, i.e. plain RAPM
        pr = pd.DataFrame({"player_key": df.index, "o_prior": 0.0, "d_prior": 0.0, "box_prior": 0.0})
        return pr, {s: 0.0 for s in OFF_STATS + DEF_STATS}
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(df)) % folds
    Xo, Xd = df[OFF_STATS].to_numpy(), df[DEF_STATS].to_numpy()
    w = df.possessions.to_numpy()
    o_pr, d_pr = np.zeros(len(df)), np.zeros(len(df))
    for k in range(folds):
        tr = (fold != k) & train_ok
        te = fold == k
        if tr.sum() < 10:
            continue
        fo, _ = _wls(Xo[tr], df.o_rapm.to_numpy()[tr], w[tr])
        fd, _ = _wls(Xd[tr], df.d_rapm.to_numpy()[tr], w[tr])
        o_pr[te], d_pr[te] = fo(Xo[te]), fd(Xd[te])
    # center: an average player's prior is 0 (possession-weighted)
    o_pr -= np.average(o_pr, weights=w)
    d_pr -= np.average(d_pr, weights=w)
    _, co = _wls(Xo[train_ok], df.o_rapm.to_numpy()[train_ok], w[train_ok])
    _, cd = _wls(Xd[train_ok], df.d_rapm.to_numpy()[train_ok], w[train_ok])
    coefs = dict(zip(OFF_STATS, co)) | dict(zip(DEF_STATS, cd))
    pr = pd.DataFrame({"player_key": df.index, "o_prior": o_pr, "d_prior": d_pr})
    pr["box_prior"] = pr.o_prior + pr.d_prior
    return pr, coefs


def rapm_with_box_prior(rows, box, display=None, lam=None, log=print, teams=False, team_lam=None):
    """Two stages: plain RAPM -> learn box-score prior -> RAPM shrunk toward that prior."""
    display = display or {}
    first, info1 = rapm(rows, display, lam=lam, log=lambda *a: None, teams=teams, team_lam=team_lam)
    rates = player_rates(box, rows)
    pr, coefs = box_prior(first, rates)
    prior = {k: (o, d) for k, o, d in zip(pr.player_key, pr.o_prior, pr.d_prior)}
    res, info = rapm(rows, display, lam=lam, log=log, teams=teams, team_lam=team_lam, prior=prior)
    res = res.merge(pr, on="player_key", how="left")
    info["box_coefs"] = coefs
    return res, info


def rapm(rows, display, lam=None, log=print, teams=True, team_lam=None, prior=None, home_prior=None):
    """Fit RAPM. With teams=True (default) each player is rated relative to her team:

      o_rel, d_rel, rapm_rel   how much better/worse she is than her teammates (per 100)
      team_net                 the team's own rating with its usual players on the floor
      o_rapm, d_rapm, rapm     overall value = her relative rating + an even 1/5 share of the team's
    """
    if lam is None:
        lam, errs = choose_lambda(rows, teams=teams, team_lam=team_lam, prior=prior)
        if teams:
            team_lam = choose_lambda.team_lam
        log("  ridge strength chosen by held-out games: " + ", ".join(
            f"{k}{'*' if k == lam else ''}={v:.0f}" for k, v in errs.items())
            + (f"; team strength {team_lam:g}" + (" (team columns effectively off)" if team_lam >= 1e5 else "")
               if teams else ""))
    if teams and team_lam is None:
        team_lam = 1000.0
    D = Design(rows, teams=teams)
    pen = D.penalty(lam, team_lam if teams else 0.0)
    pv = prior_vector(D, prior) if prior else np.zeros(D.X.shape[1])
    if home_prior is not None:
        # (value, strength): start home court at a known value (e.g. from past seasons) instead of
        # estimating it from scratch - matters early in a season, when a few games give a wild estimate
        pv[-1], pen[-1] = home_prior
    a, b = ridge(D.X, D.y - D.X @ pv, D.w, pen)   # shrink toward the prior instead of toward 0
    b = b + pv
    k, m = D.k, D.m
    tidx = {t: i for i, t in enumerate(D.team_names)}

    # posterior covariance: ridge = Bayesian regression with normal priors, so
    # s2 * (X'WX + P)^-1 covers both noise and the pull toward the prior
    sw = D.w.sum()
    xm = (D.w[:, None] * D.X).sum(0) / sw
    Xc = D.X - xm
    XtWX = Xc.T @ (D.w[:, None] * Xc)
    Ainv = np.linalg.inv(XtWX + np.diag(pen))
    resid = D.y - (a + D.X @ b)
    df = np.trace(Ainv @ XtWX)  # residuals and df are unchanged by shifting the prior
    s2 = (D.w * resid ** 2).sum() / max(len(D.y) - df, 1)
    cov = s2 * Ainv

    rows_out = []
    for i, pk in enumerate(D.players):
        o_rel, d_rel = b[i], -b[k + i]
        c_rel = np.zeros(len(b)); c_rel[i], c_rel[k + i] = 1, -1
        c_abs = c_rel.copy()
        if teams:
            t = tidx[team_of(pk)]
            o_t, d_t = b[2 * k + t], -b[2 * k + m + t]
            c_abs[2 * k + t], c_abs[2 * k + m + t] = 0.2, -0.2
        else:
            o_t = d_t = 0.0
        rows_out.append(dict(
            player_key=pk, o_rel=o_rel, d_rel=d_rel, rapm_rel=o_rel + d_rel,
            team_net=o_t + d_t,
            o_rapm=o_rel + o_t / 5, d_rapm=d_rel + d_t / 5, rapm=o_rel + d_rel + (o_t + d_t) / 5,
            rapm_se=float(np.sqrt(c_abs @ cov @ c_abs)), rel_se=float(np.sqrt(c_rel @ cov @ c_rel))))
    res = pd.DataFrame(rows_out)
    res["rapm_lo90"] = res.rapm - 1.645 * res.rapm_se
    res["rapm_hi90"] = res.rapm + 1.645 * res.rapm_se
    res["rel_lo90"] = res.rapm_rel - 1.645 * res.rel_se
    res["rel_hi90"] = res.rapm_rel + 1.645 * res.rel_se
    if not teams:
        res = res.drop(columns=["o_rel", "d_rel", "rapm_rel", "team_net", "rel_se", "rel_lo90", "rel_hi90"])
    home_adv = b[-1]

    # exposure
    poss = {}
    for o, d, p in zip(rows["off"], rows["def"], rows.poss):
        for pl in list(o) + list(d):
            poss[pl] = poss.get(pl, 0) + p
    res["team"] = res.player_key.map(team_of)
    res["player"] = res.player_key.map(lambda x: display.get(x, x.split("|")[1]))
    res["possessions"] = res.player_key.map(poss).round(0)
    num = [c for c in res.columns if c not in ("player_key", "team", "player", "possessions")]
    res[num] = res[num].round(1)
    raw = {pk: (float(b[i]), float(-b[k + i])) for i, pk in enumerate(D.players)}
    info = dict(lam=lam, team_lam=team_lam if teams else None, intercept=round(a, 1), intercept_raw=float(a),
                coef_raw=raw, home_raw=float(home_adv),
                home_adv=round(home_adv, 1), model="team" if teams else "plain")
    if teams:
        info["teams"] = {t: round(b[2 * k + i] - b[2 * k + m + i], 1) for t, i in tidx.items()}
    return res, info


def team_rows(rows):
    """Offense rows with players replaced by team names (for team-only ratings)."""
    t = rows.copy()
    t["off"] = [[f"{x}|TEAM|x"] for x in rows.team]
    t["def"] = [[f"{x}|TEAM|x"] for x in rows.opponent]
    return t


def team_ratings(rows, lam=200.0):
    """Team net rating per 100 possessions vs. average (team offense + defense), home-court adjusted."""
    T = Design(team_rows(rows))
    _, b = ridge(T.X, T.y, T.w, T.penalty(lam))
    k = T.k
    return {team_of(p): round(float(b[i] - b[k + i]), 1) for i, p in enumerate(T.players)}


def player_table(seg, display, lam=None, log=print, model="plain", box=None, **_):
    rows = offense_rows(seg)
    log(f"  {len(rows)} offensive stints, {rows.game.nunique()} games, {rows.poss.sum():.0f} possessions")
    if box is not None:
        r, info = rapm_with_box_prior(rows, box, display, lam=lam, log=log, teams=(model == "team"))
        for c in ("o_prior", "d_prior", "box_prior"):
            r[c] = r[c].round(1)
    else:
        r, info = rapm(rows, display, lam=lam, log=log, teams=(model == "team"))
    if model != "team":
        # simple, well-calibrated "vs own teammates": rating minus her team's possession-weighted average
        tavg = r.groupby("team").apply(lambda d: np.average(d.rapm, weights=d.possessions), include_groups=False)
        r["rapm_vs_team"] = (r.rapm - r.team.map(tavg)).round(1)
        info["teams"] = team_ratings(rows)
        r["team_net"] = r.team.map(info["teams"])
    oo = on_off(seg, display)
    out = r.merge(oo.drop(columns=["player", "team"]), on="player_key", how="left")
    cols = ["player", "team", "games", "minutes", "possessions", "rapm", "o_rapm", "d_rapm",
            "rapm_lo90", "rapm_hi90", "rapm_se", "rapm_vs_team", "rapm_rel", "o_rel", "d_rel", "rel_lo90", "rel_hi90",
            "rel_se", "team_net", "box_prior", "o_prior", "d_prior", "plus_minus", "on_net", "off_net", "on_off", "off_minutes", "player_key"]
    out = out[[c for c in cols if c in out.columns]].sort_values("rapm", ascending=False).reset_index(drop=True)
    return out, info
