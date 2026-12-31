"""Team-wide analysis across seasons, adjusted for opponents.

For each stat (offensive rating, shooting, turnovers, rebounding, fouling, shot mix, pace) one model is fit
to every game of every built season:

    stat for team A's offense vs team B's defense in season s
        = league level (season s) + home edge
          + A's offense effect     (A's program level + A's deviation this season)
          + B's defense effect     (B's program level + B's deviation this season)
          + noise (smaller for games with more possessions)

The defense effect is what the question "how much does this defense change what opponents do, relative to
what those opponents usually do?" asks for: e.g. a defensive effect of -6 on offensive rating means
opponents score 6 fewer points per 100 possessions against this team than they do on average.

History enters through the program level: a team-season is pulled toward its program's long-run level,
with the strength of the pull estimated from the data (how much teams vary between programs vs from year to
year). Early in a season, before many games, the estimate leans on the program's history; as games
accumulate it moves to this season's evidence. Spreads (variance components) are fit by REML.

Non-conference opponents (in a season built with --all-games) get their own effects plus a shared
non-GNAC level. A season with no GNAC-vs-GNAC games yet shares the previous season's league level.

Pace is a property of the game, not of one side, so it has one tempo effect per team.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import canonical_team


def is_gnac_default(team):
    return canonical_team(team) is not None


# column, label, weight, kind ('side' = offense/defense effects, 'shared' = one effect per team for both),
# sign for "better" on offense (+1 higher is better, -1 lower is better, 0 neither)
STATS = [
    ("off_rtg", "Offensive rating (pts/100)", "poss", "side", +1),
    ("exec_efg", "eFG%", "poss", "side", +1),
    ("exec_tov_pct", "Turnover %", "poss", "side", -1),
    ("oreb_pct", "Off. rebound %", "poss", "side", +1),
    ("ft_rate", "FTA per 100 FGA", "poss", "side", +1),
    ("fouls100", "Fouls by the defense per 100 poss", "poss", "side", +1),
    ("three_rate_n", "3PA share of shots %", "poss_n", "side", 0),
    ("rim_rate_n", "Rim share of shots %", "poss_n", "side", 0),
    ("mid_rate_n", "Midrange share of shots %", "poss_n", "side", 0),
    ("pace_n", "Pace (poss/40, close games)", "poss_n", "shared", 0),
]
LABEL = {c: lab for c, lab, *_ in STATS}
FACTORS = ["exec_efg", "exec_tov_pct", "oreb_pct", "ft_rate"]
FACTOR_NAME = {"exec_efg": "shooting", "exec_tov_pct": "turnovers", "oreb_pct": "rebounding", "ft_rate": "fouling"}


# ------------------------------------------------------------------ data

def load_team_games(root, seasons=None, log=print):
    """One row per team per game (that team on offense) for every built season, plus off_rtg and the
    defense's fouls per 100 possessions."""
    from .teamgames import build_teamgames
    root = Path(root)
    tg = build_teamgames(root, seasons, talent=False, log=log)
    if tg.empty:
        return tg
    tg["off_rtg"] = 100 * tg.pts / tg.poss.where(tg.poss > 0)
    fouls = []
    for s in tg.season.unique():
        p = root / s / "player_box.csv"
        if p.exists():
            b = pd.read_csv(p, usecols=["game", "team", "pf"])
            fouls.append(b.groupby(["game", "team"]).pf.sum().rename("pf_team").reset_index())
    if fouls:
        f = pd.concat(fouls)
        # fouls committed by the defense = the opponent's fouls in that game
        tg = tg.merge(f.rename(columns={"team": "opponent", "pf_team": "def_pf"}), on=["game", "opponent"], how="left")
        tg["fouls100"] = 100 * tg.def_pf / tg.poss.where(tg.poss > 0)
    return tg


# ------------------------------------------------------------------ REML mixed model (Henderson equations)

class _Design:
    def __init__(self, X, Z, groups, y, w):
        self.X, self.Z, self.groups, self.y, self.w = X, Z, np.asarray(groups), y, w

    def solve(self, log_par):
        """log_par = log of [sigma, tau_group_0, tau_group_1, ...]. Returns (-2 REML loglik, beta, u, Cinv)."""
        sig2 = np.exp(2 * log_par[0])
        tau2 = np.exp(2 * np.asarray(log_par[1:]))[self.groups]
        X, Z, y, w = self.X, self.Z, self.y, self.w
        Rinv = w / sig2
        XtR = X.T * Rinv
        ZtR = Z.T * Rinv
        C = np.block([[XtR @ X, XtR @ Z], [ZtR @ X, ZtR @ Z + np.diag(1 / tau2)]])
        rhs = np.concatenate([XtR @ y, ZtR @ y])
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12, None, None, None
        sol = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        p = X.shape[1]
        beta, u = sol[:p], sol[p:]
        resid = y - X @ beta - Z @ u
        logdetR = np.sum(np.log(sig2 / w))
        m2ll = logdetR + np.sum(np.log(tau2)) + 2 * np.sum(np.log(np.diag(L))) + np.sum(Rinv * resid * y)
        return m2ll, beta, u, (L, p)

    def fit(self, start):
        f = lambda par: self.solve(par)[0]  # noqa: E731
        r = minimize(f, start, method="L-BFGS-B", bounds=[(-6, 8)] * len(start))
        m2ll, beta, u, (L, p) = self.solve(r.x)
        Linv = np.linalg.inv(L)
        Cinv = Linv.T @ Linv
        return r.x, beta, u, Cinv, m2ll


def fit_stat(tg, stat, weight="poss", kind="side", is_gnac=is_gnac_default, program_of=None):
    """Fit one stat. Returns (effects per team-season, game-level table with expected values, info).

    program_of(season, team) -> label groups a team's seasons into long-run levels (default: one per team).
    E.g. split a team at a coaching change to give each era its own level; info["programs"] then holds
    each level with its standard error."""
    prog_of = program_of or (lambda s, t: t)
    d = tg[[c for c in ("season", "game", "date", "team", "opponent", "home", "tournament", stat, weight) if c in tg]].copy()
    d = d.dropna(subset=[stat, weight])
    d = d[d[weight] > 0].reset_index(drop=True)
    if kind == "shared":
        # one row per game: both teams' tempo effects add up
        d = d.sort_values(["game", "team"]).groupby("game", as_index=False).agg(
            season=("season", "first"), team=("team", "first"), opponent=("team", "last"),
            y=(stat, "mean"), w=(weight, "mean"))
        d["home_sign"] = 0.0
    else:
        d = d.rename(columns={stat: "y", weight: "w"})
        hs = np.where(d.home.astype(bool), 1.0, -1.0) if "home" in d else np.zeros(len(d))
        if "tournament" in d:
            hs = np.where(d.tournament.fillna(False).astype(bool), 0.0, hs)
        d["home_sign"] = hs
    seasons = sorted(d.season.unique())
    gn_t = d.team.map(is_gnac).to_numpy()
    gn_o = d.opponent.map(is_gnac).to_numpy()
    # league level per season; a season with no GNAC-vs-GNAC games shares the previous season's level
    conf_seasons = sorted(set(d.season[gn_t & gn_o]))
    lvl = {}
    for s in seasons:
        prior = [c for c in conf_seasons if c <= s]
        lvl[s] = prior[-1] if prior else (conf_seasons[0] if conf_seasons else s)
    lvl_cols = sorted(set(lvl.values()))
    n = len(d)
    Xcols = [f"level_{s}" for s in lvl_cols]
    X = np.zeros((n, len(lvl_cols)))
    for j, s in enumerate(lvl_cols):
        X[:, j] = (d.season.map(lvl) == s).to_numpy(float)
    has_home = kind == "side" and np.any(d.home_sign != 0)
    if has_home:
        X = np.column_stack([X, d.home_sign.to_numpy(float)])
        Xcols.append("home")
    non = ~(gn_t & gn_o)
    if kind == "side" and non.any():
        X = np.column_stack([X, (~gn_t).astype(float), (~gn_o).astype(float)])
        Xcols += ["nongnac_off", "nongnac_def"]
    elif kind == "shared" and non.any():
        X = np.column_stack([X, (~gn_t).astype(float) + (~gn_o).astype(float)])
        Xcols += ["nongnac_tempo"]
    # random effects: program and team-season, for offense and defense (or tempo)
    ts = sorted(set(zip(d.season, d.team)) | set(zip(d.season, d.opponent)))
    teams = sorted({prog_of(s, t) for s, t in ts})
    sides = ["off", "def"] if kind == "side" else ["tempo"]
    cols, groups = [], []
    for k, side in enumerate(sides):
        cols += [(side, "prog", t) for t in teams]
        groups += [2 * k] * len(teams)
        cols += [(side, "season", st) for st in ts]
        groups += [2 * k + 1] * len(ts)
    ci = {c: i for i, c in enumerate(cols)}
    Z = np.zeros((n, len(cols)))
    r = np.arange(n)
    if kind == "side":
        Z[r, [ci[("off", "prog", prog_of(s, t))] for s, t in zip(d.season, d.team)]] = 1
        Z[r, [ci[("off", "season", (s, t))] for s, t in zip(d.season, d.team)]] = 1
        Z[r, [ci[("def", "prog", prog_of(s, t))] for s, t in zip(d.season, d.opponent)]] = 1
        Z[r, [ci[("def", "season", (s, t))] for s, t in zip(d.season, d.opponent)]] = 1
    else:
        for col in ("team", "opponent"):
            Z[r, [ci[("tempo", "prog", prog_of(s, t))] for s, t in zip(d.season, d[col])]] += 1
            Z[r, [ci[("tempo", "season", (s, t))] for s, t in zip(d.season, d[col])]] += 1
    # drop fixed columns that add nothing (e.g. with only GNAC-vs-non-GNAC games, the two non-GNAC levels
    # and the league level are collinear)
    keep = []
    for j in range(X.shape[1]):
        trial = X[:, keep + [j]]
        if np.linalg.matrix_rank(trial) == len(keep) + 1:
            keep.append(j)
    X = X[:, keep]
    Xcols = [Xcols[j] for j in keep]
    y = d.y.to_numpy(float)
    w = d.w.to_numpy(float)
    des = _Design(X, Z, groups, y, w)
    sd0 = np.log(np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w) * np.mean(w)))
    start = np.r_[sd0, np.log(np.std(y) / 2 + 1e-6) * np.ones(2 * len(sides))]
    par, beta, u, Cinv, m2ll = des.fit(start)
    p = X.shape[1]
    b = dict(zip(Xcols, beta))
    # team-season totals: program + season deviation (+ non-GNAC level for opponents outside the GNAC)
    rows = []
    for (s, t) in ts:
        out = dict(season=s, team=t, gnac=bool(is_gnac(t)))
        for side in sides:
            Lv = np.zeros(p + len(cols))
            Lv[p + ci[(side, "prog", prog_of(s, t))]] = 1
            Lv[p + ci[(side, "season", (s, t))]] = 1
            grp = {"off": "nongnac_off", "def": "nongnac_def", "tempo": "nongnac_tempo"}[side]
            if not is_gnac(t) and grp in Xcols:
                Lv[Xcols.index(grp)] = 1
            est = float(Lv @ np.r_[beta, u])
            se = float(np.sqrt(max(Lv @ Cinv @ Lv, 0)))
            out[f"{side}"] = est
            out[f"{side}_se"] = se
            out[f"{side}_prog"] = float(u[ci[(side, "prog", prog_of(s, t))]])
        rows.append(out)
    eff = pd.DataFrame(rows)
    # games per team-season
    gp = pd.concat([d[["season", "game", "team"]], d[["season", "game", "opponent"]].rename(columns={"opponent": "team"})])
    eff["games"] = eff.set_index(["season", "team"]).index.map(gp.drop_duplicates().groupby(["season", "team"]).size()).fillna(0).astype(int)
    # long-run levels (programs, or eras when split), with standard errors
    prows = []
    for side in sides:
        for t in teams:
            i = p + ci[(side, "prog", t)]
            prows.append(dict(program=t, side=side, est=float(u[i - p]), se=float(np.sqrt(max(Cinv[i, i], 0)))))
    tau = np.exp(par[1:])
    info = dict(programs=pd.DataFrame(prows), stat=stat, kind=kind, sigma=float(np.exp(par[0])), m2ll=float(m2ll),
                levels={s: float(b[f"level_{lvl[s]}"]) for s in seasons}, home=float(b.get("home", 0.0)),
                nongnac={k: float(v) for k, v in b.items() if k.startswith("nongnac")})
    for k, side in enumerate(sides):
        info[f"tau_{side}_prog"], info[f"tau_{side}_season"] = float(tau[2 * k]), float(tau[2 * k + 1])
        tot = tau[2 * k] ** 2 + tau[2 * k + 1] ** 2
        info[f"{side}_program_share"] = float(tau[2 * k] ** 2 / tot) if tot > 0 else np.nan
    # game level: what this offense usually does (level + home + its offense effect) vs what happened,
    # so (actual - expected) is what the defense (plus noise) did to it
    if kind == "side":
        e = eff.set_index(["season", "team"])
        g = d.copy()
        g["level"] = g.season.map(info["levels"])
        g["off_usual"] = [e.off.get((s, t), 0.0) for s, t in zip(g.season, g.team)]
        g["expected"] = g.level + info["home"] * g.home_sign + g.off_usual
        g["vs_usual"] = g.y - g.expected
        g["def_effect"] = [e["def"].get((s, t), 0.0) for s, t in zip(g.season, g.opponent)]
        games = g.rename(columns={"y": stat, "w": weight})
    else:
        games = d
    return eff, games, info


def fit_all_stats(tg, stats=STATS, is_gnac=is_gnac_default, log=print):
    effects, games, infos = [], {}, {}
    for c, label, wcol, kind, _ in stats:
        if c not in tg or tg[c].notna().sum() < 50:
            log(f"  skipping {label}: not enough data")
            continue
        wc = wcol if wcol in tg else "poss"
        eff, g, info = fit_stat(tg, c, wc, kind, is_gnac)
        effects.append(eff.assign(stat=c))
        games[c], infos[c] = g, info
        sides = ["off", "def"] if kind == "side" else ["tempo"]
        log(f"  {label}: " + ", ".join(
            f"{s} spread program {info[f'tau_{s}_prog']:.2f} / season {info[f'tau_{s}_season']:.2f} "
            f"({100 * info[f'{s}_program_share']:.0f}% lasting)" for s in sides))
    return pd.concat(effects, ignore_index=True), games, infos


# ------------------------------------------------------------------ defense breakdown

def factor_weights(tg):
    """Points per 100 of offensive rating per +1 of each four-factor stat (game-level regression, all seasons)."""
    d = tg.dropna(subset=["off_rtg"] + FACTORS)
    d = d[d.poss > 0]
    X = np.column_stack([np.ones(len(d))] + [d[f].to_numpy(float) for f in FACTORS])
    w = d.poss.to_numpy(float)
    b = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * d.off_rtg.to_numpy(float)))
    pred = X @ b
    r2 = 1 - np.average((d.off_rtg - pred) ** 2, weights=w) / np.average((d.off_rtg - np.average(d.off_rtg, weights=w)) ** 2, weights=w)
    return dict(zip(FACTORS, b[1:])), float(r2)


def defense_breakdown(effects, weights, season):
    """For each team in `season`: its defense effect on opponents' offensive rating, and how much of it comes
    from shooting, turnovers, rebounding and fouling (each factor's defense effect x its points weight)."""
    e = effects[(effects.season == season)]
    piv = e.pivot_table(index="team", columns="stat", values="def")
    se = e.pivot_table(index="team", columns="stat", values="def_se")
    out = pd.DataFrame(index=piv.index)
    out["def_rtg_effect"] = piv.get("off_rtg")
    out["def_rtg_se"] = se.get("off_rtg")
    for f in FACTORS:
        if f in piv:
            out[FACTOR_NAME[f]] = piv[f] * weights[f]
    parts = [FACTOR_NAME[f] for f in FACTORS if FACTOR_NAME[f] in out]
    out["factors_total"] = out[parts].sum(axis=1)
    for c in ("three_rate_n", "rim_rate_n", "mid_rate_n", "fouls100", "exec_efg", "exec_tov_pct", "oreb_pct", "ft_rate"):
        if c in piv:
            out[f"allowed_{c}"] = piv[c]
    out["gnac"] = out.index.map(lambda t: bool(e[e.team == t].gnac.iloc[0]))
    out["games"] = e[e.stat == "off_rtg"].set_index("team").games.reindex(out.index)
    return out.sort_values("def_rtg_effect").reset_index()


def league_trends(infos, seasons):
    rows = []
    for c, info in infos.items():
        for s in seasons:
            if s in info["levels"]:
                rows.append(dict(stat=c, label=LABEL[c], season=s, level=info["levels"][s]))
    return pd.DataFrame(rows)


def stability(infos):
    rows = []
    for c, info in infos.items():
        for side in (["off", "def"] if info["kind"] == "side" else ["tempo"]):
            rows.append(dict(stat=c, label=LABEL[c], side=side, program_sd=info[f"tau_{side}_prog"],
                             season_sd=info[f"tau_{side}_season"], lasting_share=info[f"{side}_program_share"]))
    return pd.DataFrame(rows)


def run(tg, focus=None, is_gnac=is_gnac_default, log=print):
    """Fit every stat across all seasons in `tg`; break down defenses in the focus season (default: latest)."""
    focus = focus or sorted(tg.season.unique())[-1]
    effects, games, infos = fit_all_stats(tg, is_gnac=is_gnac, log=log)
    conf = tg[tg.team.map(is_gnac) & tg.opponent.map(is_gnac)]
    weights, r2 = factor_weights(conf if len(conf) > 100 else tg)
    seasons = sorted(tg.season.unique())
    return dict(focus=focus, effects=effects, games_by_stat=games, games=games["off_rtg"], infos=infos,
                factor_weights=weights, factor_r2=r2, breakdown=defense_breakdown(effects, weights, focus),
                trends=league_trends(infos, seasons), stability=stability(infos))
