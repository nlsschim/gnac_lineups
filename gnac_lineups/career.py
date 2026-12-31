"""Career-informed RAPM: every season's lineup data in one model, each player-season pulled toward the
player's own career level instead of toward an average player.

    points per 100 for the offense in a stint
        = league level (that season) + home edge
          + sum over the 5 offensive players of  career_o[p] + class_o[level] + season_o[p, s]
          - sum over the 5 defensive players of  career_d[p] + class_d[level] + season_d[p, s]

  career     the player's lasting level (one per player_key, i.e. per player per team; a transfer starts a new
             career, since names alone can't be trusted to link players across schools)
  class      expected change with experience: level 0 = first GNAC season / freshman, 1, 2, 3+ (from rosters'
             class year when a roster for that season exists, otherwise from the number of earlier seasons the
             player appears in the data). Estimated from the data, mostly from players seen in several seasons.
  season     this season's departure from career + class

Ridge penalties (prior strength in possessions): lam_career on career levels, lam_season on season
deviations, light on class effects; league levels and home edge are free. Non-GNAC opponents (seasons
built with --all-games) get season effects only. The two penalties are chosen by held-out games.

With lam_career very large and no class effects this is ordinary single-season RAPM (fit on all seasons at
once, each season separate), which is what it's compared against.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .config import canonical_team
from .players import offense_rows

N_LEVELS = 4          # 0, 1, 2, 3+


def is_gnac_default(team):
    return canonical_team(team) is not None


def load_rows(root, seasons):
    parts = []
    for s in seasons:
        seg = pd.read_csv(Path(root) / s / "segments.csv")
        r = offense_rows(seg)
        r = r[r.poss > 0]
        parts.append(r.assign(season=s))
    return pd.concat(parts, ignore_index=True)


def class_levels(rows, root=None, is_gnac=is_gnac_default):
    """{(season, player_key): level 0..3}. Roster class year when available (Fr = 0 ... Sr/Gr = 3), otherwise
    the number of earlier seasons the player appears in these rows (capped at 3)."""
    seen = {}
    lv = {}
    seasons = sorted(rows.season.unique())
    for s in seasons:
        r = rows[rows.season == s]
        keys = {p for ps in r.off for p in ps} | {p for ps in r["def"] for p in ps}
        cls = {}
        if root is not None and (Path(root) / s / "roster.csv").exists():
            ros = pd.read_csv(Path(root) / s / "roster.csv")
            if "class_year" in ros:
                cls = ros.dropna(subset=["class_year"]).drop_duplicates("player_key").set_index("player_key").class_year.to_dict()
        for k in keys:
            if not is_gnac(k.split("|")[0]):
                continue
            if k in cls:
                lv[(s, k)] = int(min(max(cls[k] - 1, 0), N_LEVELS - 1))
            else:
                lv[(s, k)] = int(min(seen.get(k, 0), N_LEVELS - 1))
        for k in keys:
            seen[k] = seen.get(k, 0) + 1
    return lv


class Design:
    """Sparse design for the career model (or the single-season baseline when career=False)."""

    def __init__(self, rows, levels, is_gnac=is_gnac_default, career=True, use_class=True):
        self.career, self.use_class = career, use_class
        seasons = sorted(rows.season.unique())
        self.seasons = seasons
        cols = [("level", s) for s in seasons] + [("home",)]
        if use_class:
            cols += [(side, "class", k) for side in ("o", "d") for k in range(1, N_LEVELS)]
        ps = sorted({(s, p) for s, lst in zip(rows.season, rows.off) for p in lst} |
                    {(s, p) for s, lst in zip(rows.season, rows["def"]) for p in lst})
        careers = sorted({p for s, p in ps if is_gnac(p.split("|")[0])}) if career else []
        for side in ("o", "d"):
            cols += [(side, "season", s, p) for s, p in ps]
            cols += [(side, "career", p) for p in careers]
        self.cols = cols
        ci = {c: i for i, c in enumerate(cols)}
        self.ci = ci
        self.careers = set(careers)
        self.levels = levels
        r_idx, c_idx, vals = [], [], []
        for i, (s, off, de, home) in enumerate(zip(rows.season, rows.off, rows["def"], rows.home)):
            r_idx.append(i); c_idx.append(ci[("level", s)]); vals.append(1.0)          # noqa: E702
            r_idx.append(i); c_idx.append(ci[("home",)]); vals.append(float(home))     # noqa: E702
            for side, lst, sign in (("o", off, 1.0), ("d", de, -1.0)):
                for p in lst:
                    r_idx.append(i); c_idx.append(ci[(side, "season", s, p)]); vals.append(sign)   # noqa: E702
                    if p in self.careers:
                        r_idx.append(i); c_idx.append(ci[(side, "career", p)]); vals.append(sign)  # noqa: E702
                    lvl = levels.get((s, p), 0)
                    if use_class and lvl > 0:
                        r_idx.append(i); c_idx.append(ci[(side, "class", lvl)]); vals.append(sign)  # noqa: E702
        self.X = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(len(rows), len(cols)))
        self.y = (100 * rows.pts / rows.poss).to_numpy(float)
        self.w = rows.poss.to_numpy(float)
        self.rows = rows

    def penalty(self, lam_season, lam_career, lam_class=50.0):
        pen = np.zeros(len(self.cols))
        for i, c in enumerate(self.cols):
            if c[0] in ("o", "d"):
                pen[i] = {"season": lam_season, "career": lam_career, "class": lam_class}[c[1]]
        return pen

    def solve(self, pen, train=None):
        X, y, w = self.X, self.y, self.w
        if train is not None:
            X, y, w = X[train], y[train], w[train]
        Xw = X.multiply(w[:, None]).tocsr() if hasattr(X, "multiply") else X
        A = (X.T @ Xw).tocsc() + sparse.diags(pen + 1e-6)
        b = Xw.T @ y
        return spsolve(A, b)


def ratings(des, coef, is_gnac=is_gnac_default):
    """Per player-season: o, d, total (career + class + season), career level and class effect, possessions;
    centered so the average GNAC player (by possessions) is 0 each season."""
    ci = des.ci
    rows = des.rows
    poss_o = {}
    for s, lst, pz in zip(rows.season, rows.off, rows.poss):
        for p in lst:
            poss_o[(s, p)] = poss_o.get((s, p), 0.0) + pz
    out = []
    cls = {k: coef[ci[("o", "class", k)]] if ("o", "class", k) in ci else 0.0 for k in range(1, N_LEVELS)}
    cld = {k: coef[ci[("d", "class", k)]] if ("d", "class", k) in ci else 0.0 for k in range(1, N_LEVELS)}
    for c in des.cols:
        if c[0] != "o" or c[1] != "season":
            continue
        _, _, s, p = c
        lvl = des.levels.get((s, p), 0)
        o_car = coef[ci[("o", "career", p)]] if ("o", "career", p) in ci else 0.0
        d_car = coef[ci[("d", "career", p)]] if ("d", "career", p) in ci else 0.0
        o = o_car + cls.get(lvl, 0.0) + coef[ci[("o", "season", s, p)]]
        d = d_car + cld.get(lvl, 0.0) + coef[ci[("d", "season", s, p)]]
        out.append(dict(season=s, player_key=p, team=p.split("|")[0], level=lvl, o=o, d=d,
                        career_o=o_car, career_d=d_car, possessions=poss_o.get((s, p), 0.0)))
    df = pd.DataFrame(out)
    df["gnac"] = df.team.map(is_gnac)
    for c in ("o", "d"):
        ref = df[df.gnac] if df.gnac.any() else df
        m = ref.groupby("season").apply(lambda g: np.average(g[c], weights=g.possessions.clip(lower=1)),
                                        include_groups=False)
        df[c] -= df.season.map(m).fillna(0.0)
    df["rating"] = df.o + df.d
    df["career"] = df.career_o + df.career_d
    return df


def class_effects(des, coef):
    ci = des.ci
    out = [dict(level=0, o=0.0, d=0.0)]
    for k in range(1, N_LEVELS):
        if ("o", "class", k) in ci:
            out.append(dict(level=k, o=float(coef[ci[("o", "class", k)]]), d=float(coef[ci[("d", "class", k)]])))
    t = pd.DataFrame(out)
    t["total"] = t.o + t.d
    t["label"] = t.level.map({0: "first GNAC season / Fr", 1: "2nd / So", 2: "3rd / Jr", 3: "4th+ / Sr"})
    return t


# ------------------------------------------------------------------ choosing penalties, comparing

def game_folds(rows, k=5, seed=0):
    games = rows.game.unique()
    rng = np.random.default_rng(seed)
    f = dict(zip(games, rng.integers(0, k, len(games))))
    return rows.game.map(f).to_numpy()


def cv_error(des, pen, folds):
    """Possession-weighted squared error of held-out stints (per 100), plus per-row predictions."""
    pred = np.zeros(len(des.y))
    for f in np.unique(folds):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        coef = des.solve(pen, tr)
        pred[te] = des.X[te] @ coef
    err = des.y - pred
    return float(np.average(err ** 2, weights=des.w)), pred


def choose_penalties(rows, levels, is_gnac=is_gnac_default, grid_season=(500, 1000, 2000, 4000),
                     grid_career=(250, 1000, 4000), k=5, log=print):
    """Pick (lam_season, lam_career) by held-out games; also the best single-season penalty for comparison.
    Returns dict with choices, the CV table and held-out predictions of both best models."""
    folds = game_folds(rows, k)
    single = Design(rows, levels, is_gnac, career=False, use_class=False)
    tab, best_single = [], None
    for ls in grid_season:
        e, pred = cv_error(single, single.penalty(ls, 1e9), folds)
        tab.append(dict(model="single-season", lam_season=ls, lam_career=np.nan, mse=e))
        if best_single is None or e < best_single[0]:
            best_single = (e, ls, pred)
        log(f"    single-season, lambda {ls}: held-out error {np.sqrt(e):.2f}")
    car = Design(rows, levels, is_gnac, career=True, use_class=True)
    best = None
    for ls in grid_season:
        for lc in grid_career:
            e, pred = cv_error(car, car.penalty(ls, lc), folds)
            tab.append(dict(model="career", lam_season=ls, lam_career=lc, mse=e))
            if best is None or e < best[0]:
                best = (e, ls, lc, pred)
            log(f"    career, lambda season {ls} / career {lc}: held-out error {np.sqrt(e):.2f}")
    return dict(lam_single=best_single[1], lam_season=best[1], lam_career=best[2], table=pd.DataFrame(tab),
                pred_single=best_single[2], pred_career=best[3], folds=folds, single=single, career=car)


def heldout_by_experience(rows, levels, y, w, pred_single, pred_career, is_gnac=is_gnac_default):
    """Held-out error of both models for stints grouped by how experienced the 10 players on the floor are
    (share of GNAC players in their 3rd season or later)."""
    exp = []
    for s, off, de in zip(rows.season, rows.off, rows["def"]):
        ps = [p for p in list(off) + list(de) if is_gnac(p.split("|")[0])]
        exp.append(np.mean([levels.get((s, p), 0) >= 2 for p in ps]) if ps else np.nan)
    exp = np.array(exp)
    bins = [(-0.01, 0.2, "few upperclass (<20%)"), (0.2, 0.5, "some (20-50%)"), (0.5, 1.01, "mostly upperclass (50%+)")]
    out = []
    for lo, hi, lab in bins:
        m = (exp > lo) & (exp <= hi)
        if m.sum() < 20:
            continue
        es = np.sqrt(np.average((y[m] - pred_single[m]) ** 2, weights=w[m]))
        ec = np.sqrt(np.average((y[m] - pred_career[m]) ** 2, weights=w[m]))
        out.append(dict(stints=lab, n=int(m.sum()), single_season=es, career_model=ec, improvement=es - ec))
    return pd.DataFrame(out)


def coef_for(des, coef, season, players, levels):
    """Ratings to predict games in `season` for `players` (keys): career + class effect + that season's
    deviation (zero for a player with no games in the fit yet). Returns dict like rapm's info:
    coef_raw {key: (o, d)}, intercept_raw, home_raw."""
    ci = des.ci
    out = {}
    for p in players:
        lvl = levels.get((season, p), 0)
        o = d = 0.0
        if ("o", "career", p) in ci:
            o += coef[ci[("o", "career", p)]]
            d += coef[ci[("d", "career", p)]]
        if lvl > 0 and ("o", "class", lvl) in ci:
            o += coef[ci[("o", "class", lvl)]]
            d += coef[ci[("d", "class", lvl)]]
        if ("o", "season", season, p) in ci:
            o += coef[ci[("o", "season", season, p)]]
            d += coef[ci[("d", "season", season, p)]]
        out[p] = (float(o), float(d))
    lv = [s for s in des.seasons if s <= season]
    key = ("level", season) if ("level", season) in ci else ("level", lv[-1] if lv else des.seasons[-1])
    return dict(coef_raw=out, intercept_raw=float(coef[ci[key]]), home_raw=float(coef[ci[("home",)]]))


def year_to_year(rows, levels, lam_single, lam_season, lam_career, hist=None, is_gnac=is_gnac_default,
                 min_poss=150, log=print):
    """How well does each rating of a player in season s predict her single-season lineup RAPM in season s+1
    (same team)? Ratings: single-season RAPM in s; the career model fit on seasons up to s (her rating in s,
    and its projection for s+1 = career level + next class effect); box plus-minus in s (from `hist`, if given).
    Returns (per-player table, summary by class group)."""
    seasons = sorted(rows.season.unique())
    single = Design(rows, levels, is_gnac, career=False, use_class=False)
    s_r = ratings(single, single.solve(single.penalty(lam_single, 1e9)), is_gnac).set_index(["season", "player_key"])
    out = []
    for s in seasons:
        n = next(iter([x for x in seasons if x > s]), None)
        if n is None or int(n[:4]) != int(s[:4]) + 1:
            continue
        des = Design(rows[rows.season <= s], levels, is_gnac)
        coef = des.solve(des.penalty(lam_season, lam_career))
        c_r = ratings(des, coef, is_gnac)
        c_r = c_r[c_r.season == s].set_index("player_key")
        cls = class_effects(des, coef).set_index("level").total
        a = s_r.loc[s]
        b = s_r.loc[n]
        both = [k for k in a.index if k in b.index and is_gnac(k.split("|")[0])]
        for k in both:
            if a.possessions[k] < min_poss or b.possessions[k] < min_poss or k not in c_r.index:
                continue
            lvl_next = levels.get((n, k), 0)
            car = c_r.loc[k]
            out.append(dict(pair=f"{s}->{n}", player_key=k, level_next=lvl_next, next_rapm=b.rating[k],
                            w=min(a.possessions[k], b.possessions[k]), single_rapm=a.rating[k],
                            career_rating=car.rating,
                            career_projection=car.career + cls.get(lvl_next, 0.0) - c_r.career.mean()))
        log(f"    {s} -> {n}: {sum(1 for x in out if x['pair'] == f'{s}->{n}')} returning players")
    df = pd.DataFrame(out)
    if hist is not None and len(df):
        h = hist.set_index(["season", "player_key"])
        df["bpm"] = [h.bpm.get((p.split("->")[0], k), np.nan) for p, k in zip(df.pair, df.player_key)]
    preds = [c for c in ("single_rapm", "career_rating", "career_projection", "bpm") if c in df]
    rows_out = []
    for grp, m in (("all returning", df.level_next >= 0), ("Jr/Sr next season", df.level_next >= 2),
                   ("So next season", df.level_next == 1)):
        g = df[m]
        if len(g) < 10:
            continue
        r = dict(group=grp, players=len(g))
        for c in preds:
            gg = g.dropna(subset=[c])
            r[c] = _wcorr(gg[c], gg.next_rapm, gg.w) if len(gg) > 5 else np.nan
        rows_out.append(r)
    return df, pd.DataFrame(rows_out)


def _wcorr(x, y, w):
    x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    c = np.average((x - mx) * (y - my), weights=w)
    return float(c / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


DEFAULT_LAMS = (2000.0, 1000.0)      # (season deviations, career levels) when `career` hasn't saved a choice


def saved_lams(root):
    import json
    f = Path(root) / "career_model.json"
    if f.exists():
        d = json.loads(f.read_text())
        return float(d["lam_season"]), float(d["lam_career"])
    return DEFAULT_LAMS


def career_history(root, seasons, is_gnac=is_gnac_default, lams=None, log=print):
    """Career-model rating (o, d) of every player-season, each from a fit on that season and the ones before it
    only (so it can be used to predict the next season without peeking). Columns: season, player_key, c_o, c_d."""
    lam_s, lam_c = lams or saved_lams(root)
    rows = load_rows(root, seasons)
    levels = class_levels(rows, root, is_gnac)
    parts = []
    for s in seasons:
        des = Design(rows[rows.season <= s], levels, is_gnac)
        r = ratings(des, des.solve(des.penalty(lam_s, lam_c)), is_gnac)
        r = r[r.season == s]
        parts.append(r[["season", "player_key", "o", "d"]].rename(columns={"o": "c_o", "d": "c_d"}))
    return pd.concat(parts, ignore_index=True)