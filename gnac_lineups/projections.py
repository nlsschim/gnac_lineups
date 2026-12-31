"""Preseason projections from history, in-season ratings that start from them, and a backtest.

Projection for each player in the target season (offense and defense separately):
  returning (same team, played last season):  a + b * last season's BPM (+ class adjustment if rosters exist)
  GNAC transfer (same name, other GNAC team): a + b * last season's box-only BPM (team context doesn't travel)
  newcomer (no GNAC record):                  the historical average for a first-year GNAC player
                                              (freshmen and other newcomers separately if rosters exist)
a, b and the class adjustment are learned from consecutive-season pairs in the built seasons, predicting
next season's lineup RAPM.

In-season rating: lineup RAPM pulled toward a prior that blends the projection with this season's BPM:
    prior = w * projection + (1 - w) * current-season BPM,   w = K / (K + possessions played so far)
so a player starts at her projection and moves toward what her box score and lineups show as she plays.
K is chosen by the backtest.

Backtest: replay a past season. Fit everything on earlier seasons only, then at several points in the
season rate players from the games so far and predict the margins of the remaining games from the
lineups that actually played them. Methods compared: plain lineup RAPM, RAPM with the in-season box-score
prior (the current default), projection only, and the history method for several K.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .bpm import BPMModel, _wcorr, built_seasons, gnac_only, next_season, season_inputs
from .players import offense_rows, player_rates, rapm, rapm_with_box_prior, ridge, team_ratings

DEFAULT_LAM = 1000.0


def prev_season(s):
    y = int(s[:4]) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def _name_key(player_key):
    """'Team|surname|f' -> 'surname|f' (to spot a player who moved to another GNAC team)."""
    return player_key.split("|", 1)[1]


def _roster(root, season):
    p = Path(root) / season / "roster.csv"
    return pd.read_csv(p) if p.exists() else None


def history_table(root, seasons, bpm_model, log=print, career=None):
    """Per player-season: BPM (team-adjusted and box-only), lineup RAPM, possessions, class year if known, and
    (if `career` is given, from career.career_history) the career-model rating c_o / c_d."""
    parts = []
    for s in seasons:
        df, tn = season_inputs(Path(root) / s, s)
        pred = bpm_model.predict(df, {(s, t): v for t, v in tn.items()})
        d = pred.merge(df[["season", "player_key", "o_rapm", "d_rapm", "rapm"]], on=["season", "player_key"])
        ros = _roster(root, s)
        if ros is not None:
            d = d.merge(ros[["player_key", "class_year"]].drop_duplicates("player_key"), on="player_key", how="left")
        else:
            d["class_year"] = np.nan
        parts.append(d)
    out = gnac_only(pd.concat(parts, ignore_index=True))
    if career is not None and len(career):
        out = out.merge(career, on=["season", "player_key"], how="left")
    return out


def _program(season_hist):
    """Average player value per side on each team that season (team-adjusted BPM weighted by floor share,
    over 5 players): how good the program was. Newcomers to good programs tend to be good too."""
    h = season_hist.assign(wo=season_hist.floor_share * season_hist.o_bpm, wd=season_hist.floor_share * season_hist.d_bpm)
    g = h.groupby("team")
    return pd.DataFrame({"o": g.wo.sum() / 5, "d": g.wd.sum() / 5})


def _pairs(hist):
    """Consecutive-season pairs: returning (same key), transfer (same name, other GNAC team), newcomer."""
    out = []
    seasons = sorted(hist.season.unique())
    for s in seasons:
        n = next_season(s)
        if n not in seasons:
            continue
        a = hist[hist.season == s]
        b = hist[hist.season == n]
        a_by_key = a.set_index("player_key")
        a_by_name = a.assign(nk=a.player_key.map(_name_key)).groupby("nk")
        prog = _program(a)
        a2 = hist[hist.season == prev_season(s)].drop_duplicates("player_key").set_index("player_key")
        for r in b.itertuples():
            if r.player_key in a_by_key.index:
                p = a_by_key.loc[r.player_key]
                kind = "returning"
            else:
                nk = _name_key(r.player_key)
                cand = a_by_name.get_group(nk) if nk in a_by_name.groups else None
                if cand is not None and len(cand) == 1 and cand.iloc[0].team != r.team:
                    p, kind = cand.iloc[0], "transfer"
                else:
                    p, kind = None, "newcomer"
            out.append(dict(season=n, player_key=r.player_key, kind=kind, next_o=r.o_rapm, next_d=r.d_rapm,
                            next_poss=r.possessions, class_year=r.class_year,
                            prev_o_bpm=getattr(p, "o_bpm", np.nan) if p is not None else np.nan,
                            prev_d_bpm=getattr(p, "d_bpm", np.nan) if p is not None else np.nan,
                            prev_o_raw=getattr(p, "o_bpm_raw", np.nan) if p is not None else np.nan,
                            prev_d_raw=getattr(p, "d_bpm_raw", np.nan) if p is not None else np.nan,
                            prev_poss=getattr(p, "possessions", np.nan) if p is not None else np.nan,
                            prev_class=getattr(p, "class_year", np.nan) if p is not None else np.nan,
                            prog_o=prog.o.get(r.team, 0.0), prog_d=prog.d.get(r.team, 0.0),
                            prev2_o_bpm=a2.o_bpm.get(r.player_key, np.nan) if kind == "returning" else np.nan,
                            prev2_d_bpm=a2.d_bpm.get(r.player_key, np.nan) if kind == "returning" else np.nan,
                            prev2_poss=a2.possessions.get(r.player_key, np.nan) if kind == "returning" else np.nan,
                            prev_c_o=getattr(p, "c_o", np.nan) if kind == "returning" else np.nan,
                            prev_c_d=getattr(p, "c_d", np.nan) if kind == "returning" else np.nan))
    return pd.DataFrame(out)


class ProjectionModel:
    def __init__(self, params):
        self.p = params

    @classmethod
    def fit(cls, hist, min_poss=150):
        pr = _pairs(hist)
        ret = pr[(pr.kind == "returning") & (pr.next_poss >= min_poss) & (pr.prev_poss >= min_poss)]
        use_class = ret.prev_class.notna().mean() > 0.5 if len(ret) else False
        p = dict(use_class=bool(use_class), n_returning=int(len(ret)))
        # Returning players: last season's BPM (+ Fr/So flag), optionally plus extras, each kept only if it
        # improves predictions for seasons left out of the fit:
        #   prev2  = BPM two seasons ago (when she had enough possessions then)
        #   career = last season's career-model rating (all her seasons up to then in one lineup model)
        has2 = (ret.prev2_poss >= min_poss).fillna(False).astype(float) if "prev2_poss" in ret else pd.Series(0.0, index=ret.index)
        p["n_prev2"] = int(has2.sum())
        p["features"] = {}
        for side, x in (("o", "prev_o_bpm"), ("d", "prev_d_bpm")):
            if len(ret) < 10:
                p[side] = dict(a=0.0, b=0.5, under=0.0, extra={})
                continue
            base = [ret[x].to_numpy(float)]
            names = ["b"]
            if use_class:
                base.append((ret.prev_class.fillna(3) <= 2).astype(float).to_numpy())
                names.append("under")
            groups = {}
            if has2.sum() >= 30:
                groups["prev2"] = ([has2.to_numpy(), ret[f"prev2_{side}_bpm"].fillna(0.0).to_numpy(float) * has2.to_numpy()],
                                   ["c2", "b2"])
            if f"prev_c_{side}" in ret and ret[f"prev_c_{side}"].notna().sum() >= 30:
                hc = ret[f"prev_c_{side}"].notna().astype(float).to_numpy()
                groups["career"] = ([hc, ret[f"prev_c_{side}"].fillna(0.0).to_numpy(float)], ["cc", "bc"])
            y = ret[f"next_{side}"].to_numpy(float)
            w = np.minimum(ret.next_poss, ret.prev_poss).to_numpy(float)
            seasons_ = ret.season.to_numpy()

            def design(use):
                cols, nm = list(base), list(names)
                for g in use:
                    cols += groups[g][0]
                    nm += groups[g][1]
                return np.column_stack(cols), nm

            def loso(use):
                X, _ = design(use)
                err = 0.0
                for s in np.unique(seasons_):
                    tr, te = seasons_ != s, seasons_ == s
                    if tr.sum() < 10:
                        return np.inf
                    a_, b_ = ridge(X[tr], y[tr], w[tr], 1.0)
                    err += float(np.sum(w[te] * (y[te] - a_ - X[te] @ b_) ** 2))
                return err

            options = [[]] + [[g] for g in groups] + ([list(groups)] if len(groups) > 1 else [])
            use = []
            if len(np.unique(seasons_)) >= 3 and groups:
                scores = {tuple(o): loso(o) for o in options}
                use = list(min(scores, key=scores.get))
                p["features"][side] = dict(chosen=use, loso={"+".join(k) or "BPM only": v for k, v in scores.items()})
            X, nm = design(use)
            a, b = ridge(X, y, w, 1.0)
            coefs = dict(zip(nm, b))
            p[side] = dict(a=float(a), b=float(coefs["b"]), under=float(coefs.get("under", 0.0)),
                           extra={k: float(v) for k, v in coefs.items() if k not in ("b", "under")})
            pred = a + X @ b
            p[side]["resid_sd"] = float(np.sqrt(np.average((y - pred) ** 2, weights=w)))
        new = pr[(pr.kind == "newcomer") & (pr.next_poss >= min_poss)]
        # newcomers: group average plus a pull toward how good the program was last season
        p["newcomer_prog"] = {}
        for side in ("o", "d"):
            if len(new) >= 15 and new[f"prog_{side}"].std() > 0:
                _, c = ridge(new[[f"prog_{side}"]].to_numpy(float), new[f"next_{side}"].to_numpy(float),
                             new.next_poss.to_numpy(float), 50.0)
                p["newcomer_prog"][side] = float(c[0])
            else:
                p["newcomer_prog"][side] = 0.0
        new = new.assign(res_o=new.next_o - p["newcomer_prog"]["o"] * new.prog_o,
                         res_d=new.next_d - p["newcomer_prog"]["d"] * new.prog_d)
        p["newcomer"] = {}
        for grp, d in (("all", new), ("freshman", new[new.class_year == 1]), ("other", new[new.class_year > 1])):
            if len(d) >= 5:
                w = d.next_poss.to_numpy(float)
                p["newcomer"][grp] = dict(o=float(np.average(d.res_o, weights=w)), d=float(np.average(d.res_d, weights=w)),
                                          n=int(len(d)))
        p["newcomer"].setdefault("all", dict(o=0.0, d=0.0, n=0))
        p["counts"] = pr.kind.value_counts().to_dict()
        return cls(p)

    def project(self, prev_hist, target_players, roster=None, hist=None):
        """prev_hist: last season's history_table rows. target_players: DataFrame player_key, team.
        hist: the full history table (optional) so returning players' season before last can be used."""
        p = self.p
        prev = prev_hist.set_index("player_key")
        prev2 = pd.DataFrame(columns=["o_bpm", "d_bpm", "possessions"])
        if hist is not None and any("b2" in p[s_].get("extra", {}) for s_ in ("o", "d")) and len(prev_hist):
            s2 = prev_season(prev_hist.season.iloc[0])
            prev2 = hist[hist.season == s2].drop_duplicates("player_key").set_index("player_key")
        by_name = prev_hist.assign(nk=prev_hist.player_key.map(_name_key)).groupby("nk")
        cls = roster.drop_duplicates("player_key").set_index("player_key").class_year if roster is not None else None
        prog = _program(prev_hist) if len(prev_hist) else pd.DataFrame(columns=["o", "d"])
        cp = p.get("newcomer_prog", {"o": 0.0, "d": 0.0})
        rows = []
        for r in target_players.drop_duplicates("player_key").itertuples():
            pk = r.player_key
            if pk in prev.index:
                q, kind, raw = prev.loc[pk], "returning", False
            else:
                nk = _name_key(pk)
                cand = by_name.get_group(nk) if nk in by_name.groups else None
                if cand is not None and len(cand) == 1 and cand.iloc[0].team != r.team:
                    q, kind, raw = cand.iloc[0], "transfer", True
                else:
                    q, kind, raw = None, "newcomer", False
            if q is not None:
                under = float(p["use_class"] and pd.notna(q.get("class_year")) and q.get("class_year") <= 2)
                o = p["o"]["a"] + p["o"]["b"] * (q.o_bpm_raw if raw else q.o_bpm) + p["o"]["under"] * under
                d = p["d"]["a"] + p["d"]["b"] * (q.d_bpm_raw if raw else q.d_bpm) + p["d"]["under"] * under
                if kind == "returning":
                    for side_ in ("o", "d"):
                        ex = p[side_].get("extra", {})
                        add = 0.0
                        if "b2" in ex and pk in prev2.index and prev2.possessions.get(pk, 0) >= 150:
                            add += ex.get("c2", 0.0) + ex["b2"] * prev2[f"{side_}_bpm"][pk]
                        cval = q.get(f"c_{side_}") if hasattr(q, "get") else None
                        if "bc" in ex and cval is not None and cval == cval:
                            add += ex.get("cc", 0.0) + ex["bc"] * cval
                        if side_ == "o":
                            o += add
                        else:
                            d += add
            else:
                c = cls.get(pk) if cls is not None else None
                grp = "freshman" if c == 1 else ("other" if c is not None and c > 1 else "all")
                nc = p["newcomer"].get(grp, p["newcomer"]["all"])
                o = nc["o"] + cp["o"] * float(prog.o.get(r.team, 0.0))
                d = nc["d"] + cp["d"] * float(prog.d.get(r.team, 0.0))
            rows.append(dict(player_key=pk, team=r.team, kind=kind, proj_o=o, proj_d=d, proj=o + d))
        return pd.DataFrame(rows)


# ---------------------------------------------------------------- in-season

def current_bpm(rows, box, bpm_model, season="current", team_adjust=True):
    """BPM for each player from this season's games so far.

    Box-score only by default: the team adjustment would use a team rating from the same handful of
    games, which is very noisy early in a season and is passed on to every player on the team. Team
    context already comes in through the projection and the lineup data."""
    if len(rows) == 0:
        return pd.DataFrame(columns=["player_key", "o_cur", "d_cur", "poss_cur"])
    rates = player_rates(box, rows)
    poss = rates.off_poss + rates.def_poss
    df = rates.reset_index()
    df["season"] = season
    df["team"] = df.player_key.map(lambda k: k.split("|")[0])
    df["possessions"] = poss.to_numpy()
    tot = df.groupby("team").possessions.transform("sum")
    df["floor_share"] = 5 * df.possessions / tot.where(tot > 0)
    tn = team_ratings(rows) if (team_adjust and rows.game.nunique() >= 2) else {}
    pred = bpm_model.predict(df, {(season, t): v for t, v in tn.items()} if tn else None)
    adj = team_adjust and bpm_model.recommended == "bpm" and "o_bpm" in pred
    return pd.DataFrame({"player_key": pred.player_key,
                         "o_cur": pred.o_bpm if adj else pred.o_bpm_raw,
                         "d_cur": pred.d_bpm if adj else pred.d_bpm_raw,
                         "poss_cur": pred.possessions})


def history_prior(proj, cur, K):
    """Blend projection and current-season BPM: w = K / (K + possessions so far)."""
    m = proj.merge(cur, on="player_key", how="outer")
    m["poss_cur"] = m.poss_cur.fillna(0.0)
    for c in ("proj_o", "proj_d"):
        m[c] = m[c].fillna(0.0)
    w = K / (K + m.poss_cur)
    if "kind" in m:
        w = w.where(m.kind != "non-GNAC", 1.0)
    m["prior_o"] = w * m.proj_o + (1 - w) * m.o_cur.fillna(m.proj_o)
    m["prior_d"] = w * m.proj_d + (1 - w) * m.d_cur.fillna(m.proj_d)
    return m


HOME_STRENGTH = 20000.0     # home-court prior worth ~20,000 possessions: about 1.5 seasons of GNAC games


def history_ratings(rows, box, bpm_model, proj, K=500, lam=DEFAULT_LAM, home=None):
    cur = current_bpm(rows, box, bpm_model)
    pri = history_prior(proj, cur, K)
    prior = {k: (o, d) for k, o, d in zip(pri.player_key, pri.prior_o, pri.prior_d)}
    res, info = rapm(rows, {}, lam=lam, log=lambda *a: None, teams=False, prior=prior,
                     home_prior=(home, HOME_STRENGTH) if home is not None else None)
    # players who haven't played yet have no lineup data: their best estimate is the prior itself
    missing = [k for k in prior if k not in info["coef_raw"]]
    for k in missing:
        info["coef_raw"][k] = prior[k]
    if missing:
        extra = pd.DataFrame({"player_key": missing, "o_rapm": [prior[k][0] for k in missing],
                              "d_rapm": [prior[k][1] for k in missing], "possessions": 0.0})
        extra["rapm"] = extra.o_rapm + extra.d_rapm
        extra["team"] = extra.player_key.map(lambda k: k.split("|")[0])
        res = pd.concat([res, extra], ignore_index=True)
    res = res.merge(pri[["player_key", "proj", "proj_o", "proj_d", "o_cur", "d_cur", "poss_cur", "prior_o", "prior_d"]
                        + (["kind"] if "kind" in pri else [])], on="player_key", how="left")
    return res, info


# ---------------------------------------------------------------- backtest

def _predict_margins(rows, coef, intercept, home):
    pred = np.full(len(rows), intercept)
    pred += home * (rows["home"].to_numpy(dtype=float) if np.ndim(rows["home"]) else 0.0)
    for i, (o, d) in enumerate(zip(rows["off"], rows["def"])):
        pred[i] += sum(coef.get(p, (0.0, 0.0))[0] for p in o) - sum(coef.get(p, (0.0, 0.0))[1] for p in d)
    sign = np.where(rows["home"].to_numpy(dtype=float) > 0, 1.0, -1.0) if np.any(rows["home"]) else \
        np.where(rows.team.to_numpy() == rows.groupby("game").team.transform("first").to_numpy(), 1.0, -1.0)
    g = rows.game.to_numpy()
    actual = pd.Series(sign * rows.pts.to_numpy()).groupby(g).sum()
    predm = pd.Series(sign * pred / 100 * rows.poss.to_numpy()).groupby(g).sum()
    return actual, predm


def fit_history(root, train, lam=DEFAULT_LAM, use_career=True, log=print):
    """Everything learned from past seasons: BPM weights (and team-adjusted vs box-only choice),
    per player-season history, the projection model, and league scoring level / home edge.
    Saved in data/cache/ and reused until a past season's files or the code change (see cache.py)."""
    from .cache import cached
    return cached(root, "history", train, (float(lam), bool(use_career)),
                  lambda: _fit_history(root, train, lam, use_career), log=log)


def _fit_history(root, train, lam=DEFAULT_LAM, use_career=True):
    root = Path(root)
    parts, tn_all = [], {}
    for s in train:
        df, tn = season_inputs(root / s, s)
        parts.append(df)
        tn_all.update({(s, t): v for t, v in tn.items()})
    data = gnac_only(pd.concat(parts, ignore_index=True))
    bpm_model = BPMModel.fit(data)
    # choose team-adjusted vs box-only BPM by which predicts next season's lineup RAPM better, as `bpm` does
    pred = bpm_model.predict(data, tn_all).merge(data[["season", "player_key", "rapm"]], on=["season", "player_key"])
    yy = []
    for s in train:
        n = next_season(s)
        if n in train:
            a = pred[pred.season == s].set_index("player_key")
            b = pred[pred.season == n].set_index("player_key")
            ret = a.index.intersection(b.index)
            if len(ret) >= 5:
                w = np.minimum(a.loc[ret].possessions, b.loc[ret].possessions)
                yy.append(dict(players=len(ret), bpm=_wcorr(a.loc[ret].bpm, b.loc[ret].rapm, w),
                               bpm_raw=_wcorr(a.loc[ret].bpm_raw, b.loc[ret].rapm, w)))
    if yy:
        yy = pd.DataFrame(yy)
        bpm_model.recommended = "bpm_raw" if np.average(yy.bpm_raw, weights=yy.players) > \
            np.average(yy.bpm, weights=yy.players) else "bpm"
    career = None
    if use_career:
        try:
            from .career import career_history
            career = career_history(root, train, log=lambda *a: None)
        except Exception as ex:     # the projections still work without it
            print(f"  (career-model ratings skipped: {ex})")
    hist = history_table(root, train, bpm_model, log=lambda *a: None, career=career)
    pm = ProjectionModel.fit(hist)
    # league scoring level and home edge from the last two training seasons
    tr_rows = pd.concat([offense_rows(pd.read_csv(root / s / "segments.csv")) for s in train[-2:]], ignore_index=True)
    _, base_info = rapm(tr_rows, {}, lam=lam, log=lambda *a: None, teams=False)
    return dict(bpm_model=bpm_model, hist=hist, pm=pm, base_info=base_info, train=train)


DEFAULT_K = 1000


def season_context(root, target, lam=DEFAULT_LAM, log=print):
    """Everything about `target` that doesn't change week to week: what past seasons teach (fit_history),
    this season's segments / box / roster, and each player's preseason projection."""
    root = Path(root)
    train = [s for s in built_seasons(root) if s < target]
    if len(train) < 2:
        raise ValueError(f"need at least 2 built seasons before {target}; have {train}")
    fh = fit_history(root, train, lam=lam, log=log)
    seg_path = root / target / "segments.csv"
    seg = pd.read_csv(seg_path) if seg_path.exists() else None
    if seg is not None:
        seg["date_parsed"] = pd.to_datetime(seg.date, errors="coerce", format="mixed").groupby(seg.game).transform("first")
    box_path = root / target / "player_box.csv"
    box = pd.read_csv(box_path) if box_path.exists() else None
    keys = set()
    if seg is not None and len(seg):
        keys |= {p for lk in seg.lineup_key.dropna() for p in lk.split(";")}
    ros = _roster(root, target)
    if ros is not None:
        keys |= set(ros.player_key)
    if not keys:
        raise ValueError(f"no players for {target}: run `rosters --season {target}` or build some games first")
    players = pd.DataFrame({"player_key": sorted(keys)})
    players["team"] = players.player_key.map(lambda k: k.split("|")[0])
    proj = fh["pm"].project(fh["hist"][fh["hist"].season == prev_season(target)], players, ros, hist=fh["hist"])
    return dict(root=root, target=target, lam=lam, fh=fh, seg=seg, box=box, ros=ros, proj=proj)


def rate_upto(ctx, as_of=None, K=DEFAULT_K, proj=None):
    """Ratings from the games on or before `as_of` (all games if None). `proj` overrides the context's
    projections (e.g. with opponent-team estimates for non-GNAC players). Returns (table, games used, rows)."""
    proj = ctx["proj"] if proj is None else proj
    seg = ctx["seg"]
    if seg is not None and as_of is not None:
        seg = seg[seg.date_parsed <= pd.Timestamp(as_of)]
    rows = offense_rows(seg) if seg is not None and len(seg) else None
    if rows is not None and not len(rows):
        rows = None
    fh = ctx["fh"]
    n_games = int(rows.game.nunique()) if rows is not None else 0
    if rows is None:
        # preseason: no games yet; the 90% range comes from how far projections missed in past seasons
        sd = float(np.hypot(fh["pm"].p["o"].get("resid_sd", 4.0), fh["pm"].p["d"].get("resid_sd", 4.0)))
        out = proj.assign(o_rapm=proj.proj_o, d_rapm=proj.proj_d, rapm=proj.proj, possessions=0.0,
                          rapm_se=sd, rapm_lo90=proj.proj - 1.645 * sd, rapm_hi90=proj.proj + 1.645 * sd,
                          o_cur=np.nan, d_cur=np.nan, poss_cur=0.0)
    else:
        out, _ = history_ratings(rows, ctx["box"], fh["bpm_model"], proj, K=K, lam=ctx["lam"],
                                 home=fh["base_info"]["home_raw"])
        out = out.drop(columns=[c for c in ("team_x", "team_y") if c in out])
        if "team" not in out:
            out["team"] = out.player_key.map(lambda k: k.split("|")[0])
        out["team"] = out.player_key.map(lambda k: k.split("|")[0])
    out["weight_on_projection"] = K / (K + out.poss_cur.fillna(0.0))
    if "kind" in out:
        out.loc[out.kind == "non-GNAC", "weight_on_projection"] = 1.0
    out = out.sort_values("rapm", ascending=False).reset_index(drop=True)
    return out, n_games, rows


def rate_season(root, target, K=DEFAULT_K, lam=DEFAULT_LAM, as_of=None, log=print):
    """Preseason projections + in-season ratings for `target` using every built season before it.

    Works before any games (projection only, players from roster.csv) and during the season (games so
    far, optionally only those on or before `as_of`). Returns (table, fit_history dict, games used)."""
    ctx = season_context(root, target, lam=lam, log=log)
    out, n_games, _ = rate_upto(ctx, as_of=as_of, K=K)
    return out, ctx["fh"], n_games


def backtest(root, target, fractions=(0.1, 0.2, 0.35, 0.5, 0.75), Ks=(250, 500, 1000, 2000), lam=DEFAULT_LAM, log=print,
             career=False):
    root = Path(root)
    train = [s for s in built_seasons(root) if s < target]
    if len(train) < 2:
        raise ValueError(f"need at least 2 built seasons before {target}; have {train}")
    log(f"  fitting BPM and projections on {', '.join(train)} only...")
    fh = fit_history(root, train, lam=lam, log=log)
    bpm_model, hist, pm, base_info = fh["bpm_model"], fh["hist"], fh["pm"], fh["base_info"]

    seg = pd.read_csv(root / target / "segments.csv")
    box = pd.read_csv(root / target / "player_box.csv")
    rows_all = offense_rows(seg)
    gdate = seg.drop_duplicates("game").set_index("game").date
    order = pd.to_datetime(gdate, errors="coerce", format="mixed").sort_values(kind="stable")
    games = list(order.index)
    players = pd.DataFrame({"player_key": sorted({p for col in ("off", "def") for ps in rows_all[col] for p in ps})})
    players["team"] = players.player_key.map(lambda k: k.split("|")[0])
    proj = pm.project(hist[hist.season == prev_season(target)], players, _roster(root, target), hist=hist)
    proj_coef = {k: (o, d) for k, o, d in zip(proj.player_key, proj.proj_o, proj.proj_d)}
    if career:
        # career model: every past season + this season's games so far in one fit, each player-season pulled
        # toward the player's own career level; penalties chosen on the past seasons only
        from .career import Design, choose_penalties, class_levels, coef_for, load_rows
        past = load_rows(root, train)
        lv_all = class_levels(pd.concat([past, rows_all.assign(season=target)], ignore_index=True), root)
        log("  choosing the career model's penalties on past seasons...")
        ch = choose_penalties(past, lv_all, grid_season=(1000, 2000, 4000, 8000), grid_career=(500, 1000, 2000), k=4,
                              log=lambda *a: None)
        lam_s, lam_c = ch["lam_season"], ch["lam_career"]
        log(f"    season deviations: {lam_s:g} possessions, career levels: {lam_c:g}")
    out = []
    for f in fractions:
        n_used = max(1, int(round(f * len(games))))
        used, rest = set(games[:n_used]), set(games[n_used:])
        if not rest:
            continue
        tr, te = rows_all[rows_all.game.isin(used)], rows_all[rows_all.game.isin(rest)]
        methods = {}
        _, info = rapm(tr, {}, lam=lam, log=lambda *a: None, teams=False)
        methods["plain lineup RAPM"] = info
        _, info = rapm_with_box_prior(tr, box, lam=lam, log=lambda *a: None, teams=False)
        methods["RAPM + in-season box prior"] = info
        methods["projection only"] = dict(coef_raw=proj_coef, intercept_raw=base_info["intercept_raw"],
                                          home_raw=base_info["home_raw"])
        for K in Ks:
            _, info = history_ratings(tr, box, bpm_model, proj, K=K, lam=lam, home=base_info["home_raw"])
            methods[f"history, K={K:g}"] = info
        if career:
            des = Design(pd.concat([past, tr.assign(season=target)], ignore_index=True), lv_all)
            cf = des.solve(des.penalty(lam_s, lam_c))
            methods["career model"] = coef_for(des, cf, target, players.player_key, lv_all)
        for name, info in methods.items():
            actual, predm = _predict_margins(te, info["coef_raw"], info["intercept_raw"], info["home_raw"])
            err = (predm - actual).to_numpy()
            out.append(dict(fraction=f, games_used=n_used, games_predicted=len(rest), method=name,
                            margin_rmse=float(np.sqrt(np.mean(err ** 2))),
                            margin_corr=float(np.corrcoef(predm, actual)[0, 1]) if predm.std() > 0 else np.nan,
                            winner_pct=float(100 * np.mean((predm > 0) == (actual > 0)))))
    return pd.DataFrame(out), pm, proj