"""GNAC box plus-minus (BPM): what a player's box score says about her impact, fitted on every season.

Fit (all built seasons pooled):
  1. For each season, plain RAPM (lineup data only, no box-score prior) gives each player's
     offensive and defensive impact, and her per-100-possession box rates are computed while she
     was on the floor (shrunk toward the league rate for small samples).
  2. Pooled over seasons, possession-weighted regressions learn
         offensive impact ~ pts, fga, fg3a, fta, ast, tov, oreb   (per 100 offensive possessions)
         defensive impact ~ dreb, stl, blk, pf                    (per 100 defensive possessions)
     using player-seasons with at least `min_poss` possessions.
  3. Team adjustment (as in standard BPM): a constant is added to every player on a team-season
     so that her teammates' BPMs, weighted by share of floor time, add up to the team's net rating.

The saved model (data/bpm_model.json) scores any season from its box scores alone, so it works from
the first week of 2026-27, before lineup data has built up.

Validation:
  * leave-one-season-out: fit on the other seasons, predict the held-out season's RAPM;
  * year to year: for players on the same team in consecutive seasons, how well does this season's
    RAPM, BPM, or a blend predict next season's RAPM? (the basis for preseason projections).
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .players import DEF_STATS, OFF_STATS, offense_rows, player_rates, rapm, ridge, team_ratings

BPM_RIDGE = 5.0      # small ridge on standardized stats: keeps weights stable when stats move together


def _wcorr(x, y, w):
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 3:
        return np.nan
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return float(cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def season_inputs(data_dir, season, log=print):
    """Plain RAPM + box rates + floor share for one season's players."""
    seg = pd.read_csv(data_dir / "segments.csv")
    box = pd.read_csv(data_dir / "player_box.csv")
    rows = offense_rows(seg)
    res, _ = rapm(rows, {}, log=lambda *a: None, teams=False)
    rates = player_rates(box, rows)
    df = res[["player_key", "team", "possessions", "o_rapm", "d_rapm", "rapm"]].merge(
        rates.reset_index(), on="player_key", how="inner")
    tot = df.groupby("team").possessions.transform("sum")
    df["floor_share"] = 5 * df.possessions / tot.where(tot > 0)    # shares of floor time sum to 5 per team
    df["season"] = season
    return df, adjusted_team_net(rows)


def adjusted_team_net(rows, lam=200.0):
    """Team net rating per 100 vs an average GNAC team, adjusted for opponents.

    In a conference-only season this is the usual team ridge. When the season also holds non-conference
    games, opponents get a shared non-GNAC level plus their own deviation (as in `early`), so beating weak
    non-conference teams doesn't make a GNAC team look stronger than it is."""
    from .config import canonical_team
    teams = set(rows.team) | set(rows.opponent)
    gn = {t: canonical_team(t) is not None for t in teams}
    if all(gn.values()) or not any(gn.values()):
        tn = team_ratings(rows, lam=lam)
        if any(gn.values()):
            m = float(np.mean([v for t, v in tn.items() if gn.get(t)]))
            tn = {t: round(v - m, 1) for t, v in tn.items()}
        return tn
    from .early import team_game_rows, team_model
    games = team_game_rows(rows)
    mu = float(100 * games.pts.sum() / games.poss.sum())
    tab, _ = team_model(games, {}, mu, 0.0, lam_team=lam, lam_opp=lam, noise_var=1.0,
                        is_gnac=lambda t: gn.get(t, False), lam_group=1.0)
    g = tab[tab.gnac]
    m = float(g.net.mean())
    return {r.team: round(float(r.net - m), 1) for r in tab.itertuples()}


class BPMModel:
    def __init__(self, off=None, dfn=None, recommended="bpm"):
        self.off, self.dfn = off, dfn          # dicts: stats, mu, sd, coef, intercept
        self.recommended = recommended         # "bpm" (team-adjusted) or "bpm_raw", chosen by the year-to-year test

    @staticmethod
    def _fit_side(df, stats, target, min_poss):
        tr = df[df.possessions >= min_poss]
        X = tr[stats].to_numpy(float)
        w = tr.possessions.to_numpy(float)
        mu = np.average(X, axis=0, weights=w)
        sd = X.std(0) + 1e-9
        a0, b = ridge((X - mu) / sd, tr[target].to_numpy(float), w, BPM_RIDGE)
        return dict(stats=stats, mu=mu.tolist(), sd=sd.tolist(), coef=b.tolist(), intercept=float(a0),
                    n=int(len(tr)))

    @classmethod
    def fit(cls, df, min_poss=300):
        return cls(cls._fit_side(df, OFF_STATS, "o_rapm", min_poss), cls._fit_side(df, DEF_STATS, "d_rapm", min_poss))

    @staticmethod
    def _apply_side(side, df):
        X = df[side["stats"]].to_numpy(float)
        return side["intercept"] + ((X - np.array(side["mu"])) / np.array(side["sd"])) @ np.array(side["coef"])

    def predict(self, df, team_net=None):
        """o_bpm, d_bpm, bpm_raw (centered per season), and team-adjusted bpm if team_net is given."""
        out = df[["season", "player_key", "team", "possessions", "floor_share"]].copy()
        out["o_bpm_raw"] = self._apply_side(self.off, df)
        out["d_bpm_raw"] = self._apply_side(self.dfn, df)
        # average GNAC player = 0 within each season (seasons built with --all-games also hold non-conference
        # opponents' players; they don't set the zero point). With no GNAC teams at all (test data): all players.
        from .config import canonical_team
        ref = out.team.map(lambda t: canonical_team(t) is not None)
        if not ref.any():
            ref = pd.Series(True, index=out.index)
        for c in ("o_bpm_raw", "d_bpm_raw"):
            r = out[ref]
            m = r.groupby("season").apply(lambda d: np.average(d[c], weights=d.possessions), include_groups=False)
            out[c] -= out.season.map(m).fillna(0.0)
        out["bpm_raw"] = out.o_bpm_raw + out.d_bpm_raw
        if team_net is not None:
            tn = out.apply(lambda r: team_net.get((r.season, r.team), np.nan), axis=1)
            share_sum = (out.bpm_raw * out.floor_share).groupby([out.season, out.team]).transform("sum")
            adj = ((tn - share_sum) / 5).fillna(0.0)
            out["team_adj"] = adj
            out["o_bpm"] = out.o_bpm_raw + adj / 2
            out["d_bpm"] = out.d_bpm_raw + adj / 2
            out["bpm"] = out.bpm_raw + adj
        return out

    def weights_per_stat(self):
        """Points of impact per +1 of each stat per 100 possessions."""
        w = {}
        for side in (self.off, self.dfn):
            for s, c, sd in zip(side["stats"], side["coef"], side["sd"]):
                w[s] = c / sd
        return w

    def save(self, path):
        Path(path).write_text(json.dumps(dict(offense=self.off, defense=self.dfn, recommended=self.recommended), indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["offense"], d["defense"], d.get("recommended", "bpm"))


def built_seasons(root):
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir() and re.match(r"^\d{4}-\d{2}$", p.name)
                  and (p / "segments.csv").exists() and (p / "player_box.csv").exists())


def gnac_only(df):
    """Keep GNAC teams' player-seasons. Seasons built with --all-games also hold non-conference opponents,
    whose ratings rest on one or two games and would add noise to the fit. (If no team in the data is a GNAC
    team at all, as in simulated test data, nothing is dropped.)"""
    from .config import canonical_team
    keep = df.team.map(lambda t: canonical_team(t) is not None)
    return df[keep].reset_index(drop=True) if keep.any() else df


def conference_games(root, season):
    """Number of GNAC-vs-GNAC games built for a season (all games if no team is a GNAC team)."""
    from .config import canonical_team
    seg = pd.read_csv(Path(root) / season / "segments.csv", usecols=["game", "team", "opponent"])
    g = seg.drop_duplicates("game")
    both = g.team.map(lambda t: canonical_team(t) is not None) & g.opponent.map(lambda t: canonical_team(t) is not None)
    if not g.team.map(lambda t: canonical_team(t) is not None).any():
        return len(g)
    return int(both.sum())


def complete_seasons(root, seasons, log=print):
    """Seasons with at least half the usual number of conference games: leaves out a season in progress
    (e.g. one with only non-conference games so far), which would add noise when fitting weights or
    learning season-to-season changes."""
    counts = {s: conference_games(root, s) for s in seasons}
    full = [c for c in counts.values() if c > 0]
    if not full:
        return list(seasons)
    typical = float(np.median(full))
    keep = [s for s in seasons if counts[s] >= 0.5 * typical]
    for s in seasons:
        if s not in keep:
            log(f"  leaving out {s}: {counts[s]} conference games so far (a full season has about {typical:.0f})")
    return keep


def next_season(s):
    y = int(s[:4]) + 1
    return f"{y}-{(y + 1) % 100:02d}"


def fit_all(root, seasons=None, min_poss=300, log=print):
    root = Path(root)
    seasons = seasons or built_seasons(root)
    parts, team_net = [], {}
    for s in seasons:
        log(f"  {s}: lineup RAPM and box rates...")
        df, tn = season_inputs(root / s, s)
        parts.append(df)
        team_net.update({(s, t): v for t, v in tn.items()})
    data = gnac_only(pd.concat(parts, ignore_index=True))
    model = BPMModel.fit(data, min_poss=min_poss)
    pred = model.predict(data, team_net)
    out = pred.merge(data[["season", "player_key", "o_rapm", "d_rapm", "rapm"]], on=["season", "player_key"])

    # leave-one-season-out: weights fitted without the season being predicted
    loso = []
    for s in seasons:
        if len(seasons) < 2:
            break
        m = BPMModel.fit(data[data.season != s], min_poss=min_poss)
        p = m.predict(data[data.season == s], team_net)
        d = p.merge(data[["season", "player_key", "rapm", "o_rapm", "d_rapm"]], on=["season", "player_key"])
        d = d[d.possessions >= min_poss]
        loso.append(dict(season=s, players=len(d), r_bpm=_wcorr(d.bpm, d.rapm, d.possessions),
                         r_bpm_raw=_wcorr(d.bpm_raw, d.rapm, d.possessions),
                         r_off=_wcorr(d.o_bpm_raw, d.o_rapm, d.possessions),
                         r_def=_wcorr(d.d_bpm_raw, d.d_rapm, d.possessions)))
    loso = pd.DataFrame(loso)

    # year to year, players on the same team in consecutive seasons
    yy = []
    for s in seasons:
        n = next_season(s)
        if n not in seasons:
            continue
        a = out[out.season == s].set_index("player_key")
        b = out[out.season == n].set_index("player_key")
        ret = a.index.intersection(b.index)
        if len(ret) < 5:
            continue
        a, b = a.loc[ret], b.loc[ret]
        w = np.minimum(a.possessions, b.possessions)
        row = dict(pair=f"{s}->{n}", players=len(ret), rapm=_wcorr(a.rapm, b.rapm, w),
                   bpm=_wcorr(a.bpm, b.rapm, w), bpm_raw=_wcorr(a.bpm_raw, b.rapm, w))
        for k in (0.25, 0.5):
            row[f"rapm{int(k*100)}_bpm_raw{int(100-k*100)}"] = _wcorr(k * a.rapm + (1 - k) * a.bpm_raw, b.rapm, w)
            row[f"rapm{int(k*100)}_bpm{int(100-k*100)}"] = _wcorr(k * a.rapm + (1 - k) * a.bpm, b.rapm, w)
        yy.append(row)
    yy = pd.DataFrame(yy)
    return model, out, loso, yy, team_net


def best_predictor(yy):
    """The rating that best predicts next season's lineup RAPM, averaged over consecutive-season pairs
    (weighted by returning players). Returns (column name, mean correlation, all means)."""
    cols = [c for c in yy.columns if c not in ("pair", "players")]
    means = {c: float(np.average(yy[c].fillna(0), weights=yy.players)) for c in cols}
    best = max(means, key=means.get)
    return best, means[best], means


def apply_to_season(model, root, season, log=print):
    """Score one season (e.g. the current one) with a saved model."""
    root = Path(root)
    df, tn = season_inputs(root / season, season)
    team_net = {(season, t): v for t, v in tn.items()}
    pred = model.predict(df, team_net)
    return pred.merge(df[["season", "player_key", "o_rapm", "d_rapm", "rapm"]], on=["season", "player_key"])
