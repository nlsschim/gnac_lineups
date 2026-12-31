"""When do player ratings become stable? Split-half reliability of BPM, bpm_raw and RAPM vs possessions.

For each past season:
  1. Shuffle its games and take two separate sets of the same size: a fraction f of the season each
     (10%, 20%, 30%, 40%, 50%; repeated with different shuffles).
  2. Rate every player separately on each set, exactly as the tool does for a season: lineup RAPM (ridge,
     with the season's penalty) and BPM from the saved box plus-minus weights applied to that set's box
     rates, with the team adjustment from that set's opponent-adjusted team ratings.
  3. Pair each player's two ratings. With no player skill at all the two would be unrelated; with only skill
     they would match.

Reliability = the correlation between the two sets among players with about the same number of possessions
in each (binned), with seasons and sets centred separately. The usual curve for a rate measured over n
possessions is
        reliability(n) = n / (n + M)
where M is the number of possessions at which a rating is half signal, half noise (the "stabilization
point"). M is fitted to the binned correlations; reliability 0.7 takes 2.3 M possessions, 0.8 takes 4 M.
M is also the natural prior weight K in `players --history` / `weekly` / `early`: the projection should
count as much as M possessions of this season.

Stable isn't the same as right: a box score stat can be very consistent because it measures a player's style.
So each metric is also checked against on-court impact in the other games: its correlation with the
player's lineup RAPM in the other set ("predicts the other games' RAPM"). That RAPM is noisy, so the values
are low for every metric; what matters is which metric predicts best at each amount of playing time.

Uncertainty: seasons are resampled (bootstrap), since the shuffles of one season share games.
Players are compared with others with similar playing time; regulars and bench players differ in talent
spread, so reliability among players of similar minutes is the question this answers ("how far can I trust
this player's number, given how much she has played").
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bpm import BPMModel, adjusted_team_net, built_seasons, complete_seasons, fit_all, gnac_only
from .players import choose_lambda, offense_rows, player_rates, rapm

METRICS = ["bpm", "bpm_raw", "rapm", "o_bpm", "d_bpm", "o_rapm", "d_rapm"]
MAIN = ["bpm", "bpm_raw", "rapm"]
BINS = [50, 100, 150, 200, 300, 400, 550, 750, 1000, 1400, 2000, 4000]
FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5)


def load_model(root, log=print):
    """The saved box plus-minus weights (data/bpm_model.json), or a fresh fit if there are none."""
    f = Path(root) / "bpm_model.json"
    if f.exists():
        return BPMModel.load(f)
    log("  no saved box plus-minus weights: fitting them on every built season...")
    model, *_ = fit_all(root, log=lambda *a: None)
    return model


def rate_games(seg, box, season, model, lam):
    """Ratings for every player from a subset of a season's games (as `bpm --apply-season` would)."""
    rows = offense_rows(seg)
    if rows.empty:
        return pd.DataFrame()
    res, _ = rapm(rows, {}, lam=lam, log=lambda *a: None, teams=False)
    rates = player_rates(box[box.game.isin(set(rows.game))], rows)
    df = res[["player_key", "team", "possessions", "o_rapm", "d_rapm", "rapm"]].merge(rates.reset_index(), on="player_key")
    tot = df.groupby("team").possessions.transform("sum")
    df["floor_share"] = 5 * df.possessions / tot.where(tot > 0)
    df["season"] = season
    tn = {(season, t): v for t, v in adjusted_team_net(rows).items()}
    pred = model.predict(df, tn)
    return pred.merge(df[["player_key", "o_rapm", "d_rapm", "rapm"]], on="player_key")


def split_pairs(root, seasons, model, fractions=FRACTIONS, reps=3, seed=0, log=print):
    """One row per player per (season, fraction, repeat): possessions and ratings in set A and set B."""
    rng = np.random.default_rng(seed)
    out = []
    for s in seasons:
        seg = pd.read_csv(Path(root) / s / "segments.csv")
        box = pd.read_csv(Path(root) / s / "player_box.csv")
        rows_all = offense_rows(seg)
        lam, _ = choose_lambda(rows_all, teams=False)
        games = np.array(sorted(seg.game.unique()))
        log(f"  {s}: {len(games)} games, ridge penalty {lam:g}")
        for f in fractions:
            k = int(round(f * len(games)))
            if k < 4:
                continue
            for rep in range(reps):
                order = rng.permutation(games)
                a, b = set(order[:k]), set(order[k:2 * k])
                ra = rate_games(seg[seg.game.isin(a)], box, s, model, lam)
                rb = rate_games(seg[seg.game.isin(b)], box, s, model, lam)
                if ra.empty or rb.empty:
                    continue
                m = ra.merge(rb, on=["player_key", "team"], suffixes=("_a", "_b"))
                keep = ["player_key", "team", "possessions_a", "possessions_b"] + [f"{c}_{h}" for c in METRICS for h in "ab"]
                m = m[keep].assign(season=s, fraction=f, rep=rep)
                out.append(m)
    pairs = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(pairs):
        pairs = gnac_only(pairs)
        pairs["n"] = np.sqrt(pairs.possessions_a * pairs.possessions_b)      # possessions per set (geometric mean)
    return pairs


def _centred(p, col):
    """Ratings centred within each season x fraction x repeat x set."""
    g = p.groupby(["season", "fraction", "rep"])[col]
    return p[col] - g.transform("mean")


def curve(pairs, metrics=METRICS, bins=BINS, min_pairs=25):
    """Split-half correlation by possessions per set, for each metric."""
    p = pairs.copy()
    p["bin"] = pd.cut(p.n, bins, right=False)
    ra_all, rb_all = _centred(p, "rapm_a"), _centred(p, "rapm_b")
    rows = []
    for m in metrics:
        a, b = _centred(p, f"{m}_a"), _centred(p, f"{m}_b")
        for bn, idx in p.groupby("bin", observed=True).groups.items():
            if len(idx) < min_pairs:
                continue
            x, y = a.loc[idx].to_numpy(), b.loc[idx].to_numpy()
            if x.std() == 0 or y.std() == 0:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            cov = float(np.mean((x - x.mean()) * (y - y.mean())))
            # does it predict on-court impact in the *other* games? (this metric in one set vs lineup RAPM in the
            # other, both directions averaged; RAPM in the other set is noisy, so compare metrics with each other)
            ra, rb = ra_all.loc[idx].to_numpy(), rb_all.loc[idx].to_numpy()
            pred = float(np.nanmean([np.corrcoef(x, rb)[0, 1] if rb.std() > 0 else np.nan,
                                     np.corrcoef(y, ra)[0, 1] if ra.std() > 0 else np.nan]))
            rows.append(dict(metric=m, bin=f"{int(bn.left)}-{int(bn.right)}", n=float(p.n.loc[idx].mean()), pairs=len(idx),
                             players=int(p.loc[idx, ["season", "player_key"]].drop_duplicates().shape[0]), r=r,
                             predicts_rapm=pred,
                             skill_sd=float(np.sqrt(max(cov, 0.0))), sd=float(np.sqrt((x.var() + y.var()) / 2))))
    return pd.DataFrame(rows)


def fit_M(c):
    """Least-squares M in r = n / (n + M), weighted by distinct players per bin (grid then refine)."""
    if c.empty:
        return np.nan
    n, r, w = c.n.to_numpy(), c.r.to_numpy(), c.players.to_numpy(float)
    grid = np.exp(np.linspace(np.log(10), np.log(1e5), 400))
    sse = [np.sum(w * (r - n / (n + M)) ** 2) for M in grid]
    i = int(np.argmin(sse))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 200)
    sse = [np.sum(w * (r - n / (n + M)) ** 2) for M in fine]
    return float(fine[int(np.argmin(sse))])


def summarise(pairs, metrics=METRICS, n_boot=200, seed=0):
    c = curve(pairs, metrics)
    rng = np.random.default_rng(seed)
    seasons = sorted(pairs.season.unique())
    boots = {m: [] for m in metrics}
    for _ in range(n_boot if len(seasons) > 1 else 0):
        pick = rng.choice(seasons, size=len(seasons), replace=True)
        bp = pd.concat([pairs[pairs.season == s].assign(season=f"{s}#{i}") for i, s in enumerate(pick)], ignore_index=True)
        bc = curve(bp, metrics)
        for m in metrics:
            boots[m].append(fit_M(bc[bc.metric == m]))
    rows = []
    for m in metrics:
        cm = c[c.metric == m]
        M = fit_M(cm)
        b = np.array([x for x in boots[m] if x == x])
        lo, hi = (np.percentile(b, 5), np.percentile(b, 95)) if len(b) >= 20 else (np.nan, np.nan)
        big = cm[cm.n >= 300]
        pr = {f"predicts_rapm_{lo}": float(np.average(cm[(cm.n >= lo) & (cm.n < hi)].predicts_rapm,
                                                         weights=cm[(cm.n >= lo) & (cm.n < hi)].players))
              if len(cm[(cm.n >= lo) & (cm.n < hi)]) else np.nan for lo, hi in ((150, 400), (400, 1000), (1000, 4000))}
        rows.append(dict(metric=m, M=M, M_lo90=lo, M_hi90=hi, poss_r70=M * 0.7 / 0.3, poss_r80=M * 4,
                         r_at_250=250 / (250 + M), r_at_500=500 / (500 + M), r_at_1000=1000 / (1000 + M),
                         r_at_2000=2000 / (2000 + M),
                         skill_sd=float(np.average(big.skill_sd, weights=big.players)) if len(big) else np.nan,
                         max_n=float(cm.n.max()) if len(cm) else np.nan, **pr))
    return pd.DataFrame(rows), c


def season_possessions(root, seasons):
    """Typical possessions per GNAC player: per full season and per game played (to put M in games)."""
    out = []
    for s in seasons:
        seg = pd.read_csv(Path(root) / s / "segments.csv")
        rows = offense_rows(seg)
        poss, games = {}, {}
        for g, o, d, p in zip(rows.game, rows["off"], rows["def"], rows.poss):
            for pl in list(o) + list(d):
                poss[pl] = poss.get(pl, 0.0) + p
                games.setdefault(pl, set()).add(g)
        df = pd.DataFrame({"player_key": list(poss), "possessions": list(poss.values()),
                           "games": [len(games[k]) for k in poss]})
        df["team"] = df.player_key.str.split("|").str[0]
        out.append(gnac_only(df.assign(season=s)))
    d = pd.concat(out)
    d = d[d.possessions >= 100]
    ppg = d.possessions / d.games.clip(lower=1)
    return dict(median=float(d.possessions.median()), starter=float(d.possessions.quantile(0.8)),
                starter_per_game=float(ppg.quantile(0.8)), rotation_per_game=float(ppg.median()))


def stability_analysis(root, seasons=None, fractions=FRACTIONS, reps=3, n_boot=200, seed=0, log=print):
    root = Path(root)
    seasons = seasons or complete_seasons(root, built_seasons(root), log=log)
    if not seasons:
        raise ValueError("no complete built seasons")
    model = load_model(root, log)
    log(f"Splitting {len(seasons)} seasons into separate sets of games ({', '.join(f'{int(f*100)}%' for f in fractions)} "
        f"of each season, {reps} shuffles each)...")
    pairs = split_pairs(root, seasons, model, fractions, reps, seed, log)
    if pairs.empty:
        raise ValueError("no player pairs")
    log("  reliability curves and bootstrap over seasons...")
    summ, c = summarise(pairs, n_boot=n_boot, seed=seed)
    return dict(pairs=pairs, curve=c, summary=summ, seasons=seasons, context=season_possessions(root, seasons),
                fractions=list(fractions), reps=reps)


def save_constants(summary, path):
    Path(path).write_text(json.dumps({r.metric: round(float(r.M), 1) for r in summary.itertuples() if r.M == r.M}, indent=1))