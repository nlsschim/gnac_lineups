"""How much can the player ratings be trusted? Checks run on your own games.

1. Split-half reliability
   Split the season's games at random into two halves, fit each half separately and
   correlate the two sets of player ratings. Repeated over many random splits.
   r (half vs half) is the reliability of a half season; Spearman-Brown, 2r/(1+r),
   estimates it for the full season. Done for RAPM and for on/off.

2. Top-tier stability
   For each player in the full-season top N: how often she is also in the top N
   when only half the games are used.

3. Out-of-sample prediction
   Hold out whole games (5 folds), fit on the rest, and predict each held-out game's
   final margin from the lineups that actually played. Compared with a league-average
   guess (home court only) and a team-only model (team offense/defense ratings).
   If RAPM doesn't beat the team-only model, the player-level detail is mostly noise.
"""

import numpy as np
import pandas as pd

from .config import canonical_team
from .players import Design, offense_rows, on_off, rapm, rapm_with_box_prior, ridge, team_rows as _team_rows


def _fit_quiet(rows, lam, teams=True, team_lam=None, box=None):
    if box is not None:
        res, _ = rapm_with_box_prior(rows, box, lam=lam, log=lambda *a: None, teams=teams, team_lam=team_lam)
    else:
        res, _ = rapm(rows, {}, lam=lam, log=lambda *a: None, teams=teams, team_lam=team_lam)
    return res


def _predict_from_info(rows, info):
    """Predicted points per 100 for each offense row from fitted per-player values."""
    c = info["coef_raw"]
    pred = np.full(len(rows), info["intercept_raw"])
    pred += info["home_raw"] * (rows["home"].to_numpy(dtype=float) if np.ndim(rows["home"]) else 0.0)
    for r, (o, d) in enumerate(zip(rows["off"], rows["def"])):
        pred[r] += sum(c.get(p, (0.0, 0.0))[0] for p in o) - sum(c.get(p, (0.0, 0.0))[1] for p in d)
    return pred


def _gnac(team):
    return canonical_team(team) is not None


def split_half(seg, rows, lam, splits=10, min_poss=150, top=10, full=None, seed=0, log=print, teams=True,
               team_lam=None, box=None):
    rng = np.random.default_rng(seed)
    games = rows.game.unique()
    seg_games = seg.game.to_numpy()
    r_rapm, r_rel, r_oo, n_pl = [], [], [], []
    in_top = {}
    full_top = []
    if full is not None:
        elig = full[full.team.map(_gnac) & (full.possessions >= 2 * min_poss)]
        full_top = list(elig.sort_values("rapm", ascending=False).player_key.head(top))
        in_top = {k: 0 for k in full_top}
    for s in range(splits):
        half = set(rng.permutation(games)[: len(games) // 2])
        fits, oos = [], []
        for part in (True, False):
            mask = rows.game.isin(half) == part
            fits.append(_fit_quiet(rows[mask], lam, teams, team_lam, box))
            seg_part = seg[np.isin(seg_games, list(half)) == part]
            oos.append(on_off(seg_part, {}))
        a, b = fits
        m = a.merge(b, on="player_key", suffixes=("_a", "_b"))
        m = m[(m.possessions_a >= min_poss) & (m.possessions_b >= min_poss) & m.team_a.map(_gnac)]
        r_rapm.append(np.corrcoef(m.rapm_a, m.rapm_b)[0, 1])
        if "rapm_rel_a" in m.columns:
            r_rel.append(np.corrcoef(m.rapm_rel_a, m.rapm_rel_b)[0, 1])
        n_pl.append(len(m))
        oa, ob = oos
        mo = oa.merge(ob, on="player_key", suffixes=("_a", "_b"))
        mo = mo[mo.player_key.isin(m.player_key)].dropna(subset=["on_off_a", "on_off_b"])
        r_oo.append(np.corrcoef(mo.on_off_a, mo.on_off_b)[0, 1])
        for f in fits:
            el = f[f.team.map(_gnac) & (f.possessions >= min_poss)]
            tops = set(el.sort_values("rapm", ascending=False).player_key.head(top))
            for k in in_top:
                in_top[k] += k in tops
        rel_txt = f"  vs-teammates r={r_rel[-1]:.2f}" if r_rel else ""
        log(f"    split {s + 1}/{splits}: RAPM r={r_rapm[-1]:.2f}{rel_txt}  on/off r={r_oo[-1]:.2f}  ({n_pl[-1]} players)")

    def sb(r):
        return 2 * r / (1 + r) if r > -1 else np.nan

    summary = dict(
        players_compared=int(np.median(n_pl)),
        rapm_half_r=float(np.mean(r_rapm)), rapm_full_reliability=float(sb(np.mean(r_rapm))),
        onoff_half_r=float(np.mean(r_oo)), onoff_full_reliability=float(sb(np.mean(r_oo))),
    )
    if r_rel:
        summary.update(rel_half_r=float(np.mean(r_rel)), rel_full_reliability=float(sb(np.mean(r_rel))))
    top_df = pd.DataFrame({"player_key": list(in_top),
                           f"pct_of_half_fits_in_top{top}": [round(100 * v / (2 * splits)) for v in in_top.values()]})
    return summary, top_df


def out_of_sample(rows, lam, folds=5, seed=0, team_lam=1000.0, lam_plain=None, team_only_lam=200.0, box=None):
    rng = np.random.default_rng(seed)
    games = rows.game.unique()
    fold_of = dict(zip(games, rng.permutation(len(games)) % folds))
    f = rows.game.map(fold_of).to_numpy()
    P = Design(rows)                       # players, pulled toward league average
    C = Design(rows, teams=True)           # players, pulled toward their team
    T = Design(_team_rows(rows))           # teams only
    home_col = P.X[:, -1]
    lam_plain = lam_plain or lam
    models = {
        "league average + home court": (home_col[:, None], np.array([1e-3])),
        "team-only model": (T.X, T.penalty(team_only_lam)),
        "RAPM (default)": (P.X, P.penalty(lam_plain)),
        "RAPM, team-centered (--model team)": (C.X, C.penalty(lam, team_lam)),
    }
    preds = {name: np.zeros(len(rows)) for name in models}
    if box is not None:
        preds["RAPM + box-score prior"] = np.zeros(len(rows))
    for k in range(folds):
        tr, te = f != k, f == k
        for name, (X, pen) in models.items():
            a, b = ridge(X[tr], P.y[tr], P.w[tr], pen)
            preds[name][te] = a + X[te] @ b
        if box is not None:
            # prior built only from the training games' stats and lineups
            _, info = rapm_with_box_prior(rows[tr], box, lam=lam_plain, log=lambda *a: None, teams=False)
            preds["RAPM + box-score prior"][te] = _predict_from_info(rows[te], info)

    # game margins (home minus away), actual vs predicted from the lineups that played
    sign = np.where(home_col > 0, 1.0, -1.0)
    if not np.any(home_col):
        first = rows.groupby("game").team.transform("first").to_numpy()
        sign = np.where(rows.team.to_numpy() == first, 1.0, -1.0)
    g = rows.game.to_numpy()
    actual = pd.Series(sign * rows.pts.to_numpy()).groupby(g).sum()
    out = []
    for name, p in preds.items():
        pm = pd.Series(sign * p / 100 * rows.poss.to_numpy()).groupby(g).sum()
        err = (pm - actual).to_numpy()
        out.append(dict(model=name, games=len(actual),
                        margin_rmse=round(float(np.sqrt((err ** 2).mean())), 2),
                        # the league-average guess is the same home edge every game: no correlation
                        margin_corr=(round(float(np.corrcoef(pm, actual)[0, 1]), 3)
                                     if name != "league average + home court" and pm.std() > 0 else np.nan),
                        winner_correct_pct=round(100 * float(((pm > 0) == (actual > 0))[actual != 0].mean()), 1),
                        stint_mse=round(float((P.w * (P.y - p) ** 2).sum() / P.w.sum()), 1)))
    return pd.DataFrame(out)


def run(seg, display, lam, full, splits=10, min_poss=150, top=10, log=print, model="plain", team_lam=None,
        box=None):
    from .players import choose_lambda
    rows = offense_rows(seg)
    log(f"\nSplit-half reliability ({splits} random splits of {rows.game.nunique()} games; "
        f"players with {min_poss}+ possessions in both halves):")
    summary, top_df = split_half(seg, rows, lam, splits=splits, min_poss=min_poss, top=top, full=full,
                                 log=log, teams=(model == "team"), team_lam=team_lam, box=box)
    log("\nOut-of-sample game prediction (5 folds, whole games held out):")
    lam_plain, _ = choose_lambda(rows, teams=False)
    if model == "team":
        oos = out_of_sample(rows, lam, lam_plain=lam_plain, team_lam=team_lam or 1000.0, box=box)
    else:
        lam_team, _ = choose_lambda(rows, teams=True)
        oos = out_of_sample(rows, lam_team, lam_plain=lam, team_lam=choose_lambda.team_lam, box=box)
    top_df["player"] = top_df.player_key.map(lambda k: display.get(k, k.split("|")[1]))
    top_df["team"] = top_df.player_key.str.split("|").str[0]
    return summary, top_df, oos
