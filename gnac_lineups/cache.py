"""Save slow results that only depend on past seasons, and reuse them until those seasons change.

Learning from past seasons (box plus-minus weights, player histories, the projection model, the team prior)
takes a while and gives the same answer every time during a season, because past seasons don't change.
Results are kept in data/cache/ and reused when nothing they depend on has changed:
  - the past seasons' input files (segments.csv, player_box.csv, roster.csv, players.csv): size and time,
  - the code that computes them,
  - the settings (seasons, penalty, ...).
Rebuilding a past season, re-downloading its roster or updating the code makes the next run recompute.
`--refresh` (players, early, weekly, backtest) or deleting data/cache/ forces it.
"""

import hashlib
import json
import pickle
from pathlib import Path

INPUTS = ("segments.csv", "player_box.csv", "roster.csv", "players.csv")
CODE = ("projections.py", "career.py", "bpm.py", "players.py", "early.py", "box.py", "config.py", "cache.py")
KEEP = 6                 # cached files kept per kind (older ones are removed)
REFRESH = False          # set by --refresh: recompute and overwrite


def _code_version():
    h = hashlib.sha256()
    here = Path(__file__).parent
    for f in CODE:
        p = here / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def fingerprint(root, seasons):
    out = []
    for s in seasons:
        for f in INPUTS:
            p = Path(root) / s / f
            if p.exists():
                st = p.stat()
                out.append((s, f, st.st_size, st.st_mtime_ns))
    return out


def _why(folder, kind, meta):
    """Why there's nothing to reuse: compare with the most recent saved result of this kind."""
    metas = sorted(folder.glob(f"{kind}_*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if folder.exists() else []
    if not metas:
        return "first time"
    try:
        last = json.loads(metas[0].read_text())
    except Exception:
        return "first time"
    if last.get("code") != meta["code"]:
        return "the code was updated"
    if last.get("seasons") != meta["seasons"]:
        return "different seasons"
    if last.get("settings") != meta["settings"]:
        return "different settings"
    old = {(s, f): (n, t) for s, f, n, t in last.get("files", [])}
    new = {(s, f): (n, t) for s, f, n, t in meta["files"]}
    changed = sorted({f"{s}/{f}" for k in set(old) | set(new) if old.get(k) != new.get(k) for s, f in [k]})
    if changed:
        more = f" and {len(changed) - 3} more" if len(changed) > 3 else ""
        return "these changed: " + ", ".join(changed[:3]) + more
    return "the saved copy couldn't be read"


def cached(root, kind, seasons, settings, compute, log=print, what=None):
    """compute() once per combination of past-season files, code and settings; afterwards load it.
    `what` names the work for the messages (e.g. "learning from 2017-18, ...")."""
    meta = dict(seasons=sorted(seasons), files=[list(x) for x in fingerprint(root, seasons)], settings=repr(settings),
                code=_code_version())
    key = json.dumps(meta, sort_keys=True)
    digest = hashlib.sha256((kind + key).encode()).hexdigest()[:16]
    folder = Path(root) / "cache"
    path = folder / f"{kind}_{digest}.pkl"
    what = what or f"learning from {', '.join(sorted(seasons))}"
    if path.exists() and not REFRESH:
        try:
            with open(path, "rb") as f:
                val = pickle.load(f)
            log(f"  using what was already learned from {', '.join(sorted(seasons))} (saved in data/cache/)")
            return val
        except Exception:          # unreadable (e.g. written by an older library version): recompute
            pass
    reason = "--refresh" if REFRESH else _why(folder, kind, meta)
    log(f"  {what} ({reason}; later runs reuse it)...")
    val = compute()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(val, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        path.with_suffix(".json").write_text(json.dumps(meta))
        old = sorted(folder.glob(f"{kind}_*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP:]
        for p in old:
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
    except Exception as ex:        # caching is a convenience: never fail the run over it
        log(f"  (couldn't save to data/cache, so the next run will learn again: {ex})")
    return val