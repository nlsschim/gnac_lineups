"""Rebuild on-court lineups from a parsed Game and cut it into segments.

A segment is a stretch of game time where neither team's five changes.
For each segment we record time, points and possession components for both
teams, so lineup stats can be aggregated from either side.

Period starters are inferred from the play log itself (a player who acts or is
subbed out before being subbed in was on the floor at the start of the period),
then topped up from the box-score starters (period 1) or the previous period's
closing five. This copes with logs that omit quarter-break substitutions.
"""

from dataclasses import dataclass, field

SIDES = ("away", "home")


@dataclass
class Segment:
    game: str
    period: int
    start: int          # clock at start (seconds remaining)
    end: int
    lineup: dict        # side -> tuple(player names)
    pts: dict = field(default_factory=lambda: {"away": 0, "home": 0})
    fga: dict = field(default_factory=lambda: {"away": 0, "home": 0})
    fta: dict = field(default_factory=lambda: {"away": 0, "home": 0})
    oreb: dict = field(default_factory=lambda: {"away": 0, "home": 0})
    tov: dict = field(default_factory=lambda: {"away": 0, "home": 0})

    @property
    def seconds(self):
        return max(0, self.start - self.end)


def _period_starters(events, side, fallback, roster):
    first = {}
    for e in events:
        pl = e.play
        for p in pl.sub_in:
            if p.team == side:
                first.setdefault(p.name, "in")
        for p in pl.sub_out + ([] if pl.kind == "sub" else pl.players):
            if p.team == side:
                first.setdefault(p.name, "on")
    on = [n for n, v in first.items() if v == "on"]
    note = None
    if len(on) > 5:
        note = f"{len(on)} players inferred on floor at start"
        on = on[:5]
    for n in fallback + [p.name for p in roster]:
        if len(on) >= 5:
            break
        if n not in on and first.get(n) != "in":
            on.append(n)
    return on, note


def _first_appearance(evs, start, side):
    """For plays from index `start` on: each player's first appearance, 'in' (subbed in)
    or 'on' (acts or is subbed out, so must already be on the floor)."""
    first = {}
    for e in evs[start:]:
        pl = e.play
        for p in pl.sub_in:
            if p.team == side:
                first.setdefault(p.name, "in")
        for p in pl.sub_out + ([] if pl.kind == "sub" else pl.players):
            if p.team == side:
                first.setdefault(p.name, "on")
    return first


def repair_lineup(on, evs, start, side):
    """Fix a lineup that isn't 5 players (scorer missed or doubled a sub) using
    what happens next in the log. Returns (new list, description or None)."""
    if len(on) == 5:
        return on, None
    first = _first_appearance(evs, start, side)
    on = list(on)
    before = list(on)
    if len(on) < 5:
        for n, v in first.items():
            if len(on) >= 5:
                break
            if v == "on" and n not in on:
                on.append(n)
    if len(on) > 5:
        order = list(first)
        # drop players who are subbed in next (so were off), then those never seen again,
        # then whoever reappears latest
        rank = sorted(on, key=lambda n: (0 if first.get(n) == "in" else 1 if n not in first else 2,
                                         -order.index(n) if n in first else 0))
        for n in rank:
            if len(on) <= 5:
                break
            on.remove(n)
    added = [n for n in on if n not in before]
    dropped = [n for n in before if n not in on]
    return on, f"repaired {side} lineup ({len(before)} on): +{added} -{dropped}"


def build_segments(game, game_id=None):
    gid = game_id or game.source
    issues = list(game.warnings)
    segments = []
    periods = sorted({e.period for e in game.events})
    prev_end = {s: [p.name for p in game.roster(s) if p.starter] for s in SIDES}
    score = {"away": 0, "home": 0}
    use_score = any(e.away_score is not None for e in game.events)

    for per in periods:
        evs = [e for e in game.events if e.period == per]
        plen = game.period_len.get(per, 600 if per <= 4 else 300)
        on = {}
        for s in SIDES:
            fb = [p.name for p in game.roster(s) if p.starter] if per == 1 else prev_end[s]
            on[s], note = _period_starters(evs, s, fb, game.roster(s))
            if note:
                issues.append(f"P{per} {s}: {note}")
        seg = Segment(gid, per, plen, plen, {s: tuple(sorted(on[s])) for s in SIDES})

        i = 0
        while i < len(evs):
            e = evs[i]
            if e.play.kind == "sub":
                # batch consecutive subs at the same clock: all outs, then all ins
                batch = [e]
                j = i + 1
                while j < len(evs) and evs[j].play.kind == "sub" and evs[j].clock == e.clock:
                    batch.append(evs[j])
                    j += 1
                # apply in log order; an "out" for someone not yet on (listed before
                # their "in") is retried once the whole batch has been applied
                new = {s: list(on[s]) for s in SIDES}
                pending = []
                for b in batch:
                    for p in b.play.sub_out:
                        if p.name in new[p.team]:
                            new[p.team].remove(p.name)
                        else:
                            pending.append(p)
                    for p in b.play.sub_in:
                        if p.name not in new[p.team]:
                            new[p.team].append(p.name)
                        else:
                            issues.append(f"P{per} {e.clock}s: {p.name} subbed in but already on floor")
                for p in pending:
                    if p.name in new[p.team]:
                        new[p.team].remove(p.name)
                    else:
                        issues.append(f"P{per} {e.clock}s: {p.name} subbed out but not on floor")
                # scorers sometimes log one stoppage's subs in two groups at the same clock with
                # free throws in between: only repair once no more subs for that team remain at this clock
                waiting = {s: any(x.play.kind == "sub" and x.clock == e.clock
                                  and any(p.team == s for p in x.play.sub_in + x.play.sub_out)
                                  for x in evs[j:]) for s in SIDES}
                for s in SIDES:
                    if len(new[s]) != 5 and not waiting[s]:
                        new[s], note = repair_lineup(new[s], evs, j, s)
                        issues.append(f"P{per} {e.clock}s: {note}")
                if any(sorted(new[s]) != sorted(on[s]) for s in SIDES):
                    seg.end = e.clock
                    if seg.seconds or any(seg.pts.values()) or any(seg.fga.values()):
                        segments.append(seg)
                    on = new
                    for s in SIDES:
                        if len(on[s]) != 5 and not waiting[s]:
                            issues.append(f"P{per} {e.clock}s: {s} has {len(on[s])} on floor")
                    seg = Segment(gid, per, e.clock, e.clock, {s: tuple(sorted(on[s])) for s in SIDES})
                i = j
                continue

            # a player acts but isn't on the floor: a sub was missed. Swap her in for the
            # teammate whose next appearance is being subbed in (or who isn't seen again).
            pl, side = e.play, e.team
            same_clock_ins = {p.name for x in evs[i + 1:] if x.clock == e.clock for p in x.play.sub_in}
            missing = [p for p in pl.players if p.name not in on[p.team] and pl.kind not in ("foul", "timeout")
                       and p.name not in same_clock_ins]  # play logged just before her sub at same time
            if missing:
                new = {s: list(on[s]) for s in SIDES}
                for p in missing:
                    s = p.team
                    if p.name in new[s]:
                        continue
                    first = _first_appearance(evs, i + 1, s)
                    order = list(first)
                    cands = sorted((n for n in new[s] if first.get(n) != "on"),
                                   key=lambda n: (0 if first.get(n) == "in" else 1,
                                                  order.index(n) if n in first else 0))
                    if len(new[s]) >= 5 and cands:
                        new[s].remove(cands[0])
                        issues.append(f"P{per} {e.clock}s: {p.name} in play but not on floor; swapped for {cands[0]}")
                    else:
                        issues.append(f"P{per} {e.clock}s: {p.name} in play but not on floor ({e.text[:40]})")
                    new[s].append(p.name)
                if any(sorted(new[s]) != sorted(on[s]) for s in SIDES):
                    seg.end = e.clock
                    if seg.seconds or any(seg.pts.values()) or any(seg.fga.values()):
                        segments.append(seg)
                    on = new
                    seg = Segment(gid, per, e.clock, e.clock, {s: tuple(sorted(on[s])) for s in SIDES})

            # credit the event to the current segment
            if use_score:
                if e.away_score is not None:
                    seg.pts["away"] += e.away_score - score["away"]
                    seg.pts["home"] += e.home_score - score["home"]
                    score = {"away": e.away_score, "home": e.home_score}
            elif pl.kind in ("shot", "ft") and pl.made and side:
                seg.pts[side] += pl.value
            if side:
                if pl.kind == "shot":
                    seg.fga[side] += 1
                elif pl.kind == "ft":
                    seg.fta[side] += 1
                elif pl.kind == "reb" and pl.reb == "off":
                    seg.oreb[side] += 1
                elif pl.kind == "to":
                    seg.tov[side] += 1
            i += 1

        seg.end = 0
        segments.append(seg)
        prev_end = {s: list(on[s]) for s in SIDES}

    return segments, issues
