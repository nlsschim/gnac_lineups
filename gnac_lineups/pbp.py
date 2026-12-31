"""Classify play-by-play text and find the players it names.

Handles both Sidearm/StatCrew styles:
  legacy : "GOOD! LAYUP by BEALL,KAITLYN(in the paint)", "SUB IN by SANZ,RILEY",
           "REBOUND DEF by TEAM", "TURNOVR by X", "TIMEOUT 30SEC by TEAM"
  modern : "Kaitlyn Beall made layup.", "Riley Sanz defensive rebound.",
           "Jane Doe enters the game for Ann Roe.", "Riley Sanz substitution out."
"""

import re
from dataclasses import dataclass, field

from .config import norm


# ---------------------------------------------------------------- names

def split_name(name: str):
    """Return (first, last) from 'Last, First', 'LAST,FIRST' or 'First Last'."""
    name = re.sub(r"\s+", " ", (name or "").replace("*", "")).strip()
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
    else:
        parts = name.split(" ")
        first, last = " ".join(parts[:-1]), parts[-1] if parts else ""
    return first, last


def display_name(name: str) -> str:
    first, last = split_name(name)
    return f"{first.title() if first.isupper() else first} {last.title() if last.isupper() else last}".strip()


def _name_variants(name):
    first, last = split_name(name)
    f, l = norm(first), norm(last)
    v = set()
    if f and l:
        v |= {f"{f} {l}", f"{l} {f}", f"{f[0]} {l}", f"{l} {f[0]}"}
        f1 = f.split(" ")[0]              # first word of a multi-word first name
        v |= {f"{f1} {l}", f"{l} {f1}"}
    elif l:
        v.add(l)
    return v


@dataclass
class Player:
    team: str            # "away" or "home"
    name: str            # as printed in the box score
    number: str = ""
    starter: bool = False
    minutes: float = None   # MIN from the box score, used to check lineup reconstruction
    variants: list = field(default_factory=list)
    last_norm: str = ""

    def __post_init__(self):
        first, last = split_name(self.name)
        self.last_norm = norm(last)
        self.aliases = []
        self.variants = sorted(_name_variants(self.name), key=len, reverse=True)

    def add_alias(self, name):
        """Also match this player when the play-by-play spells her name differently."""
        self.aliases.append(name)
        self.variants = sorted(set(self.variants) | _name_variants(name), key=len, reverse=True)

    @property
    def key(self):
        return self.name


class NameMatcher:
    """Finds roster players mentioned in a play string, in text order."""

    def __init__(self, players):
        self.players = players
        self.pats = []
        for p in players:
            for v in p.variants:
                self.pats.append((re.compile(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])"), p, len(v)))
        self.pats.sort(key=lambda t: -t[2])
        lasts = {}
        for p in players:
            lasts.setdefault(p.last_norm, []).append(p)
        self.unique_last = {l: ps[0] for l, ps in lasts.items() if len(ps) == 1 and len(l) > 2}

    def find(self, text: str):
        t = norm(text)
        taken = [False] * (len(t) + 1)
        hits = []
        for rx, p, _ in self.pats:
            for m in rx.finditer(t):
                if any(taken[m.start():m.end()]):
                    continue
                if any(h[1] is p for h in hits):
                    continue
                for i in range(m.start(), m.end()):
                    taken[i] = True
                hits.append((m.start(), p))
        if not hits:  # fall back to a unique surname
            for l, p in self.unique_last.items():
                m = re.search(rf"(?<![a-z0-9]){re.escape(l)}(?![a-z0-9])", t)
                if m:
                    hits.append((m.start(), p))
        hits.sort(key=lambda h: h[0])
        return [p for _, p in hits]


# ---------------------------------------------------------------- events

@dataclass
class Play:
    kind: str                    # shot, ft, reb, to, stl, blk, ast, foul, sub, timeout, other
    made: bool = None
    value: int = 0               # 1, 2, 3 for shots/fts
    reb: str = ""                # off / def / dead
    sub_in: list = field(default_factory=list)
    sub_out: list = field(default_factory=list)
    players: list = field(default_factory=list)   # players credited (non-sub)
    team_only: bool = False      # event credited to TEAM, no player


_SUB_FOR = re.compile(r"(.+?)\b(?:enters the game for|enters for|in for|subs in for|replaces|for)\b(.+)", re.I)


def classify(text: str, matcher: NameMatcher) -> Play:
    raw = text or ""
    t = " " + norm(raw) + " "
    names = matcher.find(raw)

    # substitutions ---------------------------------------------------
    is_in = re.search(r" sub(stitution)? ?in | subbed in | enters | enter the game | checks in | comes in | in for ", t)
    is_out = re.search(r" sub(stitution)? ?out | subbed out | goes to the bench | exits | leaves the game | checks out | to bench ", t)
    if is_in or is_out or re.search(r" substitution ", t):
        p = Play("sub")
        m = _SUB_FOR.match(raw) if is_in else None
        if m and len(names) >= 2:
            p.sub_in = matcher.find(m.group(1))
            p.sub_out = matcher.find(m.group(2))
        elif is_in and not is_out:
            p.sub_in = names
        elif is_out and not is_in:
            p.sub_out = names
        else:  # e.g. "Substitution: A in, B out" -- assign by keyword proximity
            for seg in re.split(r"[,;]| and ", raw):
                s = " " + norm(seg) + " "
                (p.sub_out if re.search(r" out | exits | bench ", s) else p.sub_in).extend(matcher.find(seg))
        return p

    if re.search(r" timeout | time out ", t):
        return Play("timeout")

    # free throws ------------------------------------------------------
    if re.search(r" free throw | ft shot | ft | foul shot ", t) and not re.search(r" foul on | commits | personal foul ", t):
        made = bool(re.search(r" good | made | makes ", t)) and not re.search(r" missed | misses | miss ", t)
        return Play("ft", made=made, value=1, players=names[:1], team_only=not names)

    # rebounds ---------------------------------------------------------
    if re.search(r" rebound | reb ", t):
        if re.search(r" dead ?b| deadball | dead ball ", t):
            kind = "dead"
        elif re.search(r" off | offensive ", t):
            kind = "off"
        else:
            kind = "def"
        return Play("reb", reb=kind, players=names[:1], team_only=not names)

    # field goals ------------------------------------------------------
    shot_words = r" layup | lay up | jumper | jump shot | 3ptr | 3 ptr | 3 pt | three | dunk | tip in | tipin | hook | shot | fg | jumpshot | putback | floater | 2pt | 2 pt "
    if re.search(shot_words, t) and re.search(r" good | made | makes | missed | misses | miss ", t):
        made = bool(re.search(r" good | made | makes ", t)) and not re.search(r" missed | misses ", t)
        value = 3 if re.search(r" 3ptr | 3 ptr | 3 pt | three | 3 point | 3pt ", t) else 2
        p = Play("shot", made=made, value=value, players=names[:1], team_only=not names)
        # inline assist e.g. "made layup, assisted by X" -- keep every name for presence
        p.players = names
        return p

    for kind, rx in (("to", r" turnover | turnovr | to "), ("stl", r" steal "),
                     ("blk", r" block | blocked "), ("ast", r" assist "),
                     ("foul", r" foul | fouled ")):
        if re.search(rx, t):
            return Play(kind, players=names, team_only=not names)

    return Play("other", players=names)
