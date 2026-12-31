"""Conference configuration.

Each team has a canonical name, its Sidearm athletics site, and aliases used to
recognise it in box score headers and in schedule URL slugs
(e.g. /stats/2025-26/western-oregon/boxscore/1234).

VERIFY the base URLs before a big run -- they are the schools' usual Sidearm
domains but sites do move.  Add/remove teams here if membership changes.
"""

import re

GNAC_TEAMS = [
    {"name": "Alaska", "base": "https://alaskananooks.com",
     "aliases": ["alaska", "alaska fairbanks", "uaf", "nanooks", "alaska nanooks"]},
    {"name": "Alaska Anchorage", "base": "https://goseawolves.com",
     "aliases": ["alaska anchorage", "uaa", "seawolves", "alaska-anchorage"]},
    {"name": "Central Washington", "base": "https://wildcatsports.com",
     "aliases": ["central washington", "cwu", "central wash", "central wash."]},
    {"name": "MSU Billings", "base": "https://msubsports.com",
     "aliases": ["msu billings", "montana state billings", "msub", "montana st billings",
                 "montana state university billings", "msu-billings"]},
    {"name": "Northwest Nazarene", "base": "https://nnusports.com",
     "aliases": ["northwest nazarene", "nnu", "nw nazarene"]},
    {"name": "Saint Martin's", "base": "https://smusaints.com",
     "aliases": ["saint martin's", "saint martins", "st martin's", "st martins",
                 "smu", "saint martin s", "st. martin's", "saint martin"]},
    {"name": "Seattle Pacific", "base": "https://spufalcons.com",
     "aliases": ["seattle pacific", "spu", "seattle pac"]},
    {"name": "Simon Fraser", "base": "https://athletics.sfu.ca",
     "aliases": ["simon fraser", "sfu"]},
    {"name": "Western Oregon", "base": "https://wouwolves.com",
     "aliases": ["western oregon", "wou", "western ore"]},
    {"name": "Western Washington", "base": "https://wwuvikings.com",
     "aliases": ["western washington", "wwu", "western wash", "western wash."]},
]

SPORT_PATH = "womens-basketball"

# Team-seasons to flag in the team-game table (column `unusual`), e.g. to add an indicator or
# rerun a model without them. Add your own: (team, season): "reason".
UNUSUAL_TEAM_SEASONS = {
    ("Western Oregon", "2023-24"): "season cancelled Feb 16, 2024 (internal team challenges); last 6 GNAC games forfeited",
}


def norm(s: str) -> str:
    s = (s or "").lower()
    # apostrophe look-alikes used by different sites: ' ’ ‘ ` ´ ʼ  (Ja'Niah == Ja’Niah == JA`NIAH)
    s = re.sub("['’‘`´ʼ]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ALIAS = {}
for _t in GNAC_TEAMS:
    for _a in [_t["name"]] + _t["aliases"]:
        _ALIAS[norm(_a)] = _t["name"]


# state / province tags schedules add: "Saint Martin's (Wash.)", "Simon Fraser (B.C.)"
_REGION = {"wash", "wa", "idaho", "id", "ore", "or", "oregon", "calif", "ca", "mont", "mt", "montana",
           "alaska", "ak", "b c", "bc", "canada", "utah", "colo", "n d", "n y", "s d", "neb", "nev",
           "ariz", "hawaii", "minn", "wis", "texas", "tex", "fla"}
_PREFIX = ("university of ", "the university of ", "univ of ", "the ")
_SUFFIX = (" university", " univ", " college", " womens basketball", " women s basketball", " wbb")


# abbreviations used in box score headers: "Mont. St. Billings", "Alas. Fairbanks", "W. Wash."
_ABBR = {"alas": "alaska", "mont": "montana", "st": "state", "wash": "washington", "ore": "oregon",
         "w": "western", "west": "western", "c": "central", "cent": "central", "cen": "central",
         "nw": "northwest", "n w": "northwest", "nazarene": "nazarene", "naz": "nazarene",
         "sea": "seattle", "pac": "pacific", "simon": "simon", "u": "university", "univ": "university"}


def _expand(n):
    toks = n.split(" ")
    return " ".join(_ABBR.get(t, t) for t in toks)


def _candidates(n):
    out = [n]
    if _expand(n) != n:
        out.append(_expand(n))
    if n.startswith("st "):   # "St. Martin's" is Saint, not State
        out.append("saint " + n[3:])
    for p in _PREFIX:
        if n.startswith(p):
            out.append(n[len(p):])
    more = []
    for s in out:
        toks = s.split(" ")
        for k in (1, 2):  # drop a trailing region tag of 1 or 2 tokens
            if len(toks) > k and " ".join(toks[-k:]) in _REGION:
                more.append(" ".join(toks[:-k]))
    out += more
    more = []
    for s in out:
        for suf in _SUFFIX:
            if s.endswith(suf):
                more.append(s[: -len(suf)])
    return out + more


def canonical_team(name: str):
    """Map a team name or URL slug to its canonical GNAC name, or None.
    Exhibitions ("... (Exhibition)", "... Ex.") never count as conference games."""
    n = norm(name)
    if not n or re.search(r"\b(exhibition|exh|ex)\b", n):
        return None
    # national ranking in front ("#11 University of Alaska Anchorage") and tournament round
    # labels after the name ("Alaska Anchorage (1st Round)", "Western Washington (Semifinals)")
    n = re.sub(r"^(no )?\d{1,2} ", "", n)
    n = re.sub(r" (gnac )?(tournament |championships? )?(1st|first|2nd|second|3rd|third) round$", "", n)
    n = re.sub(r" (gnac )?(tournament |championships? )?(quarterfinals?|semifinals?|finals?|championship( game)?|"
               r"title game|tournament)$", "", n)
    n = n.strip()
    for cand in _candidates(n):
        # repeat once so "university of alaska anchorage" -> "alaska anchorage"
        for c2 in [cand] + _candidates(cand):
            if c2 in _ALIAS:
                return _ALIAS[c2]
    return None
