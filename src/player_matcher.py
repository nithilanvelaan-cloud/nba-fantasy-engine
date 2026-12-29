"""Match player names that are spelled differently on different sites.

Example: "Luka Dončić" (NBA.com) and "Luka Doncic" (Sleeper) are the same player.
When unsure we return no match, because a wrong match would give wrong advice.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable

SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
# Letters that NFKD cannot split into "plain letter + accent".
SPECIAL_LETTERS = str.maketrans({"đ": "d", "Đ": "D", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ı": "i"})

MIN_FULL_NAME = 0.88  # how alike the whole names must be (1.0 = identical)
MIN_EACH_PART = 0.80  # first and last names must each be alike too
MIN_LEAD = 0.05       # the best match must clearly beat the runner-up


@dataclass
class MatchResult:
    name: str | None  # the matching candidate exactly as given, or None
    score: float
    reason: str  # "exact", "fuzzy", "ambiguous", or "no match"


def _split_name(name: Any) -> tuple[str, str]:
    """Return (clean name, suffix): "Jaren Jackson Jr." -> ("jaren jackson", "jr")."""
    if not isinstance(name, str):
        return "", ""
    text = unicodedata.normalize("NFKD", name.translate(SPECIAL_LETTERS))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[.'’‘`]", "", text)          # P.J. -> pj, De'Aaron -> deaaron
    words = re.sub(r"[^a-z0-9]+", " ", text).split()  # hyphens and commas -> spaces
    if len(words) > 1 and words[-1] in SUFFIXES:
        return " ".join(words[:-1]), words[-1]
    return " ".join(words), ""


def normalize_name(name: Any) -> str:
    """Simplify a name: no accents, punctuation, capitals, or Jr/Sr/II/III/IV."""
    return _split_name(name)[0]


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _fuzzy_score(a: str, b: str) -> float:
    """Score two names, or 0 if the first or last names differ too much.

    Checking each part keeps apart real players such as Jalen and Jaylin Williams,
    whose shared last name makes the full names look very similar.
    """
    first_a, _, last_a = a.partition(" ")
    first_b, _, last_b = b.partition(" ")
    if min(_alike(first_a, first_b), _alike(last_a, last_b)) < MIN_EACH_PART:
        return 0.0
    score = _alike(a, b)
    return score if score >= MIN_FULL_NAME else 0.0


def match_player(name: Any, candidates: Iterable[Any]) -> MatchResult:
    """Find the candidate that is the same player as name, if we can be sure."""
    target, suffix = _split_name(name)
    if not target:
        return MatchResult(None, 0.0, "no match")

    options = []
    for candidate in dict.fromkeys(c for c in candidates if isinstance(c, str)):
        clean, other_suffix = _split_name(candidate)
        # "Jr." against "Sr." is a father and son, not a spelling difference.
        if clean and not (suffix and other_suffix and suffix != other_suffix):
            options.append((candidate, clean, other_suffix))

    exact = [o for o in options if o[1] == target]
    if len(exact) > 1:  # e.g. both "Gary Payton" and "Gary Payton II" are listed
        exact = [o for o in exact if o[2] == suffix]
        if len(exact) != 1:
            return MatchResult(None, 1.0, "ambiguous")
    if exact:
        return MatchResult(exact[0][0], 1.0, "exact")

    scored = sorted(((_fuzzy_score(target, o[1]), o[0]) for o in options), reverse=True)
    if not scored or scored[0][0] == 0.0:
        return MatchResult(None, 0.0, "no match")
    if len(scored) > 1 and scored[0][0] - scored[1][0] < MIN_LEAD:
        return MatchResult(None, scored[0][0], "ambiguous")
    return MatchResult(scored[0][1], scored[0][0], "fuzzy")
