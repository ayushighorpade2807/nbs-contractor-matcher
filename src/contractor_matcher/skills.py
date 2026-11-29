"""Turning what a user types into known skill names."""

from __future__ import annotations

import difflib
import math

from .config import SKILL_POOL, SKILL_SYNONYMS

_FUZZY_CANDIDATES = SKILL_POOL + list(SKILL_SYNONYMS)


def split_and_clean(s) -> list[str]:
    """'Plumbing, Tiling ' -> ['plumbing', 'tiling']. Accepts a string, a list or None."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    items = s if isinstance(s, (list, tuple, set)) else str(s).split(",")
    return [str(t).strip().lower() for t in items if str(t).strip()]


def _to_skill(word: str) -> str | None:
    key = word.replace("-", " ").replace("_", " ")
    if word in SKILL_POOL:
        return word
    if key in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[key]
    if key.replace(" ", "_") in SKILL_POOL:
        return key.replace(" ", "_")
    close = difflib.get_close_matches(key, _FUZZY_CANDIDATES, n=1, cutoff=0.75)
    if not close:
        return None
    return SKILL_SYNONYMS.get(close[0], close[0])


def normalise_skills(raw) -> tuple[list[str], list[str], dict[str, str]]:
    """Map what the user typed onto known skills.

    Returns ``(known skills, unknown words, corrections made)``, for example
    ``'electrician' -> 'electrical'`` (synonym) or ``'plumbng' -> 'plumbing'`` (spelling).
    """
    known: list[str] = []
    unknown: list[str] = []
    corrected: dict[str, str] = {}
    for word in split_and_clean(raw):
        skill = _to_skill(word)
        if skill is None:
            if word not in unknown:
                unknown.append(word)
            continue
        if skill != word:
            corrected[word] = skill
        if skill not in known:
            known.append(skill)
    return known, unknown, corrected
