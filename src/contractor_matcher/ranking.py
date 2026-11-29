"""Shortlisting and ranking contractors for one job."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLS, JOBTYPE_POOL, LOCATION_POOL
from .data import build_features, prepare_contractors
from .skills import normalise_skills

RESULT_COLUMNS = ["Rank", "Contractor", "Location", "Skills", "Rating", "Available",
                  "Skills covered", "Chance of accepting", "Rejection risk", "Rank score"]


def rank_contractors(model, contractors: pd.DataFrame, skills, job_location: str, job_type: str,
                     top_k: int = 5, include_unavailable: bool = False,
                     threshold: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """Shortlist contractors for a job and rank them with the trained model.

    Rank score = predicted chance of accepting x share of the required skills covered,
    so a contractor who is unlikely to take the job doesn't rank high just because
    their skills match.

    ``contractors`` can be the raw directory or one already passed through
    ``prepare_contractors`` (the app does that once at start-up).

    Returns (results table, messages for the user). Raises ``ValueError`` for unusable input.
    """
    known, unknown, corrected = normalise_skills(skills)
    messages = []
    if corrected:
        messages.append("Read " + ", ".join(f"'{a}' as '{b}'" for a, b in corrected.items()) + ".")
    if unknown:
        messages.append("Not a known skill, ignored: " + ", ".join(f"'{u}'" for u in unknown) + ".")
    if not known:
        raise ValueError("Enter at least one skill from the directory (for example: plumbing, tiling).")
    if not job_location or job_location.strip().lower() not in LOCATION_POOL:
        raise ValueError("Choose a job location from the list.")
    if not job_type or job_type.strip().lower() not in JOBTYPE_POOL:
        raise ValueError("Choose a job type from the list.")
    if int(top_k) < 1:
        raise ValueError("Ask for at least one contractor.")

    prep = contractors if "skill_list" in contractors.columns else prepare_contractors(contractors)
    feats = pd.DataFrame([build_features(r, known, job_location, job_type) for _, r in prep.iterrows()],
                         index=prep.index)
    pool = pd.concat([prep, feats], axis=1)

    pool = pool[pool["skill_overlap"] > 0]                      # must cover at least one skill
    if not include_unavailable:
        pool = pool[pool["available"] == 1]
    if pool.empty:
        messages.append("No contractors match these skills"
                        + ("" if include_unavailable else " who are available") + ".")
        return pd.DataFrame(columns=RESULT_COLUMNS), messages

    pool = pool.copy()
    pool["p_accept"] = model.predict_proba(pool[FEATURE_COLS])[:, 1]
    pool["rank_score"] = pool["p_accept"] * pool["skill_overlap"]
    pool = pool.sort_values(["rank_score", "Rating"], ascending=False).head(int(top_k))

    out = pd.DataFrame({
        "Rank": range(1, len(pool) + 1),
        "Contractor": pool["Name"].values,
        "Location": pool["Location"].values,
        "Skills": pool["Skills"].values,
        "Rating": pool["Rating"].values,
        "Available": pool["Availability"].values,
        "Skills covered": [f"{v:.0%}" for v in pool["skill_overlap"]],
        "Chance of accepting": [f"{v:.1%}" for v in pool["p_accept"]],
        "Rejection risk": np.where(pool["p_accept"] >= threshold, "Normal", "Higher"),
        "Rank score": pool["rank_score"].round(3).values,
    })
    return out, messages
