"""Selecting and ranking contractors for one job by location, availability and skills."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import FEATURE_COLS, JOBTYPE_POOL, LOCATION_POOL
from .data import build_features, prepare_contractors
from .skills import normalise_skills

RESULT_COLUMNS = ["Rank", "Contractor", "Chance", "Likelihood", "Skills match", "Km",
                  "Free in (days)", "Rating", "€/hour", "Town", "Skills", "Years exp.", "Score"]


@dataclass
class JobRequest:
    skills: object                      # string "plumbing, tiling" or a list
    town: str
    job_type: str
    max_distance_km: float = 100.0
    needed_within_days: int = 7
    only_handles_job_type: bool = False
    top_k: int = 5


@dataclass
class MatchResult:
    table: pd.DataFrame
    messages: list[str] = field(default_factory=list)
    candidates: pd.DataFrame | None = None   # every contractor that passed the filters, with scores


def likelihood_label(p: np.ndarray, threshold: float) -> np.ndarray:
    """High = at or above the tuned threshold (model predicts accept),
    Low = below 50% (more likely to refuse than accept), Medium = in between."""
    p = np.asarray(p, dtype=float)
    low_cut = min(0.5, threshold)
    return np.where(p >= threshold, "High", np.where(p >= low_cut, "Medium", "Low"))


def select_contractors(model, contractors: pd.DataFrame, job: JobRequest, threshold: float = 0.5) -> MatchResult:
    """Filter contractors by skills, distance and availability, then rank them with the model.

    Score = predicted chance of accepting x share of the required skills covered.
    ``contractors`` can be the raw directory or one already passed through ``prepare_contractors``.
    Raises ``ValueError`` for unusable input.
    """
    known, unknown, corrected = normalise_skills(job.skills)
    messages = []
    if corrected:
        messages.append("Read " + ", ".join(f"'{a}' as '{b}'" for a, b in corrected.items()) + ".")
    if unknown:
        messages.append("Not a known skill, ignored: " + ", ".join(f"'{u}'" for u in unknown) + ".")
    if not known:
        raise ValueError("Enter at least one skill from the directory (for example: plumbing, tiling).")
    town = (job.town or "").strip().lower()
    job_type = (job.job_type or "").strip().lower()
    if town not in LOCATION_POOL:
        raise ValueError("Choose a job location from the list.")
    if job_type not in JOBTYPE_POOL:
        raise ValueError("Choose a job type from the list.")
    if job.max_distance_km <= 0 or job.needed_within_days < 0 or int(job.top_k) < 1:
        raise ValueError("Distance must be above 0 km, days 0 or more, and at least one contractor.")
    if job_type == "emergency" and job.needed_within_days > 0:
        messages.append("Tip: for emergencies, set *Needed within* to 0 days to see only contractors free now.")

    prep = contractors if "skill_list" in contractors.columns else prepare_contractors(contractors)
    pool = pd.concat([prep, build_features(prep, known, town, job_type)], axis=1)

    pool = pool[(pool["skill_overlap"] > 0)
                & (pool["distance_km"] <= job.max_distance_km)
                & (pool["days_until_free"] <= job.needed_within_days)]
    if job.only_handles_job_type:
        pool = pool[pool["jobtype_match"] == 1]
    if pool.empty:
        messages.append("No contractors match. Try a larger distance, more days, or other skills.")
        return MatchResult(pd.DataFrame(columns=RESULT_COLUMNS), messages, pool)

    pool = pool.copy()
    pool["p_accept"] = model.predict_proba(pool[FEATURE_COLS])[:, 1]
    pool["score"] = pool["p_accept"] * pool["skill_overlap"]
    pool = pool.sort_values(["score", "Rating"], ascending=False)
    top = pool.head(int(job.top_k))

    table = pd.DataFrame({
        "Rank": range(1, len(top) + 1),
        "Contractor": top["Name"].values,
        "Chance": [f"{v:.0%}" for v in top["p_accept"]],
        "Likelihood": likelihood_label(top["p_accept"].to_numpy(), threshold),
        "Skills match": [f"{v:.0%}" for v in top["skill_overlap"]],
        "Km": top["distance_km"].round(0).astype(int).values,
        "Free in (days)": top["DaysUntilFree"].values,
        "Rating": top["Rating"].values,
        "€/hour": top["HourlyRateEUR"].values if "HourlyRateEUR" in top else np.nan,
        "Town": top["Town"].values,
        "Skills": top["Skills"].values,
        "Years exp.": top["YearsExperience"].values,
        "Score": top["score"].round(3).values,
    })[RESULT_COLUMNS]
    return MatchResult(table, messages, pool)
