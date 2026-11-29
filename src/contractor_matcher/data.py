"""Synthetic contractor directory, features and labelled job offers.

No real contractor or acceptance data was available, so everything here is generated.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .config import JOBTYPE_POOL, LOCATION_POOL, SEED, SKILL_POOL
from .skills import split_and_clean

REQUIRED_COLUMNS = ["ContractorID", "Name", "Skills", "Location", "Rating", "JobTypesHandled", "Availability"]


def generate_contractors(n: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Synthetic contractor directory."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append({
            "ContractorID": f"C{i + 1:03d}",
            "Name": f"Contractor_{i + 1}",
            "Skills": ", ".join(rng.sample(SKILL_POOL, rng.randint(2, 5))),
            "Location": rng.choice(LOCATION_POOL).title(),
            "Rating": round(rng.uniform(2.5, 5.0), 2),
            "JobTypesHandled": ", ".join(rng.sample(JOBTYPE_POOL, rng.randint(1, 3))),
            "Availability": rng.choice(["Yes", "Yes", "Yes", "No"]),
        })
    return pd.DataFrame(rows)


def prepare_contractors(df: pd.DataFrame) -> pd.DataFrame:
    """Check the directory has the needed columns and add cleaned helper columns."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Contractor directory is missing columns: {missing}")
    out = df.copy().reset_index(drop=True)
    out["skill_list"] = out["Skills"].apply(split_and_clean)
    out["jobtype_list"] = out["JobTypesHandled"].apply(split_and_clean)
    out["location_clean"] = out["Location"].astype(str).str.strip().str.lower()
    return out


def build_features(contractor: pd.Series, req_skills: list[str], job_location: str, job_type: str) -> dict:
    """Features for one (job, contractor) pair. Same function for training and for the app."""
    req = set(req_skills)
    skills = set(contractor["skill_list"])
    job_type = job_type.strip().lower()
    return {
        "skill_overlap": len(req & skills) / max(len(req), 1),
        "same_location": float(job_location.strip().lower() == contractor["location_clean"]),
        "jobtype_match": float(job_type in contractor["jobtype_list"]),
        "is_emergency": float(job_type == "emergency"),
        "rating": float(contractor["Rating"]),
        "available": float(str(contractor["Availability"]).strip().lower() == "yes"),
    }


def hidden_logit(f: dict) -> float:
    """The made-up 'true' behaviour the labels are drawn from.

    Deliberately not a plain logistic formula: very high ratings get a bonus, and
    unavailable contractors almost never take emergency jobs. That way a linear model
    is not automatically the right answer, and the model comparison means something.
    """
    return (-1.0
            + 2.2 * f["skill_overlap"]
            + 1.0 * f["same_location"]
            + 0.6 * f["jobtype_match"]
            + 0.4 * (f["rating"] - 3.0)
            + 0.8 * (f["rating"] >= 4.5)
            + 1.0 * f["available"]
            - 2.0 * f["is_emergency"] * (1 - f["available"])
            - 0.6 * f["is_emergency"])


def build_training_data(contractors: pd.DataFrame, n_samples: int = 6000, seed: int = SEED) -> pd.DataFrame:
    """Labelled job offers: features -> accepted (1) / rejected (0).

    Each row keeps its ``ContractorID`` so the train/test split can keep every
    contractor on one side only.
    """
    rng = random.Random(seed)
    prep = prepare_contractors(contractors)
    records = []
    for _ in range(n_samples):
        row = prep.iloc[rng.randrange(len(prep))]
        own = row["skill_list"]
        if rng.random() < 0.6 and own:
            req = rng.sample(own, rng.randint(1, min(3, len(own))))
        else:
            req = rng.sample(SKILL_POOL, rng.randint(1, 3))
        loc = row["location_clean"] if rng.random() < 0.5 else rng.choice(LOCATION_POOL)
        job_type = rng.choice(JOBTYPE_POOL)

        f = build_features(row, req, loc, job_type)
        prob = 1 / (1 + np.exp(-hidden_logit(f)))
        f["accepted"] = int(rng.random() < prob)
        f["ContractorID"] = row["ContractorID"]
        records.append(f)
    return pd.DataFrame(records)
