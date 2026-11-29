"""Synthetic contractor directory, features and labelled job offers.

No real contractor or acceptance data was available, so everything here is generated.
Towns and their coordinates are real; contractors, ratings and decisions are invented.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONTRACTORS_CSV, DATA_DIR, JOBTYPE_POOL, LOCATION_POOL, OFFERS_CSV, SEED, SKILL_POOL, TOWNS
from .skills import split_and_clean

REQUIRED_COLUMNS = ["ContractorID", "Name", "Skills", "Town", "Latitude", "Longitude", "Rating",
                    "YearsExperience", "JobTypesHandled", "DaysUntilFree"]

_SURNAMES = ["Murphy", "Kelly", "Byrne", "Ryan", "O'Brien", "Walsh", "O'Sullivan", "Doyle", "McCarthy",
             "Gallagher", "O'Connor", "Kennedy", "Lynch", "Murray", "Quinn", "Moore", "McLoughlin",
             "Carroll", "Connolly", "Daly", "Brennan", "Burke", "Collins", "Campbell", "Clarke",
             "Johnston", "Hughes", "Farrell", "Fitzgerald", "Brown", "Martin", "Maguire", "Nolan",
             "Flynn", "Thompson", "Callaghan", "O'Donnell", "Duffy", "Mahony", "Boyle", "Healy"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on scalars or numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def generate_contractors(n: int = 500, seed: int = SEED) -> pd.DataFrame:
    """Synthetic contractor directory. Contractors are based in or near one of the towns."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        town = rng.choice(LOCATION_POOL)
        lat, lon = TOWNS[town]
        skills = rng.sample(SKILL_POOL, rng.randint(2, 5))
        years = rng.randint(1, 35)
        # experienced contractors tend to be rated a little higher
        rating = min(5.0, max(2.5, rng.gauss(3.4 + 0.03 * years, 0.55)))
        rows.append({
            "ContractorID": f"C{i + 1:04d}",
            "Name": f"{rng.choice(_SURNAMES)} {skills[0].replace('_', ' ').title()}",
            "Skills": ", ".join(skills),
            "Town": town.title(),
            "Latitude": round(lat + rng.uniform(-0.06, 0.06), 4),   # within ~6 km of the town
            "Longitude": round(lon + rng.uniform(-0.09, 0.09), 4),
            "Rating": round(rating, 2),
            "YearsExperience": years,
            "JobTypesHandled": ", ".join(rng.sample(JOBTYPE_POOL, rng.randint(1, 4))),
            "DaysUntilFree": 0 if rng.random() < 0.55 else rng.randint(1, 30),
            "HourlyRateEUR": rng.randrange(35, 90, 5),
        })
    df = pd.DataFrame(rows)
    df["Name"] = df["Name"] + " (" + df["ContractorID"] + ")"   # names stay unique
    return df


def prepare_contractors(df: pd.DataFrame) -> pd.DataFrame:
    """Check the directory has the needed columns and add cleaned helper columns."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Contractor directory is missing columns: {missing}")
    out = df.copy().reset_index(drop=True)
    out["skill_list"] = out["Skills"].apply(split_and_clean)
    out["jobtype_list"] = out["JobTypesHandled"].apply(split_and_clean)
    return out


def build_features(prep: pd.DataFrame, req_skills, job_town: str, job_type: str) -> pd.DataFrame:
    """Features for one job against every contractor in ``prep`` (vectorised).

    The same function is used to build training data and in the app.
    """
    req = set(req_skills)
    job_type = job_type.strip().lower()
    lat, lon = TOWNS[job_town.strip().lower()]
    return pd.DataFrame({
        "skill_overlap": [len(req & set(s)) / max(len(req), 1) for s in prep["skill_list"]],
        "distance_km": haversine_km(prep["Latitude"].to_numpy(), prep["Longitude"].to_numpy(), lat, lon),
        "days_until_free": prep["DaysUntilFree"].astype(float).to_numpy(),
        "jobtype_match": [float(job_type in jt) for jt in prep["jobtype_list"]],
        "is_emergency": float(job_type == "emergency"),
        "rating": prep["Rating"].astype(float).to_numpy(),
        "years_experience": prep["YearsExperience"].astype(float).to_numpy(),
    }, index=prep.index)


def hidden_logit(f: pd.DataFrame) -> np.ndarray:
    """The made-up 'true' behaviour that decides whether a contractor accepts an offer.

    Deliberately non-linear, so the model comparison means something:
      * strong preference for local work that fades with distance, plus a cost per km
      * a bonus for top-rated contractors
      * emergencies: contractors who aren't free right now, or are far away, mostly refuse
    """
    d = f["distance_km"]
    return (-0.6
            + 2.4 * f["skill_overlap"]
            + 1.6 * np.exp(-d / 35.0)
            - 0.008 * d
            + 0.6 * f["jobtype_match"]
            + 0.4 * (f["rating"] - 3.0)
            + 0.7 * (f["rating"] >= 4.5)
            + 0.2 * np.log1p(f["years_experience"])
            - 0.06 * f["days_until_free"]
            - f["is_emergency"] * (0.5 + 2.2 * (f["days_until_free"] > 0) + 0.012 * d)).to_numpy()


def build_job_offers(contractors: pd.DataFrame, n_offers: int = 12000, seed: int = SEED) -> pd.DataFrame:
    """Labelled job offers: one row per (job, contractor offered it), accepted = 1 / 0.

    Each row keeps its ``ContractorID`` so the train/test split can keep every
    contractor on one side only.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    prep = prepare_contractors(contractors)
    idx, reqs, towns, types = [], [], [], []
    for _ in range(n_offers):
        i = rng.randrange(len(prep))
        own = prep.at[i, "skill_list"]
        if rng.random() < 0.6:     # most offers ask for skills the contractor has
            req = rng.sample(own, rng.randint(1, min(3, len(own))))
        else:
            req = rng.sample(SKILL_POOL, rng.randint(1, 3))
        idx.append(i)
        reqs.append(req)
        towns.append(prep.at[i, "Town"].lower() if rng.random() < 0.4 else rng.choice(LOCATION_POOL))
        types.append(rng.choice(JOBTYPE_POOL))

    c = prep.iloc[idx].reset_index(drop=True)
    job_lat = np.array([TOWNS[t][0] for t in towns])
    job_lon = np.array([TOWNS[t][1] for t in towns])
    offers = pd.DataFrame({
        "OfferID": [f"J{j + 1:05d}" for j in range(n_offers)],
        "ContractorID": c["ContractorID"],
        "JobTown": [t.title() for t in towns],
        "JobType": types,
        "RequiredSkills": [", ".join(r) for r in reqs],
        "skill_overlap": [len(set(r) & set(s)) / len(r) for r, s in zip(reqs, c["skill_list"], strict=True)],
        "distance_km": haversine_km(c["Latitude"].to_numpy(), c["Longitude"].to_numpy(), job_lat, job_lon),
        "days_until_free": c["DaysUntilFree"].astype(float),
        "jobtype_match": [float(t in jt) for t, jt in zip(types, c["jobtype_list"], strict=True)],
        "is_emergency": [float(t == "emergency") for t in types],
        "rating": c["Rating"].astype(float),
        "years_experience": c["YearsExperience"].astype(float),
    })
    prob = 1 / (1 + np.exp(-hidden_logit(offers)))
    offers["accepted"] = (np_rng.random(n_offers) < prob).astype(int)
    offers["distance_km"] = offers["distance_km"].round(2)
    return offers


def save_dataset(contractors: pd.DataFrame, offers: pd.DataFrame, data_dir: Path | str = DATA_DIR) -> Path:
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    contractors.to_csv(d / CONTRACTORS_CSV, index=False)
    offers.to_csv(d / OFFERS_CSV, index=False)
    return d


def load_dataset(data_dir: Path | str = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the CSVs in ``data_dir``; generate and save them first if they are missing."""
    d = Path(data_dir)
    if not ((d / CONTRACTORS_CSV).exists() and (d / OFFERS_CSV).exists()):
        contractors = generate_contractors()
        save_dataset(contractors, build_job_offers(contractors), d)
    return pd.read_csv(d / CONTRACTORS_CSV), pd.read_csv(d / OFFERS_CSV)

