"""NBS Contractor Matcher: pick contractors for a job by location, availability and skills."""

from .data import (
                   build_features,
                   build_job_offers,
                   generate_contractors,
                   haversine_km,
                   load_dataset,
                   prepare_contractors,
                   save_dataset,
)
from .pipeline import TrainResult, evaluate, load_artifacts, save_artifacts, train_and_evaluate
from .ranking import JobRequest, MatchResult, select_contractors
from .skills import normalise_skills, split_and_clean

__version__ = "2.0.0"

__all__ = [
    "JobRequest", "MatchResult", "TrainResult", "build_features", "build_job_offers", "evaluate",
    "generate_contractors", "haversine_km", "load_artifacts", "load_dataset", "normalise_skills",
    "prepare_contractors", "save_artifacts", "save_dataset", "select_contractors", "split_and_clean",
    "train_and_evaluate",
]
