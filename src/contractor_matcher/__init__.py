"""NBS Contractor Matcher: rank contractors for a job by how likely they are to accept it."""

from .data import build_features, build_training_data, generate_contractors, prepare_contractors
from .model import TrainResult, evaluate, load_artifacts, save_artifacts, train_and_evaluate
from .ranking import rank_contractors
from .skills import normalise_skills, split_and_clean

__version__ = "1.0.0"

__all__ = [
    "build_features", "build_training_data", "evaluate", "generate_contractors",
    "load_artifacts", "normalise_skills", "prepare_contractors", "rank_contractors",
    "save_artifacts", "split_and_clean", "train_and_evaluate", "TrainResult",
]
