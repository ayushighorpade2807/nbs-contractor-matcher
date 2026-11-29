"""ML pipeline: grouped split -> cross-validated model comparison -> threshold -> test -> final models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACT_DIR, FEATURE_COLS, METRICS_FILE, MODELS_FILE, SEED
from .torch_model import TorchMLPClassifier

BASELINE_NAME = "Baseline (always 'accept')"
NN_NAME = "Neural Network (PyTorch)"


def candidate_models() -> dict:
    """Candidate models, simplest first (the selection rule relies on this order)."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED),
        NN_NAME: TorchMLPClassifier(),
    }


def best_threshold(y_true, prob) -> float:
    """Threshold that maximises balanced accuracy (both classes count equally)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [balanced_accuracy_score(y_true, (prob >= t).astype(int)) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 2)


def evaluate(y_true, prob, threshold: float) -> dict:
    """Metrics that cover both classes, so always predicting 'accept' can't look good."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2     # ROC-AUC, AP and Brier need both classes
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 3) if both else None,
        "avg_precision_rejections": round(float(average_precision_score(1 - y_true, 1 - prob)), 3) if both else None,
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 3) if both else None,
        "accuracy": round(float(accuracy_score(y_true, pred)), 3),
        "f1_accept": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "recall_accept": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "recall_reject": round(float(recall_score(y_true, pred, pos_label=0, zero_division=0)), 3),
        "brier": round(float(brier_score_loss(y_true, prob)), 3) if both else None,
        "threshold": threshold,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def out_of_fold(model, X: pd.DataFrame, y, groups, n_folds: int = 5) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold probabilities and per-fold ROC-AUC; each contractor is in one fold only."""
    prob = np.zeros(len(y), dtype=float)
    fold_auc = []
    for tr, va in GroupKFold(n_splits=n_folds).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        prob[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_auc.append(roc_auc_score(y[va], prob[va]))
    return prob, fold_auc


def choose_model(cv_results: dict, preferred: str | None = NN_NAME) -> tuple[str, str, list[str]]:
    """Pick the app's default model. Returns (default, best by CV, models tied with the best).

    "Tied" = mean CV ROC-AUC within one standard error of the best. When several models are
    tied, their order can flip between library versions, so the default is the ``preferred``
    model (the PyTorch network) if it is among the tied ones, and the best model otherwise.
    """
    best = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc_mean"])
    cutoff = cv_results[best]["cv_roc_auc_mean"] - cv_results[best]["cv_roc_auc_se"]
    tied = [n for n in cv_results if cv_results[n]["cv_roc_auc_mean"] >= cutoff]
    default = preferred if preferred in tied else best
    return default, best, tied


@dataclass
class TrainResult:
    models: dict                 # name -> model fitted on all data (used by the app)
    thresholds: dict             # name -> threshold tuned on out-of-fold predictions over all data
    chosen: str
    report: dict
    extras: dict = field(default_factory=dict)   # test predictions etc. for the notebook


def train_and_evaluate(offers: pd.DataFrame, n_folds: int = 5, verbose: bool = True) -> TrainResult:
    """Run the full pipeline on the labelled job offers."""
    log = print if verbose else (lambda *a, **k: None)
    X, y, groups = offers[FEATURE_COLS], offers["accepted"].to_numpy(), offers["ContractorID"].to_numpy()

    # 1) hold out 20% of CONTRACTORS (not rows) for the final test
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]
    shared = set(groups[tr]) & set(groups[te])
    if shared:
        raise RuntimeError(f"{len(shared)} contractors are in both train and test")
    log(f"Offers: {len(offers):,}  accept rate {y.mean():.1%}  |  train contractors {len(set(g_tr))}, "
        f"test contractors {len(set(groups[te]))}, in both: 0")

    # 2) compare models with grouped cross-validation on the training contractors
    cv_results, oof = {}, {}
    log(f"\n{n_folds}-fold GroupKFold on training contractors:")
    for name, model in candidate_models().items():
        t = time.time()
        prob, fold_auc = out_of_fold(model, X_tr, y_tr, g_tr, n_folds)
        oof[name] = prob
        cv_results[name] = {
            "cv_roc_auc_mean": round(float(np.mean(fold_auc)), 4),
            "cv_roc_auc_std": round(float(np.std(fold_auc, ddof=1)), 4),
            "cv_roc_auc_se": round(float(np.std(fold_auc, ddof=1) / np.sqrt(n_folds)), 4),
            "seconds": round(time.time() - t, 1),
        }
        r = cv_results[name]
        log(f"  {name:<26s} ROC-AUC {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_se']:.3f} (SE)  [{r['seconds']}s]")
    chosen, best, tied = choose_model(cv_results)
    log(f"Best CV score: {best}  |  within one standard error of it: {', '.join(tied)}  |  app default: {chosen}")

    # 3) every model on the test set once, with a threshold tuned on its training OOF predictions
    test_by_model, test_prob = {}, {}
    for name, model in candidate_models().items():
        test_prob[name] = clone(model).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        test_by_model[name] = evaluate(y_te, test_prob[name], best_threshold(y_tr, oof[name]))
    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    test_by_model[BASELINE_NAME] = evaluate(y_te, baseline.predict_proba(X_te)[:, 1], 0.5)
    log("\nTest set (contractors never seen in training):")
    log(pd.DataFrame(test_by_model).T.drop(columns="confusion").to_string())

    calibration = {}
    for name, p in test_prob.items():
        obs, pred = calibration_curve(y_te, p, n_bins=8, strategy="quantile")
        calibration[name] = [{"predicted": round(float(a), 3), "observed": round(float(b), 3)}
                             for a, b in zip(pred, obs, strict=True)]

    # 4) final models for the app: fit on ALL data; thresholds from OOF predictions over all data,
    #    so each threshold belongs to a model trained the same way as the one the app uses
    log("\nFitting final models on all data ...")
    models, thresholds = {}, {}
    for name, model in candidate_models().items():
        prob_all, _ = out_of_fold(model, X, y, groups, n_folds)
        thresholds[name] = best_threshold(y, prob_all)
        models[name] = clone(model).fit(X, y)

    report = {
        "data": {
            "synthetic": True,
            "contractors": int(offers["ContractorID"].nunique()),
            "job_offers": len(offers),
            "accept_rate": round(float(y.mean()), 3),
            "train_contractors": len(set(g_tr)),
            "test_contractors": len(set(groups[te])),
            "test_offers": len(te),
            "contractors_in_both_sets": 0,
        },
        "features": FEATURE_COLS,
        "chosen_model": chosen,
        "best_cv_model": best,
        "tied_within_1se": tied,
        "cv": cv_results,
        "test_by_model": test_by_model,
        "calibration": calibration,
        "final_thresholds": thresholds,
        "note": ("Test metrics come from models trained on the training contractors only. "
                 "The app uses the same model types refitted on all data."),
    }
    extras = {"y_test": y_te, "test_prob": test_prob, "X_test": X_te}
    return TrainResult(models, thresholds, chosen, report, extras)


def save_artifacts(result: TrainResult, out_dir: Path | str = ARTIFACT_DIR) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": result.models, "thresholds": result.thresholds, "chosen": result.chosen,
                 "features": FEATURE_COLS}, out / MODELS_FILE)
    (out / METRICS_FILE).write_text(json.dumps(result.report, indent=2))
    return out


def load_artifacts(in_dir: Path | str = ARTIFACT_DIR) -> tuple[dict, dict, str, dict]:
    """Returns (models, thresholds, chosen model name, report)."""
    d = Path(in_dir)
    bundle = joblib.load(d / MODELS_FILE)
    if list(bundle["features"]) != FEATURE_COLS:
        raise ValueError("Saved models use different features; run `python train.py` again.")
    report = json.loads((d / METRICS_FILE).read_text())
    return bundle["models"], bundle["thresholds"], bundle["chosen"], report
