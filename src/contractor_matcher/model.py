"""Model comparison, threshold tuning, evaluation and saving/loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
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

from .config import ARTIFACT_DIR, CONTRACTORS_FILE, FEATURE_COLS, METRICS_FILE, MODEL_FILE, SEED
from .data import build_training_data, generate_contractors

BASELINE_NAME = "Baseline (always 'accept')"


@dataclass
class TrainResult:
    model: ClassifierMixin
    threshold: float
    report: dict
    contractors: pd.DataFrame
    data: pd.DataFrame


def candidate_models() -> dict[str, ClassifierMixin]:
    """Candidate models, simplest first (the selection rule relies on this order)."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED),
    }


def best_threshold(y_true, prob) -> float:
    """Threshold that maximises balanced accuracy (both classes count equally)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [balanced_accuracy_score(y_true, (prob >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, prob, threshold: float) -> dict:
    """Metrics that cover both classes, so always predicting 'accept' can't look good."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2   # ROC-AUC / AP are undefined otherwise
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 3) if both_classes else None,
        "avg_precision_rejections": (round(float(average_precision_score(1 - y_true, 1 - prob)), 3)
                                     if both_classes else None),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 3),
        "accuracy": round(float(accuracy_score(y_true, pred)), 3),
        "f1_accept": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "recall_accept": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "recall_reject": round(float(recall_score(y_true, pred, pos_label=0, zero_division=0)), 3),
        "brier": round(float(brier_score_loss(y_true, prob)), 3),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _out_of_fold(model, X, y, groups, cv) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold probabilities and per-fold ROC-AUC, with each contractor in one fold only."""
    prob = np.zeros(len(y), dtype=float)
    fold_auc = []
    for tr, va in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        prob[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_auc.append(roc_auc_score(y[va], prob[va]))
    return prob, fold_auc


def train_and_evaluate(n_contractors: int = 300, n_samples: int = 6000, n_folds: int = 5,
                       verbose: bool = True) -> TrainResult:
    """Full pipeline: data -> grouped split -> CV model choice -> threshold -> test -> final fit."""
    contractors = generate_contractors(n=n_contractors)
    data = build_training_data(contractors, n_samples=n_samples)
    X, y, groups = data[FEATURE_COLS], data["accepted"].to_numpy(), data["ContractorID"].to_numpy()

    # 1) hold out 20% of CONTRACTORS (not rows) for the final test
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(split.split(X, y, groups))
    X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]
    shared = set(groups[tr]) & set(groups[te])
    if shared:
        raise RuntimeError(f"{len(shared)} contractors are in both train and test")

    # 2) compare models with GroupKFold on the training contractors only
    cv = GroupKFold(n_splits=n_folds)
    cv_results, oof = {}, {}
    for name, model in candidate_models().items():
        prob, fold_auc = _out_of_fold(model, X_tr, y_tr, g_tr, cv)
        cv_results[name] = {"cv_roc_auc_mean": round(float(np.mean(fold_auc)), 3),
                            "cv_roc_auc_std": round(float(np.std(fold_auc)), 3)}
        oof[name] = prob

    # Simplest model whose mean CV score is within one SD of the best (models are simplest first)
    top = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc_mean"])
    cutoff = cv_results[top]["cv_roc_auc_mean"] - cv_results[top]["cv_roc_auc_std"]
    chosen = next(n for n in cv_results if cv_results[n]["cv_roc_auc_mean"] >= cutoff)

    # 3) threshold from out-of-fold training predictions (the test set stays untouched)
    threshold = best_threshold(y_tr, oof[chosen])

    # 4) every model (and the baseline) on the test set, once
    test_by_model, test_prob = {}, {}
    for name, m in candidate_models().items():
        p = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        test_prob[name] = p
        test_by_model[name] = evaluate(y_te, p, best_threshold(y_tr, oof[name]))
    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    test_by_model[BASELINE_NAME] = evaluate(y_te, baseline.predict_proba(X_te)[:, 1], 0.5)

    # calibration: within groups of similar predictions, does the predicted chance
    # match how often those offers were really accepted?
    observed, predicted = calibration_curve(y_te, test_prob[chosen], n_bins=5, strategy="quantile")
    calibration = [{"predicted": round(float(p), 3), "observed": round(float(o), 3)}
                   for p, o in zip(predicted, observed, strict=True)]

    # 5) final model for the app: refit the chosen model on ALL data
    final_model = candidate_models()[chosen].fit(X, y)

    report = {
        "data": {
            "synthetic": True,
            "contractors": int(n_contractors),
            "job_offers": int(n_samples),
            "accept_rate": round(float(y.mean()), 3),
            "train_contractors": int(len(set(g_tr))),
            "test_contractors": int(len(set(groups[te]))),
            "contractors_in_both_sets": len(shared),
        },
        "chosen_model": chosen,
        "best_cv_model": top,
        "threshold": round(threshold, 2),
        "cv": cv_results,
        "test": test_by_model[chosen],
        "calibration": calibration,
        "test_by_model": test_by_model,
        "features": FEATURE_COLS,
    }

    if verbose:
        print_report(report)
    return TrainResult(final_model, round(threshold, 2), report, contractors, data)


def print_report(report: dict) -> None:
    d = report["data"]
    print(f"Accept rate: {d['accept_rate']:.1%}  |  contractors in both train and test: "
          f"{d['contractors_in_both_sets']}")
    print("\n5-fold GroupKFold ROC-AUC (training contractors):")
    for n, r in report["cv"].items():
        print(f"  {n:<20s} {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f}")
    print(f"\nBest CV score: {report['best_cv_model']}  |  chosen (simplest within 1 SD): "
          f"{report['chosen_model']}  |  threshold {report['threshold']:.2f}")
    print("\nTest set (unseen contractors):")
    print(pd.DataFrame(report["test_by_model"]).T.drop(columns="confusion").to_string())


def save_artifacts(result: TrainResult, out_dir: Path | str = ARTIFACT_DIR) -> Path:
    """Save the model (with its threshold and feature list), the metrics and the directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "threshold": result.threshold, "features": FEATURE_COLS},
                out / MODEL_FILE)
    (out / METRICS_FILE).write_text(json.dumps(result.report, indent=2))
    result.contractors.to_csv(out / CONTRACTORS_FILE, index=False)
    return out


def load_artifacts(in_dir: Path | str = ARTIFACT_DIR):
    """Load what `save_artifacts` wrote. Returns (model, threshold, report, contractors)."""
    d = Path(in_dir)
    bundle = joblib.load(d / MODEL_FILE)
    if list(bundle["features"]) != FEATURE_COLS:
        raise ValueError("Saved model was trained on different features; run `python train.py` again.")
    report = json.loads((d / METRICS_FILE).read_text())
    contractors = pd.read_csv(d / CONTRACTORS_FILE)
    return bundle["model"], float(bundle["threshold"]), report, contractors
