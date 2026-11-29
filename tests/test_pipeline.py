import numpy as np
import pytest

from contractor_matcher import evaluate, load_artifacts, save_artifacts
from contractor_matcher.pipeline import BASELINE_NAME, NN_NAME, choose_model


def test_no_contractor_in_both_sets(trained):
    assert trained.report["data"]["contractors_in_both_sets"] == 0


def test_all_models_beat_baseline(trained):
    tbm = trained.report["test_by_model"]
    for name in trained.models:
        assert tbm[name]["roc_auc"] > 0.8
        assert tbm[name]["balanced_accuracy"] > tbm[BASELINE_NAME]["balanced_accuracy"] + 0.2
        assert tbm[name]["brier"] < tbm[BASELINE_NAME]["brier"]
    assert tbm[BASELINE_NAME]["recall_reject"] == 0


def test_pytorch_model_is_included(trained):
    assert NN_NAME in trained.models
    assert 0.05 <= trained.thresholds[NN_NAME] <= 0.95


def test_choose_model_rule():
    cv = {"A": {"cv_roc_auc_mean": 0.880, "cv_roc_auc_se": 0.003},
          "B": {"cv_roc_auc_mean": 0.888, "cv_roc_auc_se": 0.004},
          "C": {"cv_roc_auc_mean": 0.890, "cv_roc_auc_se": 0.003}}
    assert choose_model(cv, preferred="B") == ("B", "C", ["B", "C"])    # tied -> preferred
    assert choose_model(cv, preferred="A") == ("C", "C", ["B", "C"])    # not tied -> best
    assert choose_model(cv, preferred=None) == ("C", "C", ["B", "C"])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_evaluate_with_one_class_does_not_crash():
    m = evaluate(np.ones(10, dtype=int), np.linspace(0.1, 0.9, 10), 0.5)
    assert m["roc_auc"] is None and m["confusion"]["tp"] == 5


def test_save_and_load_roundtrip(trained, tmp_path):
    save_artifacts(trained, tmp_path)
    models, thresholds, chosen, report = load_artifacts(tmp_path)
    assert set(models) == set(trained.models)
    assert thresholds == trained.thresholds and chosen == trained.chosen
    X = trained.extras["X_test"].iloc[:20]
    assert np.allclose(models[NN_NAME].predict_proba(X), trained.models[NN_NAME].predict_proba(X))
