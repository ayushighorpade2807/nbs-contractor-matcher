import numpy as np
import pytest

from contractor_matcher import load_artifacts, rank_contractors, save_artifacts, train_and_evaluate
from contractor_matcher.model import BASELINE_NAME, evaluate


@pytest.fixture(scope="module")
def trained():
    # small run so the tests stay fast
    return train_and_evaluate(n_contractors=120, n_samples=2000, verbose=False)


def test_no_contractor_leaks_between_train_and_test(trained):
    assert trained.report["data"]["contractors_in_both_sets"] == 0


def test_model_beats_baseline(trained):
    tbm = trained.report["test_by_model"]
    chosen = tbm[trained.report["chosen_model"]]
    assert chosen["roc_auc"] > 0.7
    assert chosen["balanced_accuracy"] > tbm[BASELINE_NAME]["balanced_accuracy"]
    assert chosen["brier"] < tbm[BASELINE_NAME]["brier"]


def test_evaluate_with_one_class_does_not_crash():
    m = evaluate(np.ones(10, dtype=int), np.linspace(0.1, 0.9, 10), 0.5)
    assert m["roc_auc"] is None
    assert m["confusion"]["tp"] == 5


def test_save_and_load_roundtrip(trained, tmp_path):
    save_artifacts(trained, tmp_path)
    _, threshold, report, contractors = load_artifacts(tmp_path)
    assert threshold == trained.threshold
    assert report["chosen_model"] == trained.report["chosen_model"]
    assert len(contractors) == len(trained.contractors)


def test_ranking_is_sorted_and_hides_unavailable(trained):
    table, _ = rank_contractors(trained.model, trained.contractors, "plumbing, tiling",
                                "Dublin", "repair", top_k=10, threshold=trained.threshold)
    assert 0 < len(table) <= 10
    assert (table["Available"] == "Yes").all()
    assert table["Rank score"].is_monotonic_decreasing


def test_ranking_reports_corrections(trained):
    _, messages = rank_contractors(trained.model, trained.contractors, "plumbng, xyz",
                                   "Cork", "repair")
    text = " ".join(messages)
    assert "'plumbng' as 'plumbing'" in text and "'xyz'" in text


@pytest.mark.parametrize("args, msg", [
    (("", "Dublin", "repair"), "at least one skill"),
    (("tiling", "Paris", "repair"), "location"),
    (("tiling", "Dublin", "demolition"), "job type"),
])
def test_bad_input_raises(trained, args, msg):
    with pytest.raises(ValueError, match=msg):
        rank_contractors(trained.model, trained.contractors, *args)
