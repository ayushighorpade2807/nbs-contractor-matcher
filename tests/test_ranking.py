import pytest

from contractor_matcher import JobRequest, select_contractors
from contractor_matcher.pipeline import NN_NAME
from contractor_matcher.ranking import RESULT_COLUMNS, likelihood_label


@pytest.fixture
def nn(trained):
    return trained.models[NN_NAME], trained.thresholds[NN_NAME]


def test_filters_are_respected(nn, small_data):
    model, thr = nn
    job = JobRequest("plumbing, tiling", "Dublin", "repair", max_distance_km=50, needed_within_days=3,
                     only_handles_job_type=True, top_k=50)
    res = select_contractors(model, small_data[0], job, thr)
    assert list(res.table.columns) == RESULT_COLUMNS
    c = res.candidates
    assert (c["distance_km"] <= 50).all() and (c["days_until_free"] <= 3).all()
    assert (c["jobtype_match"] == 1).all() and (c["skill_overlap"] > 0).all()
    assert res.table["Score"].is_monotonic_decreasing


def test_free_now_filter(nn, small_data):
    job = JobRequest(["roofing"], "Galway", "emergency", max_distance_km=300, needed_within_days=0)
    res = select_contractors(*nn[:1], small_data[0], job, nn[1])
    assert (res.table["Free in (days)"] == 0).all()


def test_corrections_and_no_match_messages(nn, small_data):
    job = JobRequest("plumbng, xyz", "Cork", "repair", max_distance_km=5, needed_within_days=0)
    res = select_contractors(nn[0], small_data[0], job, nn[1])
    text = " ".join(res.messages)
    assert "'plumbng' as 'plumbing'" in text and "'xyz'" in text


@pytest.mark.parametrize("job, msg", [
    (JobRequest("", "Dublin", "repair"), "at least one skill"),
    (JobRequest("tiling", "Paris", "repair"), "location"),
    (JobRequest("tiling", "Dublin", "demolition"), "job type"),
    (JobRequest("tiling", "Dublin", "repair", max_distance_km=0), "Distance"),
])
def test_bad_input_raises(nn, small_data, job, msg):
    with pytest.raises(ValueError, match=msg):
        select_contractors(nn[0], small_data[0], job, nn[1])


def test_likelihood_labels():
    assert list(likelihood_label([0.9, 0.6, 0.3], 0.73)) == ["High", "Medium", "Low"]
    assert list(likelihood_label([0.45, 0.3], 0.4)) == ["High", "Low"]
