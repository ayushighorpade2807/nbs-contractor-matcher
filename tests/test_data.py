import pandas as pd
import pytest

from contractor_matcher.config import FEATURE_COLS
from contractor_matcher.data import build_features, build_training_data, generate_contractors, prepare_contractors


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate_contractors(50), generate_contractors(50))


def test_training_data_shape_and_labels():
    data = build_training_data(generate_contractors(40), n_samples=500)
    assert len(data) == 500
    assert set(FEATURE_COLS) <= set(data.columns)
    assert set(data["accepted"].unique()) <= {0, 1}
    assert data["skill_overlap"].between(0, 1).all()


def test_build_features_values():
    row = prepare_contractors(pd.DataFrame([{
        "ContractorID": "C001", "Name": "A", "Skills": "plumbing, tiling", "Location": "Cork",
        "Rating": 4.0, "JobTypesHandled": "repair", "Availability": "No"}])).iloc[0]
    f = build_features(row, ["plumbing", "roofing"], " CORK ", "Emergency")
    assert f == {"skill_overlap": 0.5, "same_location": 1.0, "jobtype_match": 0.0,
                 "is_emergency": 1.0, "rating": 4.0, "available": 0.0}


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        prepare_contractors(pd.DataFrame({"Name": ["x"]}))
