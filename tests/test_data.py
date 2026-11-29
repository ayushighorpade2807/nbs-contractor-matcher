import numpy as np
import pandas as pd
import pytest

from contractor_matcher import build_features, haversine_km, prepare_contractors
from contractor_matcher.config import FEATURE_COLS, TOWNS


def test_haversine_known_distance():
    (lat1, lon1), (lat2, lon2) = TOWNS["dublin"], TOWNS["cork"]
    assert 215 < haversine_km(lat1, lon1, lat2, lon2) < 225      # Dublin–Cork is ~220 km in a straight line
    assert haversine_km(lat1, lon1, lat1, lon1) == pytest.approx(0)


def test_generation_is_reproducible(small_data):
    from contractor_matcher import generate_contractors
    pd.testing.assert_frame_equal(generate_contractors(150), small_data[0])


def test_offers_are_clean(small_data):
    contractors, offers = small_data
    assert offers.notna().all().all()
    assert set(offers["accepted"]) == {0, 1}
    assert offers["skill_overlap"].between(0, 1).all()
    assert (offers["distance_km"] >= 0).all()
    assert set(offers["ContractorID"]) <= set(contractors["ContractorID"])
    assert 0.55 < offers["accepted"].mean() < 0.9


def test_build_features_values():
    prep = prepare_contractors(pd.DataFrame([{
        "ContractorID": "C1", "Name": "A", "Skills": "plumbing, tiling", "Town": "Cork",
        "Latitude": TOWNS["cork"][0], "Longitude": TOWNS["cork"][1], "Rating": 4.0, "YearsExperience": 10,
        "JobTypesHandled": "repair", "DaysUntilFree": 3}]))
    f = build_features(prep, ["plumbing", "roofing"], " CORK ", "Emergency").iloc[0]
    assert list(f.index) == FEATURE_COLS
    assert f["skill_overlap"] == 0.5
    assert f["distance_km"] == pytest.approx(0, abs=1e-6)
    assert (f["days_until_free"], f["jobtype_match"], f["is_emergency"]) == (3, 0, 1)
    assert np.isclose(f["rating"], 4.0)


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        prepare_contractors(pd.DataFrame({"Name": ["x"]}))
