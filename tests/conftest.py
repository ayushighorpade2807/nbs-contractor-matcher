import pytest

from contractor_matcher import build_job_offers, generate_contractors, train_and_evaluate


@pytest.fixture(scope="session")
def small_data():
    contractors = generate_contractors(150)
    return contractors, build_job_offers(contractors, 3000)


@pytest.fixture(scope="session")
def trained(small_data):
    """A quick, small training run shared by the tests (3 folds, small data)."""
    return train_and_evaluate(small_data[1], n_folds=3, verbose=False)
