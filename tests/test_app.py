import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]


def _load_app():
    spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["app"] = module
    spec.loader.exec_module(module)
    return module


def test_app_builds_and_search_works(trained, small_data, tmp_path):
    from contractor_matcher import save_artifacts
    from contractor_matcher.pipeline import NN_NAME
    app = _load_app()
    save_artifacts(trained, tmp_path)
    contractors = small_data[0]
    demo = app.build_demo(trained.models, trained.thresholds, trained.chosen, trained.report, contractors)
    assert demo is not None
    assert "Synthetic data" in app.model_card_md(trained.report, trained.thresholds)
    prep = app.prepare_contractors(contractors)
    fig = app.job_map(prep, prep.head(10), prep.head(3), "dublin", 60)
    assert fig is not None
    assert NN_NAME in trained.models
