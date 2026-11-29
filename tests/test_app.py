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


def test_app_builds_and_model_card_renders(tmp_path):
    app = _load_app()
    model, threshold, report, contractors = app.load_or_train(tmp_path)
    assert "Synthetic data" in app.model_card_md(report, threshold)
    assert app.build_demo(model, threshold, report, contractors) is not None
