"""Smoke tests for the Streamlit interface."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_on_sample_data():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "30"
    assert [t.label for t in at.tabs] == ["Overview", "Word map", "Flagged reviews", "All reviews"]


def test_column_guessing_handles_common_export_names():
    from main import guess_column

    cols = ["review_id", "Stars", "review_body", "date"]
    assert cols[guess_column(cols, "text")] == "review_body"
    assert cols[guess_column(cols, "rating")] == "Stars"
    assert cols[guess_column(cols, "id")] == "review_id"
    assert guess_column(["a", "b"], "id", -1) == -1
