"""Smoke test: the Streamlit app renders without exceptions."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNA_EVAL_DB", str(tmp_path / "t.db"))
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 3
