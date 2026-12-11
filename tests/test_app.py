"""Smoke test: the Streamlit app renders without exceptions and has the new evaluation controls."""
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from luna_eval.db import Database

APP = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")


def test_app_renders(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNA_EVAL_DB", str(tmp_path / "t.db"))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 3


def test_evaluation_area(tmp_path, monkeypatch):
    path = str(tmp_path / "t.db")
    monkeypatch.setenv("LUNA_EVAL_DB", path)
    st.cache_resource.clear()
    db = Database(path); a = db.upsert_agent("A", ""); b = db.upsert_agent("B", "")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    heads = [s.value for s in at.tabs[2].subheader]
    assert heads.index("Compare multiple agents") < heads.index("Evaluate one agent")
    assert not at.radio                                           # synthetic / luna_real selector removed
    assert "SDS metrics" not in heads and "SDS Metrics" not in heads
    ms = at.multiselect(key="cmp_agents")
    cmp_btn = next(b for b in at.button if b.label == "Compare agents")
    assert cmp_btn.disabled                                       # needs two agents
    ms.select(a).select(b); at.run()
    assert not next(b for b in at.button if b.label == "Compare agents").disabled
    assert [b.label for b in at.button if b.label == "Run evaluation"]
    assert len(at.get("file_uploader")) == 7                      # golden + a test-run and a judge uploader for each of 3 variants