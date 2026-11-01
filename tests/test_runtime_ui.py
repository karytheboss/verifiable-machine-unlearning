"""Verify that a UI submission reaches the durable store."""
import pytest


def test_permission_form_persists_and_reviewer_can_reject(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from app.runtime_ui import store
    monkeypatch.setenv("UNLEARNING_STATE", str(tmp_path / "ui.db"))
    store.clear()
    try:
        app = AppTest.from_string("from app.runtime_ui import permissions\npermissions()")
        app.run()
        app.text_input[0].set_value("Course reviewer")
        app.text_area[0].set_value("Simulated creator revocation")
        app.button[0].click().run()
        assert not app.exception
        assert store().snapshot()["requests"][0]["status"] == "submitted"
        review = AppTest.from_string("from app.runtime_ui import review\nreview()").run()
        review.text_input[0].set_value("Human reviewer")
        review.text_area[0].set_value("Reject before GPU processing")
        next(b for b in review.button if b.label == "Reject request").click().run()
        assert not review.exception
        assert store().snapshot()["requests"][0]["status"] == "rejected"
        assert store().snapshot()["active"] == "original"
    finally:
        store().engine.dispose()
        store.clear()
