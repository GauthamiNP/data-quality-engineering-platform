from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def click(app: AppTest, label: str) -> AppTest:
    app = next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    return app


@pytest.fixture
def app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return click(app, "Try the sample data")


def test_sample_to_results(app):
    assert app.metric[0].label == "Overall score"
    before = float(app.metric[0].value)
    app.session_state["go_to"] = "Repairs"
    app.run()
    assert not app.exception
    app = click(app, "Apply repairs")
    assert app.session_state["view"] == "Results"
    assert float(app.metric[0].value) > before
    assert len(app.session_state["files"]) == 9


def test_choices_survive_moving_between_views(app):
    app.session_state["go_to"] = "Repairs"
    app.run()
    menu = next(s for s in app.selectbox if s.key.endswith("duplicate_rows:"))
    menu.select("keep_last").run()
    for view in ("Rules", "Repairs"):
        app.session_state["go_to"] = view
        app.run()
        assert not app.exception
    menu = next(s for s in app.selectbox if s.key.endswith("duplicate_rows:"))
    assert menu.value == "keep_last"


def test_a_blank_fill_value_is_explained(app):
    app.session_state["go_to"] = "Repairs"
    app.run()
    next(s for s in app.selectbox if s.key.endswith("missing:email")).select("constant").run()
    app = click(app, "Apply repairs")
    assert "Give a value" in app.error[0].value


def test_rules_can_be_removed_and_suggested(app):
    app.session_state["go_to"] = "Rules"
    app.run()
    total = len(app.session_state["rules"])
    next(b for b in app.button if b.key == "remove-0").click().run()
    assert len(app.session_state["rules"]) == total - 1
    app = click(app, "Suggest rules")
    assert len(app.session_state["rules"]) > total
