"""Smoke tests that run every page of the app headlessly with Streamlit's AppTest."""

import pytest
from streamlit.testing.v1 import AppTest

from core import data

PAGES = ["views/data_explorer.py", "views/clustering.py", "views/nn_playground.py",
         "views/pathfinding.py", "views/route_optimization.py", "views/reinforcement.py", "views/automl.py"]


def _no_errors(at):
    assert not at.exception, [e.value for e in at.exception]


def test_home_loads():
    _no_errors(AppTest.from_file("../app.py", default_timeout=120).run())


@pytest.mark.parametrize("page", PAGES)
def test_page_loads(page):
    at = AppTest.from_file("../app.py", default_timeout=300)
    at.switch_page(page)
    _no_errors(at.run())


@pytest.mark.parametrize("dataset", list(data.BUILTIN))
def test_automl_full_flow(dataset):
    at = AppTest.from_file("../app.py", default_timeout=600)
    at.switch_page("views/automl.py")
    at.run()
    at.selectbox(key="ds_name").set_value(dataset).run()
    next(b for b in at.button if "Train and compare" in b.label).click().run()
    _no_errors(at)
    for label in ["Compute feature importance", "Plot learning curve", "Predict"]:
        next(b for b in at.button if b.label == label).click().run()
        _no_errors(at)
    assert any(s.value.startswith("Prediction") for s in at.success)
