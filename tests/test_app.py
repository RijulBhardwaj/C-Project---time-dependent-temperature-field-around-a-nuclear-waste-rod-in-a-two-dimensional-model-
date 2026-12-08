import pathlib

from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _run(path, **kw):
    at = AppTest.from_file(str(ROOT / path), default_timeout=120).run()
    assert not at.exception, at.exception
    return at


def test_entry_point_boots():
    at = _run("streamlit_app.py")
    assert at.title[0].value == "Waste Rod Thermal Simulator"


def test_simulator_interaction():
    at = _run("app_pages/simulator.py")
    labels = [m.label for m in at.metric]
    assert "Peak temperature" in labels
    at.selectbox(key="mat").select("Salt rock (intact halite)").run()
    assert at.session_state["lam"] == 5.4
    at.slider(key="power").set_value(2000.0)
    at.slider(key="limit").set_value(40.0)
    at.slider(key="n").set_value(100)
    at.slider(key="tend").set_value(20.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("exceeded" in e.value for e in at.error)


def test_validation_page():
    at = _run("app_pages/validation_page.py")
    assert at.title[0].value == "Validation"
    assert len(at.dataframe) >= 4
