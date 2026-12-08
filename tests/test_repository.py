import pathlib

import pytest
from streamlit.testing.v1 import AppTest

from waste_rod import repository as rp

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_decay_coefficients_sum_to_one_and_power0():
    for p in (1545.3, 1700.0, 1837.3):
        assert rp.decay_coefficients(p).sum() == pytest.approx(1.0, abs=1e-9)
        assert rp.power_curve([0.0], p)[0] == pytest.approx(p)
    assert rp.power_curve([30.0, 100.0], 1700.0)[1] < rp.power_curve([30.0], 1700.0)[0]


def test_peak_decreases_with_spacing_and_conductivity():
    r = rp.Repo()
    assert rp.peak_temperature(5.0, r)[0] > rp.peak_temperature(8.0, r)[0]
    assert rp.peak_temperature(6.0, rp.Repo(rock_k=2.4))[0] > rp.peak_temperature(6.0, rp.Repo(rock_k=3.6))[0]


def test_single_canister_limit_is_large_spacing():
    # far apart: only own canister + buffer drop; temperature approaches that value
    far = rp.peak_temperature(60.0, rp.Repo(tunnel_spacing=200.0))[0]
    near = rp.peak_temperature(6.0, rp.Repo())[0]
    assert 40.0 < far < near


@pytest.mark.parametrize("b", rp.BENCHMARKS)
def test_published_skb_benchmarks(b):
    val = (rp.peak_temperature(b["spacing"], b["repo"])[0] if b["kind"] == "temperature"
           else rp.min_spacing(b["repo"]))
    assert abs(val - b["published"]) <= b["tol"]


def test_min_spacing_meets_threshold_and_errors():
    r = rp.Repo()
    s = rp.min_spacing(r)
    assert rp.peak_temperature(s, r)[0] == pytest.approx(r.threshold, abs=0.1)
    with pytest.raises(ValueError):
        rp.min_spacing(rp.Repo(power=6000.0))


def test_time_grid_convergence():
    a = rp.peak_temperature(7.0, rp.Repo(dt=0.25))[0]
    b = rp.peak_temperature(7.0, rp.Repo(dt=0.125))[0]
    assert abs(a - b) < 0.2


def test_plan_view_shape_and_peak_near_canisters():
    x, y, F, xy = rp.plan_view(7.0, rp.Repo(), 15, 3, 5, res=40)
    assert F.shape == (len(y), len(x)) and F.max() > rp.Repo().t_init + 10
    assert len(xy) == 15


def test_repository_page():
    at = AppTest.from_file(str(ROOT / "app_pages/repository.py"), default_timeout=180).run()
    assert not at.exception
    assert any(m.label == "Minimum canister spacing" for m in at.metric)
    at.slider(key="rp_tunnel").set_value(25.0).run()
    assert not at.exception
