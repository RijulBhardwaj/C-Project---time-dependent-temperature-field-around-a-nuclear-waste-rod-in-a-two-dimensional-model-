import math
import shutil
import subprocess

import numpy as np
import pytest

from waste_rod import Problem, solve, summarize, time_above, disc_field
from waste_rod import validation as V
from waste_rod.physics import PRESETS, build_problem, diffusivity_m2_per_yr, deposited_power_ratio
from waste_rod.plots import series_csv, field_csv, heatmap_animation
from waste_rod.solver import stable_dt, source_weights


def test_time_above_linear():
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 2.0, 0.0])
    assert time_above(t, y, 1.0) == pytest.approx(1.0)
    assert time_above(t, y, 5.0) == 0.0
    assert time_above(t, y, -1.0) == pytest.approx(2.0)


def test_ftcs_rejects_unstable_dt():
    p = Problem(1.0, 1.0, 1.0, 1.0, 10.0, 20, 1.0)
    with pytest.raises(ValueError):
        solve(p, "ftcs", n_steps=2)


def test_no_source_stays_at_equilibrium():
    p = Problem(1.0, 0.0, math.inf, 1.0, 10.0, 30, 5.0, T_init=15, T_bound=15)
    r = solve(p, "ftcs")
    assert np.allclose(r.u_final, 15) and r.tmax.max() == pytest.approx(15)


def test_ftcs_matches_implicit_when_converged():
    p = build_problem(power_w_per_m=500, half_life_yr=30, conductivity=3.0, heat_capacity_mj=2.2,
                      rod_radius=1.0, domain_radius=60, n_nodes=60, t_end_yr=20, T_init=10, T_bound=10)
    a = solve(p, "ftcs")
    b = solve(p, "implicit", n_steps=4000)
    assert np.abs(a.u_final - b.u_final).max() < 0.05
    assert abs(a.tmax.max() - b.tmax.max()) < 0.05


def test_power_conservation_volume_mode():
    p = Problem(1.0, 1.0, 1.0, 3.3, 50.0, 100, 1.0)
    assert deposited_power_ratio(p, source_weights(p)) == pytest.approx(1.0)


def test_source_weights_node_mode():
    p = Problem(1.0, 1.0, 1.0, 25.0, 100.0, 19, 1.0, source_mode="node")
    w = source_weights(p)
    assert w.sum() == 4 and w[:4].all()


def test_unit_conversion():
    # 1 W/m/K over 2 MJ/m3/K -> 5e-7 m2/s
    assert diffusivity_m2_per_yr(1.0, 2.0) == pytest.approx(5e-7 * 365.25 * 86400)
    p = build_problem(power_w_per_m=math.pi, half_life_yr=math.log(2), conductivity=1, heat_capacity_mj=1,
                      rod_radius=1, domain_radius=10, n_nodes=10, t_end_yr=1, T_init=0, T_bound=0)
    assert p.tau == pytest.approx(1.0) and p.q0 == pytest.approx(365.25 * 86400 / 1e6)


def test_presets_are_sane():
    for m in PRESETS.values():
        assert 0.5 < m.conductivity < 8 and 1 < m.heat_capacity < 3 and m.source


def test_gaussian_second_order():
    errs, hs = [], []
    for n in (29, 59, 119):
        e, h, _ = V.gaussian_error(n, "ftcs")
        errs.append(e); hs.append(h)
    assert all(o > 1.8 for o in V.observed_order(hs, errs)[1:])


def test_cn_time_order_two():
    res = V.gaussian_convergence()
    assert all(1.9 < o < 2.1 for o in res["implicit_CN_time_order"]["orders"])


def test_steady_state_volume_mode_second_order():
    res = V.steady_state_convergence()["volume"]
    assert res["orders"][-1] > 1.9
    assert res["rows"][-1]["max_error"] < 0.02 * res["rows"][-1]["ex_max"]


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None, reason="no C toolchain")
def test_matches_c_program():
    c = V.compare_with_c()
    assert c["py_cn_legacy_matrix_vs_c_original"] < 1e-7     # C prints 8 decimals
    assert c["py_cn_vs_c_fixed"] < 1e-7
    assert c["py_ftcs_auto_dt_vs_c_fixed"] < 2e-3
    assert c["c_peak_original"] < 0.5 * c["c_peak_fixed"]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="no gcc")
def test_c_compiles_warning_free(tmp_path):
    out = subprocess.run(["gcc", "-Wall", "-Wextra", "-std=c99", "-pedantic", "-o", str(tmp_path / "x"),
                          str(V.ROOT / "PSPPROJECT-1.c"), "-lm"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stderr == ""


def test_summary_and_exports():
    p = build_problem(power_w_per_m=800, half_life_yr=30, conductivity=3.5, heat_capacity_mj=2.1,
                      rod_radius=0.5, domain_radius=50, n_nodes=100, t_end_yr=50, T_init=15, T_bound=15)
    res = solve(p, "implicit", n_steps=500, probes=[2.0], n_snap=20)
    m = summarize(res, 60.0, 2.0)
    assert m["peak_T"] > 15 and 0 < m["peak_time"] <= 50
    assert m["peak_T_probe"] <= m["peak_T"] + 1e-9
    assert series_csv(res).splitlines()[0].startswith("time_yr,T_centre_C")
    assert len(field_csv(res).splitlines()) == p.n + 3
    fig = heatmap_animation(res, 60.0, 20.0)
    assert len(fig.frames) == 20
    ax, Z = disc_field(res.r, res.snap_u[-1], p.rb, p.T_bound, 60.0, 31)
    assert np.isnan(Z[0, 0])
