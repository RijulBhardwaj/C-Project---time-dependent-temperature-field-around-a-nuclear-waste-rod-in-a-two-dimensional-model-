import math

import numpy as np
import streamlit as st

from waste_rod import solve, summarize
from waste_rod.physics import PRESETS, build_problem, deposited_power_ratio, diffusivity_m2_per_yr
from waste_rod.plots import envelope_figure, field_csv, heatmap_animation, series_csv, series_figure
from waste_rod.solver import source_weights, stable_dt

MAX_FTCS_STEPS = 250_000

st.title("Waste Rod Thermal Simulator")
st.caption("How hot does the rock or backfill around a decaying heat source get over time, "
           "and does it exceed a safety limit?  Radially symmetric 2D model, constant properties, "
           "single-exponential heat decay.")

DEFAULTS = dict(mat="Granite (Forsmark, Sweden)", lam=3.55, rc=2.15, power=500.0, hl=30.0,
                ra=0.5, rb=200.0, n=400, tend=100.0, Ti=15.0, Tb=15.0, limit=100.0, probe=2.0,
                scheme="Auto", isteps=400, view=20.0)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    m = PRESETS[st.session_state["mat"]]
    st.session_state["lam"], st.session_state["rc"] = m.conductivity, m.heat_capacity


with st.sidebar:
    st.header("Parameters")
    st.selectbox("Material preset", list(PRESETS), key="mat", on_change=apply_preset,
                 help="Sets conductivity and heat capacity; you can still edit them below.")
    with st.form("params"):
        st.subheader("Source")
        st.slider("Rod power per metre at t=0 (W/m)", 10.0, 5000.0, step=10.0, key="power")
        st.slider("Decay half-life (yr)", 1.0, 200.0, step=1.0, key="hl")
        st.slider("Rod radius (m)", 0.05, 5.0, step=0.05, key="ra")
        st.subheader("Medium")
        st.slider("Thermal conductivity (W/m/K)", 0.3, 8.0, step=0.05, key="lam")
        st.slider("Volumetric heat capacity (MJ/m3/K)", 0.5, 4.0, step=0.05, key="rc")
        st.subheader("Domain and grid")
        st.slider("Domain radius, far boundary (m)", 10.0, 500.0, step=5.0, key="rb")
        st.slider("Grid nodes", 50, 1000, step=10, key="n")
        st.slider("Simulated time (yr)", 1.0, 1000.0, step=1.0, key="tend")
        st.subheader("Temperatures")
        st.slider("Initial temperature (deg C)", -10.0, 80.0, step=1.0, key="Ti")
        st.slider("Boundary temperature (deg C)", -10.0, 80.0, step=1.0, key="Tb")
        st.slider("Temperature limit (deg C)", 20.0, 300.0, step=5.0, key="limit")
        st.slider("Probe radius (m)", 0.0, 100.0, step=0.5, key="probe")
        st.slider("Heatmap view radius (m)", 1.0, 200.0, step=1.0, key="view")
        st.subheader("Numerics")
        st.selectbox("Scheme", ["Auto", "FTCS (explicit)", "Implicit Crank-Nicolson (sparse)"], key="scheme")
        st.slider("Implicit time steps", 50, 5000, step=50, key="isteps")
        st.form_submit_button("Run simulation", type="primary")

s = st.session_state


@st.cache_data(show_spinner="Solving...")
def run(power, hl, lam, rc, ra, rb, n, tend, Ti, Tb, scheme, isteps, probe):
    p = build_problem(power_w_per_m=power, half_life_yr=hl, conductivity=lam, heat_capacity_mj=rc,
                      rod_radius=ra, domain_radius=rb, n_nodes=n, t_end_yr=tend, T_init=Ti, T_bound=Tb)
    ftcs_steps = math.ceil(p.t_end / stable_dt(p.alpha, p.h))
    use = scheme
    if scheme == "Auto":
        use = "FTCS (explicit)" if ftcs_steps <= MAX_FTCS_STEPS else "Implicit Crank-Nicolson (sparse)"
    pr = round(min(probe, rb), 3)
    if use.startswith("FTCS"):
        if ftcs_steps > 2_000_000:
            raise ValueError(f"FTCS would need {ftcs_steps:,} steps; choose the implicit scheme or a coarser grid.")
        res = solve(p, "ftcs", probes=[pr])
    else:
        res = solve(p, "implicit", n_steps=isteps, probes=[pr])
    return p, res, ftcs_steps, pr


try:
    p, res, ftcs_steps, pr = run(s.power, s.hl, s.lam, s.rc, s.ra, s.rb, s.n, s.tend, s.Ti, s.Tb,
                                 s.scheme, s.isteps, s.probe)
except ValueError as e:
    st.error(str(e))
    st.stop()

m = summarize(res, s.limit, pr)
alpha = p.alpha
c1, c2, c3, c4 = st.columns(4)
c1.metric("Peak temperature", f"{m['peak_T']:.1f} C", help="Maximum over all radii and times")
c2.metric("Time of peak", f"{m['peak_time']:.2f} yr")
c3.metric("Time above limit (anywhere)", f"{m['time_above_anywhere']:.1f} yr",
          help="Time during which at least one point of the domain exceeds the limit")
c4.metric("Max radius above limit", f"{m['radius_exceeding']:.2f} m")
c5, c6, c7, c8 = st.columns(4)
c5.metric("Centre peak", f"{m['peak_T_centre']:.1f} C", f"at {m['peak_time_centre']:.2f} yr", delta_color="off")
c6.metric("Time above limit (centre)", f"{m['time_above_centre']:.1f} yr")
c7.metric(f"Probe r={pr:g} m peak", f"{m['peak_T_probe']:.1f} C", f"at {m['peak_time_probe']:.2f} yr", delta_color="off")
c8.metric("Time above limit (probe)", f"{m['time_above_probe']:.1f} yr")
if m["peak_T"] > s.limit:
    st.error(f"The limit of {s.limit:g} C is exceeded (peak {m['peak_T']:.1f} C).")
else:
    st.success(f"The limit of {s.limit:g} C is not exceeded (peak {m['peak_T']:.1f} C).")

notes = [f"Diffusivity alpha = lambda / (rho c) = {alpha:.1f} m2/yr ({alpha / 31557600:.2e} m2/s). "
         f"Scheme used: {'FTCS' if res.scheme == 'ftcs' else 'Crank-Nicolson'}, {res.steps:,} steps, dt = {res.dt:.3g} yr "
         f"(FTCS stability needs {ftcs_steps:,} steps)."]
ratio = deposited_power_ratio(p, res.source_weights)
if abs(ratio - 1) > 0.02:
    notes.append(f"Rod is not resolved by the grid (cell h = {p.h:.2f} m): deposited power is {ratio:.0%} of nominal. "
                 "Add nodes or enlarge the rod radius.")
if p.ra >= p.rb - p.h:
    st.warning("Rod radius is close to the domain radius.")
if math.sqrt(4 * alpha * p.t_end) > 0.5 * p.rb:
    notes.append(f"Heat diffuses about {math.sqrt(4 * alpha * p.t_end):.0f} m in the simulated time; the fixed-temperature "
                 f"boundary at {p.rb:g} m will cool the results. Increase the domain radius.")
for n_ in notes:
    st.info(n_)

st.subheader("Temperature field")
st.plotly_chart(heatmap_animation(res, s.limit, min(s.view, p.rb), start_time=m['peak_time']), width="stretch")
st.caption("Press Play or drag the slider. Cyan line = temperature limit. The 2D picture is the radial profile rotated about the rod axis.")

st.subheader("Temperature vs time")
st.plotly_chart(series_figure(res, s.limit, pr), width="stretch")
st.subheader("Radial profiles")
st.plotly_chart(envelope_figure(res, s.limit), width="stretch")

d1, d2 = st.columns(2)
d1.download_button("Download time series (CSV)", series_csv(res), "rod_timeseries.csv", "text/csv")
d2.download_button("Download radial fields (CSV)", field_csv(res), "rod_fields.csv", "text/csv")

with st.expander("Preset sources"):
    for mat in PRESETS.values():
        st.markdown(f"**{mat.name}**: lambda = {mat.conductivity} W/m/K, rho c = {mat.heat_capacity} MJ/m3/K. {mat.source}")
