
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from waste_rod import repository as rp

st.title("Repository layout: canister spacing")
st.caption("How far apart must canisters be so the canister surface stays below the design limit? "
           "KBS-3V analytical superposition of heat sources (SKB TR-03-09 method), 7-exponential decay-heat fit.")

PRESETS = {
    "Forsmark (SKB TR-03-09, section 11)": dict(power=1700.0, rock_k=3.0, rock_c=2.08, buffer_k=1.0, t_init=12.0,
                                                tunnel=40.0, limit=100.0, margin=20.0),
    "Aberg-type (1625 W, 2.8 W/m/K, 15 C)": dict(power=1625.0, rock_k=2.8, rock_c=2.08, buffer_k=1.0, t_init=15.0,
                                                 tunnel=40.0, limit=100.0, margin=20.0),
    "EPR canister (1830 W, Posiva)": dict(power=1830.0, rock_k=3.0, rock_c=2.08, buffer_k=1.0, t_init=12.0,
                                          tunnel=40.0, limit=100.0, margin=20.0),
}


def apply_preset():
    for k, v in PRESETS[st.session_state["rp_preset"]].items():
        st.session_state["rp_" + k] = v


if "rp_power" not in st.session_state:
    st.session_state["rp_preset"] = next(iter(PRESETS))
    apply_preset()

with st.sidebar:
    st.header("Repository parameters")
    st.selectbox("Preset", list(PRESETS), key="rp_preset", on_change=apply_preset)
    st.slider("Canister power at deposition (W)", 1000.0, 2500.0, step=10.0, key="rp_power")
    st.slider("Rock conductivity (W/m/K)", 1.5, 5.0, step=0.05, key="rp_rock_k")
    st.slider("Rock heat capacity (MJ/m3/K)", 1.5, 3.0, step=0.02, key="rp_rock_c")
    st.slider("Bentonite conductivity (W/m/K)", 0.6, 1.5, step=0.05, key="rp_buffer_k")
    st.slider("Undisturbed rock temperature (C)", 5.0, 40.0, step=0.5, key="rp_t_init")
    st.slider("Tunnel spacing (m)", 15.0, 80.0, step=1.0, key="rp_tunnel")
    st.slider("Canister surface limit (C)", 70.0, 130.0, step=1.0, key="rp_limit",
              help="100 C: SKB bentonite buffer criterion.")
    st.slider("Safety margin (C)", 0.0, 40.0, step=1.0, key="rp_margin",
              help="TR-03-09 uses 10 C for data uncertainty plus 10 C for an air-filled canister/bentonite gap.")
    spacing = st.slider("Canister spacing to evaluate (m)", 2.0, 20.0, 7.0, step=0.1, key="rp_spacing")

repo = rp.Repo(power=st.session_state["rp_power"], rock_k=st.session_state["rp_rock_k"],
               rock_c=st.session_state["rp_rock_c"] * 1e6, buffer_k=st.session_state["rp_buffer_k"],
               t_init=st.session_state["rp_t_init"], tunnel_spacing=st.session_state["rp_tunnel"],
               limit=st.session_state["rp_limit"], margin=st.session_state["rp_margin"])


@st.cache_data(show_spinner="Optimising spacing...")
def optimum(r: rp.Repo):
    try:
        return rp.min_spacing(r), None
    except ValueError as e:
        return None, str(e)


s_min, err = optimum(repo)
t, T, rise = rp.canister_temperature(spacing, repo)
k = int(np.argmax(T))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Peak canister surface temperature", f"{T[k]:.1f} C", f"{T[k] - repo.threshold:+.1f} C vs {repo.threshold:.0f} C allowed",
          delta_color="inverse")
c2.metric("Time of peak", f"{t[k]:.1f} yr")
c3.metric("Minimum canister spacing", f"{s_min:.2f} m" if s_min else "n/a")
c4.metric("Canisters per km of tunnel", f"{1000 / s_min:.0f}" if s_min else "n/a")
if err:
    st.error(err)
elif T[k] > repo.threshold:
    st.error(f"At {spacing:.1f} m the allowed {repo.threshold:.0f} C (limit {repo.limit:.0f} C minus margin "
             f"{repo.margin:.0f} C) is exceeded. Minimum spacing is {s_min:.2f} m.")
else:
    st.success(f"At {spacing:.1f} m the peak stays within the allowed {repo.threshold:.0f} C.")

tab1, tab2, tab3, tab4 = st.tabs(["Temperature vs time", "Spacing optimiser", "Plan view", "Validation and sources"])
with tab1:
    fig = go.Figure()
    fig.add_scatter(x=t, y=T, name="Canister surface (mid-height)")
    fig.add_scatter(x=t, y=repo.t_init + rise, name="Rock wall (deposition hole)")
    fig.add_hline(y=repo.limit, line_dash="dash", line_color="red", annotation_text="limit")
    fig.add_hline(y=repo.threshold, line_dash="dot", line_color="orange", annotation_text="limit - margin")
    fig.update_layout(xaxis_title="years after deposition", yaxis_title="temperature (C)", height=420)
    fig.update_xaxes(type="log", range=[-1, np.log10(repo.t_end)])
    st.plotly_chart(fig, width="stretch")
    pw = rp.power_curve(t, repo.power)
    f2 = go.Figure(go.Scatter(x=t, y=pw, name="power"))
    f2.update_layout(xaxis_title="years after deposition", yaxis_title="canister power (W)", height=280,
                     title="Decay heat: 7-exponential fit (TR-03-09 Table 2-1)")
    st.plotly_chart(f2, width="stretch")
with tab2:
    ss = np.linspace(3.0, 14.0, 23)
    pk = rp.spacing_curve(repo, ss)
    fig = go.Figure(go.Scatter(x=ss, y=pk, name="peak surface temperature"))
    fig.add_hline(y=repo.threshold, line_dash="dot", line_color="orange", annotation_text="allowed")
    fig.add_hline(y=repo.limit, line_dash="dash", line_color="red", annotation_text="limit")
    if s_min:
        fig.add_vline(x=s_min, line_dash="dot", annotation_text=f"min {s_min:.2f} m")
    fig.update_layout(xaxis_title="canister spacing in tunnel (m)", yaxis_title="peak canister surface (C)", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Infinite rectangular array of tunnels and canisters (conservative for a finite panel).")
with tab3:
    nt = st.slider("Tunnels in panel", 3, 9, 5, step=2)
    nc = st.slider("Canisters per tunnel", 5, 25, 15, step=2)
    tv = st.slider("Time (yr)", 5, 80, int(round(t[k])) if t[k] >= 5 else 15)
    x, y, F, xy = rp.plan_view(spacing, repo, tv, nt, nc)
    fig = go.Figure(go.Heatmap(x=x, y=y, z=F, colorscale="Inferno", colorbar_title="rock C"))
    fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(color="cyan", size=5), name="canisters")
    fig.update_layout(xaxis_title="along tunnel (m)", yaxis_title="across tunnels (m)", height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Horizontal plane through canister mid-height; canisters as point sources (finite panel). "
               "Rock temperature near a canister is underestimated by the point-source approximation.")
with tab4:
    st.write("Checks of this implementation against numbers published in SKB TR-03-09:")
    st.dataframe(pd.DataFrame(rp.run_benchmarks()), hide_index=True)
    st.write("Sources")
    for name, url in rp.SOURCES.items():
        st.markdown(f"- [{name}]({url})")
    st.caption("Limitations: KBS-3V only, no gaps (covered by the margin), constant conductivity, homogeneous rock, "
               "no ground surface, tunnel/backfill not modelled. For dimensioning use site data and a full analysis.")
