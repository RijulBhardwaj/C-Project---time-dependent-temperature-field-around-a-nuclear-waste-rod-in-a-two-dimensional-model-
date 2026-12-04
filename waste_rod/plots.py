"""Plotly figure builders and CSV export."""
from __future__ import annotations

import io

import numpy as np
import plotly.graph_objects as go

from .metrics import disc_field


def heatmap_animation(res, limit, view, npix=71, max_frames=60, start_time=None):
    p = res.problem
    idx = np.unique(np.linspace(0, len(res.snap_t) - 1, min(max_frames, len(res.snap_t))).round().astype(int))
    fields = []
    for i in idx:
        ax, Z = disc_field(res.r, res.snap_u[i], p.rb, p.T_bound, view, npix)
        fields.append(np.round(Z, 2))
    zmin = float(min(p.T_init, p.T_bound, np.nanmin(fields)))
    zmax = float(max(np.nanmax(fields), zmin + 1e-6))

    def traces(Z):
        return [go.Heatmap(x=ax, y=ax, z=Z, zmin=zmin, zmax=zmax, colorscale="Inferno",
                           colorbar=dict(title="T (deg C)"), hovertemplate="x %{x:.1f} m<br>y %{y:.1f} m<br>%{z:.1f} C<extra></extra>"),
                go.Contour(x=ax, y=ax, z=Z, contours=dict(start=limit, end=limit, size=1, coloring="lines"),
                           line=dict(color="cyan", width=2), showscale=False, hoverinfo="skip",
                           name="limit")]
    frames = [go.Frame(data=traces(Z), name=f"{res.snap_t[i]:.3g}") for Z, i in zip(fields, idx)]
    k0 = 0 if start_time is None else int(np.argmin(np.abs(res.snap_t[idx] - start_time)))
    fig = go.Figure(data=traces(fields[k0]), frames=frames)
    steps = [dict(method="animate", label=f.name, args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for f in frames]
    fig.update_layout(
        height=520, margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="x (m)", constrain="domain"), yaxis=dict(title="y (m)", scaleanchor="x"),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True)]),
            dict(label="Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
        sliders=[dict(active=k0, steps=steps, x=0.15, len=0.85, y=-0.05,
                      currentvalue=dict(prefix="t = ", suffix=" yr"))],
    )
    return fig


def _down(n, k=1500):
    return np.unique(np.linspace(0, n - 1, min(n, k)).round().astype(int))


def series_figure(res, limit, probe_r):
    d = _down(len(res.t))
    fig = go.Figure()
    fig.add_scatter(x=res.t[d], y=res.centre[d], name="centre (r = 0)")
    for x, s in res.probes.items():
        fig.add_scatter(x=res.t[d], y=s[d], name=f"probe r = {x:g} m")
    fig.add_scatter(x=res.t[d], y=res.tmax[d], name="domain maximum", line=dict(dash="dot"))
    fig.add_hline(y=limit, line=dict(color="red", dash="dash"), annotation_text="limit")
    fig.update_layout(height=380, xaxis_title="time (yr)", yaxis_title="temperature (deg C)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    return fig


def envelope_figure(res, limit):
    fig = go.Figure()
    fig.add_scatter(x=res.r, y=res.envelope, name="max over time")
    fig.add_scatter(x=res.r, y=res.snap_u[-1], name="final profile")
    fig.add_hline(y=limit, line=dict(color="red", dash="dash"))
    fig.update_layout(height=320, xaxis_title="radius (m)", yaxis_title="temperature (deg C)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    return fig


def series_csv(res, k=5000) -> str:
    d = _down(len(res.t), k)
    cols = {"time_yr": res.t[d], "T_centre_C": res.centre[d]}
    for x, s in res.probes.items():
        cols[f"T_r{x:g}m_C"] = s[d]
    cols["T_domain_max_C"] = res.tmax[d]
    buf = io.StringIO()
    buf.write(",".join(cols) + "\n")
    np.savetxt(buf, np.column_stack(list(cols.values())), delimiter=",", fmt="%.6g")
    return buf.getvalue()


def field_csv(res) -> str:
    """Rows = radius (incl. r=0 and boundary), columns = snapshot times."""
    p = res.problem
    r = np.concatenate(([0.0], res.r, [p.rb]))
    cols = [np.concatenate(([(4 * u[0] - u[1]) / 3], u, [p.T_bound])) for u in res.snap_u]
    buf = io.StringIO()
    buf.write("r_m," + ",".join(f"t={t:.5g}yr" for t in res.snap_t) + "\n")
    np.savetxt(buf, np.column_stack([r] + cols), delimiter=",", fmt="%.6g")
    return buf.getvalue()
