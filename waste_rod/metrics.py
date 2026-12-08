"""Derived quantities: peak, time above a limit, disc heatmap fields."""
from __future__ import annotations

import numpy as np


def time_above(t: np.ndarray, y: np.ndarray, limit: float) -> float:
    """Time for which the piecewise-linear series y(t) exceeds `limit`
    (linear interpolation of the crossing inside each step)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    dt = t[1:] - t[:-1]
    y0, y1 = y[:-1], y[1:]
    a0, a1 = y0 > limit, y1 > limit
    dy = np.where(y1 == y0, 1.0, y1 - y0)
    frac = (limit - y0) / dy          # crossing position in [0, 1]
    out = np.where(a0 & a1, dt, 0.0)
    out = np.where(~a0 & a1, dt * (1 - frac), out)
    out = np.where(a0 & ~a1, dt * frac, out)
    return float(out.sum())


def summarize(res, limit: float, probe_r: float | None = None) -> dict:
    """Headline numbers from a solver Result."""
    t = res.t
    k = int(np.argmax(res.tmax))
    out = {
        "peak_T": float(res.tmax[k]), "peak_time": float(t[k]),
        "peak_T_centre": float(res.centre.max()),
        "peak_time_centre": float(t[int(np.argmax(res.centre))]),
        "time_above_anywhere": time_above(t, res.tmax, limit),
        "time_above_centre": time_above(t, res.centre, limit),
        "limit": limit,
    }
    ever = np.nonzero(res.envelope > limit)[0]
    out["radius_exceeding"] = float(res.r[ever.max()]) if len(ever) else 0.0
    if probe_r is not None and probe_r in res.probes:
        s = res.probes[probe_r]
        j = int(np.argmax(s))
        out.update(peak_T_probe=float(s[j]), peak_time_probe=float(t[j]),
                   time_above_probe=time_above(t, s, limit))
    return out


def disc_field(r: np.ndarray, u: np.ndarray, rb: float, t_bound: float,
               view: float, npix: int = 81):
    """Rotate a radial profile into a square image covering [-view, view]^2."""
    centre = (4 * u[0] - u[1]) / 3
    rr = np.concatenate(([0.0], r, [rb]))
    uu = np.concatenate(([centre], u, [t_bound]))
    ax = np.linspace(-view, view, npix)
    X, Y = np.meshgrid(ax, ax)
    R = np.hypot(X, Y)
    Z = np.interp(R, rr, uu)
    Z[R > rb] = np.nan
    return ax, Z
