"""Solver for  u_t = alpha (u_rr + u_r / r) + Q(r, t)  on 0 < r < rb.

Units are free (the C reference uses m, years, kelvin); the solver only needs
consistent ones.  Grid (same as the C program): interior nodes
r_j = (j+1) h, j = 0..n-1, h = rb/(n+1); Dirichlet u = T_bound at r = rb;
symmetry at r = 0 handled by the ghost value u(0) = (4 u_0 - u_1)/3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class Problem:
    alpha: float            # thermal diffusivity (length^2 / time)
    q0: float               # source at t=0 inside the rod (K / time)
    tau: float              # e-folding decay time of the source (time); inf = constant
    ra: float               # rod (source) radius
    rb: float               # outer Dirichlet boundary radius
    n: int                  # interior nodes
    t_end: float
    T_init: float = 0.0
    T_bound: float = 0.0
    source_mode: str = "volume"   # "volume": cell-area fractions (conserves power); "node": r_j < ra (C program)

    @property
    def h(self) -> float:
        return self.rb / (self.n + 1)

    @property
    def r(self) -> np.ndarray:
        return self.h * np.arange(1, self.n + 1)


@dataclass
class Result:
    problem: Problem
    scheme: str
    dt: float
    steps: int
    r: np.ndarray                 # interior nodes
    t: np.ndarray                 # (steps+1,) every step
    centre: np.ndarray            # extrapolated r=0 temperature, every step
    tmax: np.ndarray              # max over r, every step
    probes: dict                  # radius -> (steps+1,) series
    envelope: np.ndarray          # (n,) max over time at each node
    snap_t: np.ndarray
    snap_u: np.ndarray            # (nsnap, n) interior profiles
    u_final: np.ndarray
    source_weights: np.ndarray = field(default=None)


def stable_dt(alpha: float, h: float, safety: float = 0.9) -> float:
    """FTCS limit: alpha*dt/h^2 <= 1/2 (Gershgorin bound on the radial operator)."""
    return safety * h * h / (2.0 * alpha)


def source_weights(p: Problem) -> np.ndarray:
    """Fraction of each node's cell that lies inside the rod (1 = fully heated)."""
    r, h = p.r, p.h
    if p.source_mode == "node":
        return (r < p.ra).astype(float)
    if p.source_mode != "volume":
        raise ValueError("source_mode must be 'node' or 'volume'")
    hi = r + 0.5 * h
    lo = np.maximum(r - 0.5 * h, 0.0)
    lo[0] = 0.0   # first cell absorbs the core r < 1.5h
    inside = np.minimum(hi, p.ra) ** 2 - np.minimum(lo, p.ra) ** 2
    return inside / (hi ** 2 - lo ** 2)


def _operator(p: Problem, legacy_lhs: bool = False):
    """Tridiagonal (lo, di, up) of alpha*(u_rr + u_r/r) on the nodes."""
    n, c = p.n, p.alpha / p.h ** 2
    j = np.arange(n)
    up = (1 + 0.5 / (j + 1)) * c
    lo = (1 - 0.5 / (j + 1)) * c
    di = np.full(n, -2.0 * c)
    if legacy_lhs:
        # C program LHS: ghost term omitted at node 0 and the sub-diagonal of
        # row j uses the coefficient c[j-1] (r_{j-1}-weighted) instead of c[j].
        lo = np.zeros(n)
        lo[1:] = (j[1:] - 0.5) / (j[1:] + 1.0) * c
        return lo, di, up
    di[0] += lo[0] * 4.0 / 3.0   # ghost u(0) = (4u0 - u1)/3 feeds node 0
    up[0] -= lo[0] / 3.0
    lo = lo.copy()
    lo[0] = 0.0
    return lo, di, up


def _matrix(lo, di, up):
    return sp.diags([lo[1:], di, up[:-1]], [-1, 0, 1], format="csc")


def _interp_weights(r_nodes: np.ndarray, rb: float, radius: float):
    ext = np.concatenate(([0.0], r_nodes, [rb]))
    radius = float(np.clip(radius, 0.0, rb))
    i1 = int(np.searchsorted(ext, radius, side="right"))
    i1 = min(max(i1, 1), len(ext) - 1)
    i0 = i1 - 1
    w = (radius - ext[i0]) / (ext[i1] - ext[i0])
    return i0, i1, w


def solve(p: Problem, scheme: str = "ftcs", dt: float | None = None,
          n_steps: int | None = None, probes=(), n_snap: int = 100,
          theta: float = 0.5, legacy_lhs: bool = False) -> Result:
    """scheme: 'ftcs' (explicit, automatic stable dt) or 'implicit' (theta-method,
    theta=0.5 Crank-Nicolson, 1.0 backward Euler; sparse LU, unconditionally stable).
    legacy_lhs=True reproduces the C program's implicit matrix, which has two
    defects: no r=0 ghost term in row 0 and a shifted sub-diagonal (see README)."""
    n, h = p.n, p.h
    if n < 2:
        raise ValueError("need at least 2 nodes")
    lo, di, up = _operator(p)
    dtmax = stable_dt(p.alpha, h, 1.0)
    if scheme == "ftcs":
        if n_steps is None:
            n_steps = math.ceil(p.t_end / stable_dt(p.alpha, h)) if dt is None \
                else max(1, round(p.t_end / dt))
        dt = p.t_end / n_steps
        if dt > dtmax * (1 + 1e-12):
            raise ValueError(f"FTCS unstable: dt={dt:.4g} > h^2/(2 alpha)={dtmax:.4g}")
    elif scheme == "implicit":
        if n_steps is None:
            n_steps = max(1, round(p.t_end / dt)) if dt else 400
        dt = p.t_end / n_steps
    else:
        raise ValueError("scheme must be 'ftcs' or 'implicit'")

    wgt = source_weights(p)
    inv_tau = 0.0 if math.isinf(p.tau) else 1.0 / p.tau
    qn = p.q0 * wgt
    bvec = np.zeros(n)
    bvec[-1] = up[-1] * p.T_bound
    r = p.r
    pr = {float(x): _interp_weights(r, p.rb, x) for x in probes}

    t = np.linspace(0.0, p.t_end, n_steps + 1)
    qt = np.exp(-t * inv_tau)
    centre = np.empty(n_steps + 1)
    tmax = np.empty(n_steps + 1)
    pser = {x: np.empty(n_steps + 1) for x in pr}
    u = np.full(n, float(p.T_init))
    env = u.copy()
    snap_idx = set(np.unique(np.linspace(0, n_steps, min(n_snap, n_steps + 1)).round().astype(int)).tolist())
    snap_t, snap_u = [], []

    def record(k, u):
        # centre uses the symmetric extrapolation (4u0-u1)/3
        centre[k] = (4 * u[0] - u[1]) / 3
        tmax[k] = max(u.max(), centre[k])
        for x, (i0, i1, w) in pr.items():
            def val(i):
                return centre[k] if i == 0 else (p.T_bound if i == n + 1 else u[i - 1])
            pser[x][k] = (1 - w) * val(i0) + w * val(i1)
        np.maximum(env, u, out=env)
        if k in snap_idx:
            snap_t.append(t[k]); snap_u.append(u.copy())

    record(0, u)
    if scheme == "ftcs":
        for k in range(n_steps):
            lap = di * u
            lap[:-1] += up[:-1] * u[1:]
            lap[1:] += lo[1:] * u[:-1]
            u = u + dt * (lap + bvec + qn * qt[k])
            record(k + 1, u)
    else:
        Lr = _matrix(lo, di, up)
        Ll = _matrix(*_operator(p, True)) if legacy_lhs else Lr
        I = sp.identity(n, format="csc")
        lu = spla.splu((I - theta * dt * Ll).tocsc())
        Rm = (I + (1 - theta) * dt * Lr).tocsr()
        for k in range(n_steps):
            rhs = Rm @ u + dt * bvec + dt * qn * ((1 - theta) * qt[k] + theta * qt[k + 1])
            u = lu.solve(rhs)
            record(k + 1, u)
    return Result(p, scheme, dt, n_steps, r, t, centre, tmax, pser, env,
                  np.array(snap_t), np.array(snap_u), u.copy(), wgt)
