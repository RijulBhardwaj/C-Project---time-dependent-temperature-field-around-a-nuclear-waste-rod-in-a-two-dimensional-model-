"""Validation of the NumPy solver: against the C program and analytic solutions."""
from __future__ import annotations

import math
import pathlib
import subprocess

import numpy as np

from .solver import Problem, solve

ROOT = pathlib.Path(__file__).resolve().parent.parent
C_DEFAULT = dict(alpha=3153.6, q0=3153.6 * 10 / 625, tau=1.0, ra=25.0, rb=100.0, n=19, t_end=2.0,
                 source_mode="node")


def run_c(args=(), exe=None):
    """Build and run the C reference; returns array [r, u]."""
    exe = pathlib.Path(exe) if exe else ROOT / "rod_c"
    subprocess.run(["make", "-s", "-C", str(ROOT), "rod_c"], check=True, capture_output=True)
    out = subprocess.run([str(exe), *map(str, args)], check=True, capture_output=True, text=True).stdout
    return np.array([[float(x) for x in line.split()] for line in out.splitlines()])


def compare_with_c():
    """Max abs difference of the Python schemes vs the C program (default case)."""
    p = Problem(**C_DEFAULT)
    c_orig = run_c()[:, 1]
    c_fix = run_c(["-fix", 1])[:, 1]
    rows = {}
    def diff(res, ref):
        return float(np.abs(np.append(res.u_final, 0.0) - ref).max())
    cn_leg = solve(p, "implicit", n_steps=2000, legacy_lhs=True)
    cn = solve(p, "implicit", n_steps=2000)
    ft = solve(p, "ftcs")
    ft_c = solve(p, "ftcs", n_steps=2000)
    return {
        "c_peak_original": float(c_orig.max()), "c_peak_fixed": float(c_fix.max()),
        "py_cn_legacy_matrix_vs_c_original": diff(cn_leg, c_orig),
        "py_cn_vs_c_fixed": diff(cn, c_fix),
        "py_ftcs_auto_dt_vs_c_fixed": diff(ft, c_fix),
        "py_ftcs_dt0.001_vs_c_fixed": diff(ft_c, c_fix),
        "py_cn_vs_c_original": diff(cn, c_orig),
        "ftcs_auto_steps": ft.steps, "ftcs_auto_dt": ft.dt,
    }


# ---------------------------------------------------------------- analytic tests
def gaussian_exact(r, t, alpha, t0):
    """2D heat kernel started at t0: u = (t0/t) exp(-r^2 / (4 alpha t)) (u(0,t0)=1)."""
    return t0 / t * np.exp(-r ** 2 / (4 * alpha * t))


def gaussian_error(n, scheme, alpha=1.0, rb=30.0, t0=1.0, t1=2.0, cfl=0.4, steps=None):
    """Max error at t1 for the Gaussian started at t0 (initial condition = exact)."""
    h = rb / (n + 1)
    r = h * np.arange(1, n + 1)
    # solve() starts from a uniform T_init, so evolve via an inline copy with exact initial data.
    from . import solver as S
    p = Problem(alpha=alpha, q0=0.0, tau=math.inf, ra=1.0, rb=rb, n=n, t_end=t1 - t0)
    lo, di, up = S._operator(p)
    u = gaussian_exact(r, t0, alpha, t0)
    if scheme == "ftcs":
        ns = math.ceil((t1 - t0) / (cfl * h * h / alpha))
    else:
        ns = steps
    dt = (t1 - t0) / ns
    if scheme == "ftcs":
        for _ in range(ns):
            lap = di * u
            lap[:-1] += up[:-1] * u[1:]
            lap[1:] += lo[1:] * u[:-1]
            u = u + dt * lap
    else:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        L = S._matrix(lo, di, up)
        I = sp.identity(n, format="csc")
        lu = spla.splu((I - 0.5 * dt * L).tocsc())
        R = (I + 0.5 * dt * L).tocsr()
        for _ in range(ns):
            u = lu.solve(R @ u)
    return float(np.abs(u - gaussian_exact(r, t1, alpha, t0)).max()), h, dt


def observed_order(hs, errs):
    hs, errs = np.log(hs), np.log(errs)
    return [float((errs[i] - errs[i + 1]) / (hs[i] - hs[i + 1])) for i in range(len(hs) - 1)]


def gaussian_convergence():
    out = {}
    ns = [29, 59, 119, 239]
    for scheme, kw in (("ftcs", {}), ("implicit_CN_dt~h^2", None)):
        rows = []
        for n in ns:
            h = 30.0 / (n + 1)
            if scheme == "ftcs":
                e, h, dt = gaussian_error(n, "ftcs")
            else:   # CN with dt tied to h^2 (same order of dt as FTCS)
                steps = math.ceil(1.0 / (0.4 * h * h))
                e, h, dt = gaussian_error(n, "implicit", steps=steps)
            rows.append({"n": n, "h": h, "dt": dt, "max_error": e})
        out[scheme] = {"rows": rows,
                       "orders": observed_order([r["h"] for r in rows], [r["max_error"] for r in rows])}
    # CN time order: same grid, error against a CN run with 64x more steps (isolates the time error)
    def final(steps):
        n = 239
        from . import solver as S
        p = Problem(alpha=1.0, q0=0.0, tau=math.inf, ra=1.0, rb=30.0, n=n, t_end=1.0)
        lo, di, up = S._operator(p)
        r = p.r
        u = gaussian_exact(r, 1.0, 1.0, 1.0)
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        L = S._matrix(lo, di, up); I = sp.identity(n, format="csc"); dt = 1.0 / steps
        lu = spla.splu((I - 0.5 * dt * L).tocsc()); R = (I + 0.5 * dt * L).tocsr()
        for _ in range(steps):
            u = lu.solve(R @ u)
        return u
    ref = final(1280)
    dts = [1.0 / s_ for s_ in (5, 10, 20, 40)]
    errs = [float(np.abs(final(s_) - ref).max()) for s_ in (5, 10, 20, 40)]
    out["implicit_CN_time_order"] = {"dt": dts, "max_error_vs_fine_dt": errs, "orders": observed_order(dts, errs)}
    return out


def steady_exact(r, q, alpha, ra, rb, Tb):
    r = np.asarray(r, float)
    inner = Tb + q / (4 * alpha) * (ra ** 2 - r ** 2) + q * ra ** 2 / (2 * alpha) * math.log(rb / ra)
    outer = Tb + q * ra ** 2 / (2 * alpha) * np.log(rb / np.maximum(r, ra))
    return np.where(r < ra, inner, outer)


def steady_state_convergence():
    """Constant source (no decay), implicit big time steps to t = 4 rb^2/alpha, compare steady profile."""
    rows = []
    for n in (7, 15, 31, 63, 127):
        for mode in ("node", "volume"):
            p = Problem(alpha=1.0, q0=1.0, tau=math.inf, ra=25.0, rb=100.0, n=n,
                        t_end=8 * 100.0 ** 2, T_init=0.0, T_bound=0.0, source_mode=mode)
            res = solve(p, "implicit", n_steps=200, theta=1.0)    # backward Euler: large dt, steady state target
            ex = steady_exact(res.r, 1.0, 1.0, 25.0, 100.0, 0.0)
            rows.append({"n": n, "mode": mode, "h": p.h, "max_error": float(np.abs(res.u_final - ex).max()),
                         "ex_max": float(ex.max())})
    out = {}
    for mode in ("node", "volume"):
        rr = [r for r in rows if r["mode"] == mode]
        out[mode] = {"rows": rr, "orders": observed_order([r["h"] for r in rr], [r["max_error"] for r in rr])}
    return out


def run_all():
    return {"c_comparison": compare_with_c(), "gaussian": gaussian_convergence(),
            "steady": steady_state_convergence()}
