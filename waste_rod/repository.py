"""KBS-3V repository thermal dimensioning by superposition of heat sources.

Implements the analytical method of SKB TR-03-09 (Hokmark and Faelth, 2003): the rock-wall temperature at
canister mid-height is the sum of the responses of the reference canister (compound line source) and its
neighbours (two nearest as compound line sources, all others as point sources) in an array of tunnels, plus
the steady temperature drop across the bentonite buffer.  Canister power follows the published
seven-exponential decay fit (TR-03-09 Table 2-1).  Constant, homogeneous, isotropic rock properties; no gaps.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

YEAR_S = 365.25 * 24 * 3600.0

# TR-03-09 Table 2-1: time constants (yr) and coefficients for 30- and 40-year-old fuel.
TAU_YR = np.array([20.0, 50.0, 200.0, 500.0, 2000.0, 5000.0, 20000.0])
A30 = np.array([0.070, 0.713, -0.051, 0.231, 0.024, -0.009, 0.022])
A40 = np.array([0.049, 0.696, -0.059, 0.271, 0.027, -0.010, 0.026])
P0_30, P0_40 = 1837.3, 1545.3

# Canister geometry (TR-03-09): length from end sections 0.2125 m + 4.41 m + 0.2125 m, radius 0.525 m
# (diameter 1.05 m), deposition hole diameter 1.75 m.
# Mid-height flux = 0.92 x mean surface flux (section 3.2.3).
CAN_LENGTH, CAN_RADIUS, HOLE_RADIUS = 4.835, 0.525, 0.875
NEG_LENGTH, END_RATIO, FLUX_FACTOR = 4.41, 3.15, 0.92

SOURCES = {
    "SKB TR-03-09": "https://skb.com/publication/21133/TR-03-09.pdf",
    "SKB R-09-04 (100 C buffer criterion)": "https://skb.com/publication/2031446/R-09-04.pdf",
    "Frontiers 2024, Olkiluoto 3D THM (900-canister panels)": "https://frontiersin.org/articles/10.3389/fbuil.2024.1465051/full",
    "EURAD review, 90 C clay host-rock limit (Boom Clay, Callovo-Oxfordian, Opalinus)":
        "https://www.frontiersin.org/articles/10.3389/fnuen.2025.1436490/full",
}


def decay_coefficients(p0: float) -> np.ndarray:
    """Coefficients a_i for initial power p0, interpolated between the 40 y (1545.3 W) and 30 y fits."""
    w = float(np.clip((p0 - P0_40) / (P0_30 - P0_40), 0.0, 1.0))
    return w * A30 + (1 - w) * A40


def power_curve(t_years, p0: float = 1700.0) -> np.ndarray:
    """Canister power (W) at times t (years after deposition)."""
    t = np.asarray(t_years, float)
    a = decay_coefficients(p0)
    return p0 * (a[:, None] * np.exp(-t.ravel()[None, :] / TAU_YR[:, None])).sum(0).reshape(t.shape)


@dataclass(frozen=True)
class Repo:
    power: float = 1700.0          # W per canister at deposition
    rock_k: float = 3.0            # W/m/K
    rock_c: float = 2.08e6         # J/m3/K (volumetric heat capacity)
    buffer_k: float = 1.0          # W/m/K bentonite
    t_init: float = 12.0           # undisturbed rock temperature, C
    tunnel_spacing: float = 40.0   # m
    limit: float = 100.0           # canister surface limit, C
    margin: float = 20.0           # 10 C data uncertainty + 10 C gap allowance (TR-03-09)
    t_end: float = 80.0            # yr
    dt: float = 0.25               # yr
    # (tunnels, canisters per tunnel); None = infinite array
    panel: tuple[int, int] | None = field(default=None)

    @property
    def diffusivity(self) -> float:
        return self.rock_k / self.rock_c

    @property
    def threshold(self) -> float:
        return self.limit - self.margin


DEFAULT_REPO = Repo()


def _gl(n=32):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _seg_step(r, half, t_s, a, k):
    """Step response (K per W/m) at horizontal distance r, mid-height, of a vertical line of length 2*half."""
    x, w = _gl()
    z = half * x
    d = np.sqrt(r * r + z * z)
    arg = d[:, None] / (2.0 * np.sqrt(a * t_s[None, :]))
    return (half * w[:, None] * erfc(arg) / (4 * np.pi * k * d[:, None])).sum(0)


def _lattice(spacing, repo: Repo, d_cut):
    """Offsets (x along tunnel, y across tunnels) of all canisters except the reference one."""
    if repo.panel is None:
        ni, nj = int(d_cut / spacing) + 1, int(d_cut / repo.tunnel_spacing) + 1
    else:
        nt, nc = repo.panel
        ni, nj = (nc - 1) // 2, (nt - 1) // 2
    i, j = np.meshgrid(np.arange(-ni, ni + 1), np.arange(-nj, nj + 1))
    x, y = i.ravel() * spacing, j.ravel() * repo.tunnel_spacing
    d = np.hypot(x, y)
    keep = (d > 0) & ((d <= d_cut) if repo.panel is None else True)
    return i.ravel()[keep], j.ravel()[keep], d[keep]


def unit_step_response(spacing: float, repo: Repo) -> np.ndarray:
    """Rock-wall temperature rise (K per W) at mid-height for a unit step power, at t = 0, dt, 2 dt, ..."""
    n = int(round(repo.t_end / repo.dt))
    t_s = np.arange(1, n + 1) * repo.dt * YEAR_S
    a, k = repo.diffusivity, repo.rock_k
    d_cut = 3.6 * 2 * np.sqrt(a * t_s[-1])
    # compound line source: +u1 over full length, -u3 over the middle part (net power 1 W)
    u1 = 1.0 / (CAN_LENGTH - (1 - 1 / END_RATIO) * NEG_LENGTH)
    u3 = u1 * (1 - 1 / END_RATIO)

    def compound(r):
        return u1 * _seg_step(r, CAN_LENGTH / 2, t_s, a, k) - u3 * _seg_step(r, NEG_LENGTH / 2, t_s, a, k)

    s = compound(HOLE_RADIUS)
    i, j, d = _lattice(spacing, repo, d_cut)
    near = (j == 0) & (np.abs(i) == 1)
    s = s + near.sum() * compound(spacing)
    dd = d[~near][:, None]
    s = s + (erfc(dd / (2 * np.sqrt(a * t_s[None, :]))) / (4 * np.pi * k * dd)).sum(0)
    return np.concatenate([[0.0], s])


def canister_temperature(spacing: float, repo: Repo = DEFAULT_REPO):
    """Canister surface temperature at mid-height vs time. Returns (t_years, T_surface, T_rockwall_rise)."""
    s = unit_step_response(spacing, repo)
    n = len(s) - 1
    t = np.arange(n + 1) * repo.dt
    pk = power_curve((np.arange(n) + 0.5) * repo.dt, repo.power)  # midpoint power per step
    rise = np.concatenate([[0.0], np.convolve(pk, np.diff(s))[:n]])
    area = 2 * np.pi * CAN_RADIUS * (CAN_LENGTH + CAN_RADIUS)
    q = FLUX_FACTOR * power_curve(t, repo.power) / area
    drop = q * CAN_RADIUS * np.log(HOLE_RADIUS / CAN_RADIUS) / repo.buffer_k
    return t, repo.t_init + rise + drop, rise


def peak_temperature(spacing: float, repo: Repo = DEFAULT_REPO):
    t, T, _ = canister_temperature(spacing, repo)
    k = int(np.argmax(T))
    return float(T[k]), float(t[k])


def min_spacing(repo: Repo = DEFAULT_REPO, lo: float = 1.5, hi: float = 60.0, tol: float = 0.01) -> float:
    """Smallest canister spacing (m) with peak canister surface temperature <= limit - margin."""
    def f(s):
        return peak_temperature(s, repo)[0] - repo.threshold
    if f(hi) > 0:
        raise ValueError(f"Threshold {repo.threshold:.1f} C not reachable even at {hi:.0f} m spacing.")
    if f(lo) <= 0:
        return lo
    return float(brentq(f, lo, hi, xtol=tol))


def plan_view(spacing: float, repo: Repo, t_years: float, n_tunnels=5, n_canisters=15, res=90):
    """Rock temperature rise (K) in the horizontal canister plane at one time, finite panel of point sources.
    Returns (x, y, field, canister_xy)."""
    p = replace(repo, panel=(n_tunnels, n_canisters))
    i, j, _ = _lattice(spacing, p, np.inf)
    ci = np.append(i, 0)
    cj = np.append(j, 0)
    cx, cy = ci * spacing, cj * repo.tunnel_spacing
    lx, ly = cx.max() + spacing, cy.max() + repo.tunnel_spacing / 2
    x = np.linspace(-lx, lx, res)
    y = np.linspace(-ly, ly, max(res * 2 // 3, 20))
    X, Y = np.meshgrid(x, y)
    nk = max(int(round(t_years / 1.0)), 1)
    tk = np.arange(0, nk + 1) * 1.0 * YEAR_S
    pk = power_curve(np.arange(nk) + 0.5, repo.power)
    a, k = repo.diffusivity, repo.rock_k
    out = np.zeros_like(X)
    for sx, sy in zip(cx, cy, strict=True):
        d = np.maximum(np.hypot(X - sx, Y - sy), 0.9)[..., None]
        s = erfc(d / (2 * np.sqrt(a * np.maximum(tk, 1.0)))) / (4 * np.pi * k * d)
        s[..., 0] = 0.0
        ds = s[..., 1:] - s[..., :-1]          # response of each year step, observed at the end
        # T(t_n) = sum_k P_k [S(t_n - t_{k-1}) - S(t_n - t_k)] -> reverse indexing
        out += (ds[..., ::-1] * pk).sum(-1)
    return x, y, out + repo.t_init, np.column_stack([cx, cy])


def spacing_curve(repo: Repo, spacings):
    return np.array([peak_temperature(float(s), repo)[0] for s in spacings])


# Published benchmark cases (TR-03-09) used for validation.
BENCHMARKS = [
    dict(name="Aberg case, 1625 W, 7.5 m, 2.8 W/m/K, 15 C (sec. 5.3: 77.6 C)", published=77.6, tol=0.6,
         repo=Repo(power=1625.0, rock_k=2.8, t_init=15.0), spacing=7.5, kind="temperature"),
    dict(name="Forsmark site, 80 C threshold (section 11: ~6.3-6.35 m)", published=6.35, tol=0.3,
         repo=Repo(), spacing=None, kind="spacing"),
    dict(name="Forsmark, 75 C threshold, gap margin 15 C (Fig 11-2: ~7.5 m)", published=7.5, tol=0.4,
         repo=Repo(margin=25.0), spacing=None, kind="spacing"),
    dict(name="Forsmark, 70 C threshold, gap margin 20 C (Fig 11-2: 9.2 m)", published=9.2, tol=0.5,
         repo=Repo(margin=30.0), spacing=None, kind="spacing"),
]


def run_benchmarks():
    rows = []
    for b in BENCHMARKS:
        temp = b["kind"] == "temperature"
        val = peak_temperature(b["spacing"], b["repo"])[0] if temp else min_spacing(b["repo"])
        rows.append(dict(case=b["name"], published=b["published"], this_model=round(val, 2),
                         difference=round(val - b["published"], 2), unit="C" if temp else "m"))
    return rows
