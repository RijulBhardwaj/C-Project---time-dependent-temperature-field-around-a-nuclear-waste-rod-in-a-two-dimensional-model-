"""Physical parameter conversion and material presets (units: m, yr, K, W)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .solver import Problem

SECONDS_PER_YEAR = 365.25 * 86400.0


@dataclass(frozen=True)
class Material:
    name: str
    conductivity: float      # W/(m K)
    heat_capacity: float     # volumetric, MJ/(m3 K)
    source: str


PRESETS = {
    "Granite (Forsmark, Sweden)": Material(
        "Granite (Forsmark, Sweden)", 3.55, 2.15,
        "Conductivity: mean of Forsmark rock domain RFM029 (3.55 W/m/K); heat capacity: mean of "
        "granite to granodiorite 101057, TPS measurements (2.15 MJ/m3/K). SKB R-07-47."),
    "Clay (Opalinus Clay, Mont Terri)": Material(
        "Clay (Opalinus Clay, Mont Terri)", 1.6, 2.1,
        "Conductivity: geometric mean of 2.1 (parallel) and 1.2 (perpendicular to bedding) W/m/K; "
        "heat capacity: 860 J/kg/K (dry, 20 C) x density 2.45 g/cm3 = 2.1 MJ/m3/K. "
        "Table 1 of Tourchi et al., arXiv:2608.02207 citing Bossart et al. (2017), Bossart & Thury (2011)."),
    "Salt rock (intact halite)": Material(
        "Salt rock (intact halite)", 5.4, 2.04,
        "Conductivity: 5.4 W/m/K at 300 K (Munson et al.; falls with temperature); 931 J/kg/K x 2190 kg/m3 "
        "= 2.04 MJ/m3/K. Table I and Eq. 1, Clayton (2010), Sandia SAND2010-0062C (WM2010)."),
}


def diffusivity_m2_per_yr(conductivity: float, heat_capacity_mj: float) -> float:
    return conductivity / (heat_capacity_mj * 1e6) * SECONDS_PER_YEAR


def build_problem(*, power_w_per_m: float, half_life_yr: float, conductivity: float,
                  heat_capacity_mj: float, rod_radius: float, domain_radius: float,
                  n_nodes: int, t_end_yr: float, T_init: float, T_bound: float,
                  source_mode: str = "volume") -> Problem:
    """Rod of radius `rod_radius` releasing `power_w_per_m` (W per metre of rod length at t=0),
    decaying with the given half-life, spread uniformly over the rod cross-section."""
    rho_c = heat_capacity_mj * 1e6
    q0 = power_w_per_m / (math.pi * rod_radius ** 2 * rho_c) * SECONDS_PER_YEAR   # K/yr
    return Problem(alpha=diffusivity_m2_per_yr(conductivity, heat_capacity_mj), q0=q0,
                   tau=half_life_yr / math.log(2.0), ra=rod_radius, rb=domain_radius,
                   n=n_nodes, t_end=t_end_yr, T_init=T_init, T_bound=T_bound,
                   source_mode=source_mode)


def deposited_power_ratio(p: Problem, weights) -> float:
    """Power actually deposited on the grid divided by the nominal pi*ra^2 (1.0 = exact)."""
    import numpy as np
    h, r = p.h, p.r
    hi = r + 0.5 * h
    lo = np.maximum(r - 0.5 * h, 0.0)
    lo[0] = 0.0
    area = math.pi * (hi ** 2 - lo ** 2)
    return float((weights * area).sum() / (math.pi * p.ra ** 2))
