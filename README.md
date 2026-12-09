# Waste Rod Thermal Simulator

**Live app:** [https://rijulbhardwaj-c-project---time-dependent--streamlit-app-njtnrz.streamlit.app/](https://rijulbhardwaj-c-project---time-dependent--streamlit-app-njtnrz.streamlit.app/)

[![ci](https://github.com/RijulBhardwaj/c-project---time-dependent-temperature-field-around-a-nuclear-waste-rod-in-a-two-dimensional-model-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/c-project---time-dependent-temperature-field-around-a-nuclear-waste-rod-in-a-two-dimensional-model-/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/c-project---time-dependent-temperature-field-around-a-nuclear-waste-rod-in-a-two-dimensional-model-&branch=main&mainModule=streamlit_app.py)

How hot does the rock or backfill around a decaying heat source get over time, and does it exceed a safety limit?
An engineering and teaching tool: a vectorised NumPy/SciPy solver, a Streamlit app, and the original C program
(`PSPPROJECT-1.c`) it was ported from and validated against.

**For:** students and engineers who want a quick, transparent estimate of the temperature around a heat-generating
canister (peak temperature, when it occurs, how long a limit is exceeded, how far out it is exceeded).
**Not for:** licensing or design decisions (see Limitations).

## Screenshots

<img src="docs/screenshots/sim.png" width="49%" alt="Simulator: temperature field, peak and time above limit">
<img src="docs/screenshots/repo.png" width="49%" alt="Repository layout: canister spacing optimiser">
<img src="docs/screenshots/validation.png" width="49%" alt="Validation against the C program and published benchmarks">

## Features

- Sliders: rod power per metre, decay half-life, conductivity, volumetric heat capacity (diffusivity is derived), grid nodes,
  domain radius, rod radius, simulated time, initial and boundary temperature, temperature limit, probe radius.
- Presets: granite, clay, salt rock (sourced values below).
- Outputs: animated heatmap with time slider (limit shown as a cyan contour), centre/probe/domain-maximum temperature vs time,
  peak temperature and time of peak, time above the limit (anywhere, centre, probe), largest radius ever above the limit,
  CSV download of the time series and of the radial fields.
- Validation page with the results below (re-runnable).
- Schemes: explicit FTCS with automatic stable dt, or implicit theta-scheme (Crank-Nicolson default) with sparse LU, stable for any dt.
  "Auto" uses FTCS unless it would need more than 250,000 steps.
- **Repository layout page:** canister spacing optimiser based on the SKB TR-03-09 KBS-3V method (see below).
- **Original C program** (`PSPPROJECT-1.c`) kept intact, buildable with `make`, with a `-fix 1` flag that corrects its implicit-matrix bugs.

## Use cases

- Safety-case and layout engineers at waste-management organisations and consultancies: a fast, transparent first pass (seconds, no 3D FE model) to explore power, conductivity, tunnel spacing and margin choices before running COMSOL/OpenGeoSys-class codes. Spacing sets rock volume and excavation cost.
- Students learning radial heat conduction, explicit versus implicit schemes and how to validate a numerical code against analytic solutions and an original C reference.
- Checking how long a limit temperature is exceeded, and how far out, around a decaying heat source.

## Quick start

```bash
pip install -r requirements-dev.txt
streamlit run streamlit_app.py
python -m pytest -q
python scripts/validate.py   # regenerate validation_results.json
```

Python 3.13. The C program needs gcc and make (warning-free with `-Wall -Wextra -std=c99 -pedantic`):

```bash
make && ./rod_c                         # defaults, same output as the original program
./rod_c -k 3153.6 -ra 25 -rb 100 -n 19 -t0 10 -tc 1 -dt 0.001 -m 2001 [-fix 1]
```

## Physics

The original program models a radially symmetric 2D problem (a rod seen in cross-section, infinitely long). With temperature
rise/temperature `u(r,t)`:

```text
du/dt = alpha * (u_rr + u_r / r) + Q(r,t),      0 < r < rb
Q(r,t) = q0 * exp(-t/tau)  for r < ra,  0 otherwise      (tau = half-life / ln 2)
u(r,0) = T_init,   u(rb,t) = T_bound,   du/dr(0,t) = 0
```

`alpha = lambda / (rho c)`. In the app `q0 = P' / (pi ra^2 rho c)` with `P'` the rod power per metre at t=0, spread uniformly
over the rod cross-section. In the C program `q0 = xk*t0/ra^2` (defaults: xk = alpha = 3153.6 m2/yr, ra = 25, rb = 100, t0 = 10, tau = 1, t = 0..2).

## Discretisation

Nodes `r_j = (j+1) h`, `h = rb/(n+1)`; central differences
`(u_{j+1} - 2u_j + u_{j-1})/h^2 + (u_{j+1} - u_{j-1})/(2 r_j h)`; the value at r=0 needed by node 0 is `(4u_0 - u_1)/3`
(quadratic with zero slope).

- **FTCS:** `u^{n+1} = u^n + dt (alpha L u^n + Q^n)`. Stable iff `alpha dt/h^2 <= 1/2` (Gershgorin: eigenvalues of the operator lie in `[-4 alpha/h^2, 0]`);
  the solver uses `dt = 0.9 h^2/(2 alpha)` and refuses larger dt.
- **Implicit:** theta-method; theta = 1/2 is Crank-Nicolson (second order in time), theta = 1 backward Euler; the tridiagonal matrix is factorised once (`scipy.sparse.linalg.splu`).
  ADI is not used: it splits the directions of a Cartesian 2D grid, and this model is already reduced to one radial dimension, where a direct tridiagonal solve is the natural implicit scheme.
- **Source on the grid:** `source_mode="volume"` (app) heats each node in proportion to the area of its annular cell inside the rod, so total power is exact
  (the app reports when the grid cannot resolve the rod); `"node"` (C program) heats nodes with `r_j < ra`, which is only first order.

## Validation

All numbers are produced by `python scripts/validate.py` and stored in `validation_results.json`.

**Against the C program, default case (n=19, dt=0.001, t=2, max abs difference over the 20 printed points, K):**

| comparison | max abs diff |
|---|---|
| Python CN reproducing the C matrix vs C original | 4.7e-9 (C prints 8 decimals) |
| Python CN (correct) vs C `-fix 1` | 4.8e-9 |
| Python FTCS (auto dt, 561 steps) vs C `-fix 1` | 7.3e-4 |
| Python FTCS (dt = 0.001) vs C `-fix 1` | 2.1e-4 |
| Python CN (correct) vs C original | 1.46 |

**Bugs found in the original C implicit matrix** (default behaviour is preserved, `-fix 1` corrects them): (1) row j of the lower
diagonal uses `c[j-1]` instead of `c[j]` in the LU factorisation (`w[j]=a[j]-v[j-1]*u[j-1]`), and (2) the left-hand side omits the r=0 ghost term in row 0 while the right-hand side includes it. The
original therefore reports a final peak of 0.190 K where the corrected scheme (and the independent explicit FTCS) give 1.653 K.
This is the main reason the Python result differs from the original C output; Python agrees with the corrected C to 5e-9.

**Against analytic solutions (max error, observed order from successive refinements):**

- 2D Gaussian (exact `u = (t0/t) exp(-r^2/(4 alpha t))`, alpha=1, rb=30, t from 1 to 2, n = 29..239): FTCS with dt ~ h^2 orders 1.67, 2.10, 2.05 (error 2.2e-2 -> 3.8e-4);
  Crank-Nicolson dt ~ h^2 orders 0.59, 1.63, 1.90 (error 6.8e-3 -> 4.0e-4); Crank-Nicolson time order on a fixed grid 2.01, 2.00, 2.00 (measured against a 64x finer dt).
- Steady state with constant source (exact log/parabola profile, backward Euler to t = 8 rb^2/alpha, n = 7..127): volume-fraction source orders 1.96-2.00
  (max error 0.0119 on a peak of 589.3 at n=127); node-mask source (C style) order 0.90-0.99 (error 13.4), confirming the C source treatment is first order.

## Material presets

Constant properties, room-temperature values.

| preset | lambda W/m/K | rho c MJ/m3/K | source |
|---|---|---|---|
| Granite (Forsmark) | 3.55 | 2.15 | Back, Wrafter, Sundberg, Rosen, *Thermal properties. Site descriptive modelling Forsmark - stage 2.2*, SKB R-07-47 (2007): mean conductivity of rock domain RFM029 (model 1.2) 3.55 W/m/K; Table 3-17 heat capacity of granite to granodiorite (101057) 2.15 MJ/m3/K. |
| Clay (Opalinus Clay) | 1.6 | 2.1 | Tourchi, Ziegler, Alimardani Lavasan, arXiv:2608.02207, Table 1 (citing Bossart & Thury 2011; Bossart et al. 2017): lambda 2.1 parallel / 1.2 perpendicular to bedding (geometric mean used), dry heat capacity 860 J/kg/K, density 2.45 g/cm3. Wet clay has a higher heat capacity. |
| Salt rock (halite) | 5.4 | 2.04 | Clayton, *Thermal analyses of a generic salt repository with high-level waste*, Sandia SAND2010-0062C (WM2010), Table I and Eq. 1 (after Munson et al.): lambda(300 K) = 5.4, 931 J/kg/K, 2190 kg/m3. Salt conductivity falls with temperature (lambda ~ 5.4 (300/T)^1.14), so a constant 5.4 is optimistic at high temperature. |

Other defaults (500 W/m, half-life 30 yr, rod radius 0.5 m, limit 100 C, 15 C ambient) are illustrative round numbers, not taken from a specific design.
The 30 yr half-life is chosen near that of Cs-137/Sr-90, which dominate early decay heat; real decay heat is a sum of many exponentials.

## Repository layout: canister spacing

The question: how far apart must canisters be so that the canister surface stays below 100 C? The **Repository layout** page implements the
KBS-3V analytical method of SKB TR-03-09 (https://skb.com/publication/21133/TR-03-09.pdf):

- canister power from the published 7-exponential fit (Table 2-1; interpolated to 1700 W), not a single half-life;
- rock-wall temperature at canister mid-height = superposition of the reference canister and its two nearest neighbours (compound line sources) and all other
  canisters of an infinite array of tunnels (point sources), via the exact step response and a discrete convolution with the decay curve;
- plus the steady temperature drop across the bentonite buffer (TR-03-09 Eq. 3-4, mid-height flux 0.92 x mean surface flux);
- an optimiser (`waste_rod.repository.min_spacing`, Brent's method) for the minimum canister spacing with `limit - margin` as the target;
- plan-view map of rock temperature for a finite panel; spacing-vs-peak curve.

Validation against numbers printed in TR-03-09 (run on the page and in `tests/test_repository.py`):

| case | published | this model |
|---|---|---|
| Aberg, 1625 W, 7.5 m, rock 2.8 W/m/K, 15 C: peak canister surface | 77.6 C | 77.85 C |
| Forsmark (1700 W, 3.0 W/m/K, 2.08 MJ/m3/K, 12 C, 40 m tunnels), 80 C allowed: min. spacing | ~6.3-6.35 m | 6.46 m |
| same, 75 C allowed (Fig 11-2) | ~7.5 m | 7.55 m |
| same, 70 C allowed (Fig 11-2) | 9.2 m | 9.28 m |

Deviations of 0.05-0.25 C and 0.05-0.15 m. The 77.6 C text in TR-03-09 cites Fig 5-7 (1700 W) and Fig 5-9 (1625 W); 1625 W is the Aberg reference power, which this table uses
(at 1700 W the model gives 80.5 C). Dimensions used (4.835 m canister, 0.525 m radius, 1.75 m hole) are from the same report.

## Limitations

- Radially symmetric 2D cross-section of an infinitely long rod: no axial heat loss, no repository layout, no neighbouring canisters.
- Constant, isotropic, homogeneous properties (real conductivity varies with temperature, saturation and bedding; no water flow, no gap or buffer between rod and rock).
- Single exponential decay, uniform power over the rod cross-section.
- Fixed temperature at the outer radius: if heat diffuses beyond it (the app warns) results are too cool.
- The grid is uniform; resolving a small rod in a big domain needs many nodes and, for FTCS, many steps.
- Preset values are literature means, not site-specific design values.
- Repository page: KBS-3V only; no gaps (covered by the margin); constant conductivity (TR-03-09 estimates under 3% effect); homogeneous rock; no ground surface; tunnel/backfill not modelled; the infinite array is conservative for a finite panel. Not for licensing.

## Tests and CI

`python -m pytest -q` and `ruff check .` run 28 tests: solver, validation against the C program, the 4 published SKB benchmarks, the repository model and AppTest smoke tests. CI (`.github/workflows/ci.yml`) runs the same on every push and pull request.

## Project structure

```text
streamlit_app.py     # app entry point
app_pages/           # simulator, validation_page, repository pages
waste_rod/           # solver, physics, metrics, plots, validation, repository model
scripts/validate.py  # regenerates validation_results.json
tests/               # solver, repository and app tests
PSPPROJECT-1.c       # original C program; built by the Makefile
docs/                # DECISIONS.md and screenshots
```

## Deploy

Use the "Deploy to Streamlit" badge above: branch `main`, main file `streamlit_app.py`, Python 3.13. No secrets.

## Data and licences

Material presets come from the cited literature; the benchmark numbers are from SKB TR-03-09. The C program is the original coursework code (`PSPPROJECT-1.c`). No third-party datasets are bundled. No LICENSE file is present.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
