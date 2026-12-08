# Decisions (v2 upgrade)

## Research (sources actually opened or returned by search)
- SKB TR-03-09, Hokmark and Faelth, *Thermal dimensioning of the deep repository* (opened, text extracted): https://skb.com/publication/21133/TR-03-09.pdf
  Canister surface limit 100 C; 7-exponential decay fit (Table 2-1); P(0) 1837.3 W (30 y fuel) / 1545.3 W (40 y); 1700 W reference;
  compound line source; 10 C uncertainty margin plus 10 C gap margin (80 C threshold); Forsmark: lambda 3.0, 2.08 MJ/m3/K, 12 C, 6.3-6.35 m at 40 m tunnel spacing.
- SKB R-09-04 (search snippet only: buffer must stay at or below 100 C): https://skb.com/publication/2031446/R-09-04.pdf
- Frontiers in Built Environment 2024, Olkiluoto 3D THM (snippet only: panels of 900 canisters, BWR/VVER/EPR): https://frontiersin.org/articles/10.3389/fbuil.2024.1465051/full
- EURAD review 2025 (snippet only: 90 C is the usual clay host-rock limit; Boom Clay, Callovo-Oxfordian/Cigeo, Opalinus): https://www.frontiersin.org/articles/10.3389/fnuen.2025.1436490/full
- Tools landscape (search snippets): COMSOL and FEFLOW/OpenGeoSys are full numerical THM codes (OpenGeoSys used in the German OpenWorkFlow thermal-dimensioning workflow);
  a Sandia/DBE benchmark describes semi-analytical tools used for whole-repository thermal analysis; a 2024 opinion paper says design exploration needs
  hundreds to millions of runs, which motivates fast simplified models; a 2021 surrogate-optimisation study used COMSOL with 19 evaluations (MAE 1.1 C).
- Persona: a safety-case or layout engineer (waste-management organisation or consultancy) who needs a quick first-pass "minimum canister spacing" and a sensitivity study before running a full 3D code.
- NOT found/verified: ONDRAF/Andra canister figures (only the generic 90 C clay figure above); Posiva EPR 1830 W / BWR 1700 W figures were not confirmed in an opened document (the EPR preset uses 1830 W as an illustrative input, with the TR-03-09 decay curve).

## Elephant / goldfish table

| Item | Elephant (constraints, history) | Goldfish (10 s) | Verdict |
|---|---|---|---|
| 1D radial solver, FTCS/CN | Validated vs C and analytic; keep exactly | Understandable teaching tool | KEEP |
| C code, validation page | Required intact; C implicit matrix bug documented | Credible | KEEP |
| Single-exponential decay | Real decay heat is a sum of exponentials | "Why 30 yr half-life?" | KEEP on Simulator page; ADD proper curve on new page |
| Repository page: SKB 7-exponential decay curve | Table 2-1 published; coefficients interpolate to 1700 W | Real numbers | ADD |
| Multi-canister superposition (tunnel array, 2D plan view) | Point/line sources are cheap: CPU only, <2 s | Answers the real design question | ADD |
| Minimum-spacing optimiser | brentq on monotone T(spacing); validated vs published 6.3-6.35 m, 7.5 m, 9.2 m | "How far apart?" in one number | ADD |
| Published-benchmark table on the page | Honest error shown (not hidden) | Builds trust | ADD |
| Temperature-dependent conductivity | TR-03-09 estimates under 3% effect (-0.10 %/C) and notes optional; nonlinear superposition invalid | Small value | CUT (documented limitation) |
| Plan-view map | Point-source approximation near canisters | Intuitive picture | IMPROVE (kept finite panel, labelled approximate) |
| CI, ruff, bandit, config | None existed | n/a | ADD |
