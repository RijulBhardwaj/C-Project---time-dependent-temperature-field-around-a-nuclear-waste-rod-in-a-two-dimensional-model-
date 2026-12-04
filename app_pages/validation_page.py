import json
import pathlib

import pandas as pd
import streamlit as st

from waste_rod import validation

st.title("Validation")
st.write("Correctness checks of the NumPy solver. Results below were produced by `scripts/validate.py`; "
         "the button re-runs them in this session.")
path = pathlib.Path(__file__).resolve().parent.parent / "validation_results.json"


@st.cache_data(show_spinner="Running validation...")
def fresh():
    return validation.run_all()


if st.button("Re-run all checks now"):
    res = fresh()
elif path.exists():
    res = json.loads(path.read_text())
else:
    res = fresh()

c = res["c_comparison"]
st.subheader("1. Against the C program (default case: n=19, dt=0.001, t=2)")
st.dataframe(pd.DataFrame([
    ("Python Crank-Nicolson, C's own matrix (bugs reproduced) vs C original", c["py_cn_legacy_matrix_vs_c_original"]),
    ("Python Crank-Nicolson (correct) vs C with -fix 1", c["py_cn_vs_c_fixed"]),
    ("Python FTCS, automatic stable dt vs C with -fix 1", c["py_ftcs_auto_dt_vs_c_fixed"]),
    ("Python FTCS, dt=0.001 vs C with -fix 1", c["py_ftcs_dt0.001_vs_c_fixed"]),
    ("Python Crank-Nicolson (correct) vs C original", c["py_cn_vs_c_original"]),
], columns=["comparison", "max abs difference (K)"]), hide_index=True)
st.caption(f"C original peak {c['c_peak_original']:.4f} K vs corrected {c['c_peak_fixed']:.4f} K: the original "
           "implicit matrix is wrong (see README).")

st.subheader("2. Gaussian diffusion (exact solution), max error and observed order")
g = res["gaussian"]
for key, label in (("ftcs", "FTCS, dt ~ h^2"), ("implicit_CN_dt~h^2", "Crank-Nicolson, dt ~ h^2")):
    st.write(f"**{label}**: observed orders {[round(o, 2) for o in g[key]['orders']]}")
    st.dataframe(pd.DataFrame(g[key]["rows"]), hide_index=True)
st.write(f"**Crank-Nicolson time order** (fixed grid): {[round(o, 2) for o in g['implicit_CN_time_order']['orders']]}")

st.subheader("3. Steady state with constant source (exact solution)")
for mode, label in (("volume", "volume-fraction source (app)"), ("node", "node-mask source (C program style)")):
    st.write(f"**{label}**: observed orders {[round(o, 2) for o in res['steady'][mode]['orders']]}")
    st.dataframe(pd.DataFrame(res["steady"][mode]["rows"]).drop(columns=["mode"]), hide_index=True)
