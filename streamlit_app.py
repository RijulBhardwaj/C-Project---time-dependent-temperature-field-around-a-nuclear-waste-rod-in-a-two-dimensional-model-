"""Waste Rod Thermal Simulator - entry point."""
import streamlit as st

st.set_page_config(page_title="Waste Rod Thermal Simulator", layout="wide")
pg = st.navigation([
    st.Page("app_pages/simulator.py", title="Simulator", default=True),
    st.Page("app_pages/repository.py", title="Repository layout"),
    st.Page("app_pages/validation_page.py", title="Validation"),
])
pg.run()
