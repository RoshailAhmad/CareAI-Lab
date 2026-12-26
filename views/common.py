"""Shared helpers for every page: dataset picker, colours and small UI pieces."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import data

PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2", "#DB2777", "#65A30D"]
ACCENT = "#2563EB"


@st.cache_data(show_spinner=False)
def _load(name: str) -> pd.DataFrame:
    return data.load_builtin(name)


def dataset_picker() -> tuple[pd.DataFrame, str, str | None]:
    """Sidebar control shared by the data pages. Returns (df, name, suggested target)."""
    with st.sidebar:
        st.subheader("📁 Dataset")
        source = st.radio("Source", ["Built-in dataset", "Upload CSV"], horizontal=True, key="ds_source")
        if source == "Upload CSV":
            file = st.file_uploader("CSV file", type="csv", key="ds_upload")
            if file is not None:
                df = pd.read_csv(file)
                return df, file.name, None
            st.info("Upload a CSV, or switch back to a built-in dataset.")
        name = st.selectbox("Dataset", list(data.BUILTIN), key="ds_name")
        st.caption(data.BUILTIN[name]["about"])
        return _load(name), name, data.BUILTIN[name]["target"]


def header(title: str, subtitle: str, concepts: list[str] | None = None) -> None:
    st.title(title)
    st.write(subtitle)
    if concepts:
        st.markdown(" ".join(f"`{c}`" for c in concepts))
    st.divider()


def explain(title: str, body: str) -> None:
    with st.expander(f"📘 {title}"):
        st.markdown(body)
