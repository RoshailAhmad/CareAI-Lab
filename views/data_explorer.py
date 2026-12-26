import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import data
from views.common import PALETTE, dataset_picker, explain, header

df, name, target = dataset_picker()

header("📊 Data Explorer",
       "Profile a dataset before modelling it: structure, quality issues, distributions, outliers and relationships.",
       ["Exploratory Data Analysis", "Data quality", "IQR outliers", "Correlation", "Class imbalance"])

q = data.quality_score(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{q['rows']:,}")
c2.metric("Columns", q["columns"])
c3.metric("Missing cells", f"{q['missing_cells_pct']}%")
c4.metric("Duplicate rows", q["duplicate_rows"])

warnings = []
if q["missing_cells_pct"] > 0:
    worst = df.isna().mean().sort_values(ascending=False)
    warnings.append(f"Missing values, most in **{worst.index[0]}** ({worst.iloc[0]:.0%}).")
if q["duplicate_rows"]:
    warnings.append(f"{q['duplicate_rows']} duplicate rows.")
if q["id_like_columns"]:
    warnings.append(f"ID-like columns (one value per row, useless for prediction): {', '.join(q['id_like_columns'])}.")
if q["constant_columns"]:
    warnings.append(f"Constant columns: {', '.join(q['constant_columns'])}.")
if warnings:
    st.warning("**Data quality checks**\n\n" + "\n".join(f"- {w}" for w in warnings))
else:
    st.success("No missing values, duplicates or ID columns found.")

tab_overview, tab_dist, tab_rel, tab_target = st.tabs(["Overview", "Distributions & outliers", "Relationships", "Target"])

with tab_overview:
    st.subheader("Preview")
    st.dataframe(df.head(20), width="stretch")
    st.subheader("Column profile")
    st.dataframe(data.profile(df), width="stretch")
    num = df.select_dtypes("number")
    if not num.empty:
        st.subheader("Statistical summary")
        st.dataframe(num.describe().T.round(2), width="stretch")
    miss = df.isna().mean().mul(100).round(1)
    miss = miss[miss > 0].sort_values()
    if not miss.empty:
        st.subheader("Missing values")
        st.plotly_chart(px.bar(miss, orientation="h", labels={"value": "% missing", "index": ""},
                               color_discrete_sequence=[PALETTE[1]]).update_layout(showlegend=False, height=300),
                        width="stretch")

with tab_dist:
    col = st.selectbox("Column", df.columns, key="dist_col")
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        left, right = st.columns([3, 2])
        with left:
            fig = px.histogram(df, x=col, nbins=30, marginal="box", color_discrete_sequence=[PALETTE[0]])
            st.plotly_chart(fig, width="stretch")
        with right:
            n_out, lo, hi = data.iqr_outliers(s)
            st.metric("Outliers (1.5 × IQR rule)", n_out)
            st.caption(f"Values outside {lo:,.2f} to {hi:,.2f} count as outliers.")
            st.metric("Skewness", f"{s.skew():.2f}")
            st.caption("Near 0 is symmetric; above 1 or below -1 is strongly skewed.")
            st.metric("Missing", int(s.isna().sum()))
    else:
        counts = s.value_counts(dropna=False).rename_axis(col).reset_index(name="count")
        counts["percent"] = (counts["count"] / counts["count"].sum() * 100).round(1)
        left, right = st.columns([3, 2])
        left.plotly_chart(px.bar(counts.head(20), x=col, y="count", text="percent",
                                 color_discrete_sequence=[PALETTE[0]]), width="stretch")
        right.dataframe(counts, width="stretch", hide_index=True)
    explain("Outliers and the IQR rule",
            "The interquartile range (IQR) is the spread of the middle 50% of values (Q3 − Q1). "
            "Values more than 1.5 × IQR below Q1 or above Q3 are flagged as outliers. This is the same rule "
            "a box plot uses to draw its whiskers. Outliers can be errors, or real but rare cases worth keeping.")

with tab_rel:
    num_cols = df.select_dtypes("number").columns.tolist()
    if len(num_cols) >= 2:
        method = st.radio("Correlation", ["pearson", "spearman"], horizontal=True,
                          help="Pearson measures straight-line relationships; Spearman measures any steady increase or decrease.")
        shown = num_cols[:15]
        corr = df[shown].corr(method=method).round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  aspect="auto").update_layout(height=550), width="stretch")
        if len(num_cols) > 15:
            st.caption(f"Showing the first 15 of {len(num_cols)} numeric columns.")
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
                 .rename("correlation").reset_index().assign(abs=lambda d: d["correlation"].abs())
                 .sort_values("abs", ascending=False).drop(columns="abs").head(5))
        st.markdown("**Strongest relationships**")
        st.dataframe(pairs.rename(columns={"level_0": "column A", "level_1": "column B"}), hide_index=True)
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X axis", num_cols, index=0)
        y = c2.selectbox("Y axis", num_cols, index=1)
        colour = c3.selectbox("Colour by", ["(none)"] + df.columns.tolist(),
                              index=(df.columns.tolist().index(target) + 1) if target in df.columns else 0)
        st.plotly_chart(px.scatter(df, x=x, y=y, color=None if colour == "(none)" else df[colour].astype(str),
                                   opacity=0.7, color_discrete_sequence=PALETTE), width="stretch")
    else:
        st.info("This dataset needs at least two numeric columns for correlations.")

with tab_target:
    tcol = st.selectbox("Target column", df.columns,
                        index=df.columns.tolist().index(target) if target in df.columns else len(df.columns) - 1)
    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t) and t.nunique() > 10:
        st.plotly_chart(px.histogram(df, x=tcol, nbins=30, color_discrete_sequence=[PALETTE[2]]), width="stretch")
        st.caption("A numeric target with many values means a **regression** problem.")
    else:
        counts = t.astype(str).value_counts()
        ratio = counts.max() / counts.min()
        st.plotly_chart(px.pie(values=counts.values, names=counts.index, hole=0.45,
                               color_discrete_sequence=PALETTE), width="stretch")
        st.caption("A target with a few categories means a **classification** problem.")
        if ratio > 3:
            st.warning(f"Imbalanced classes: the largest class is {ratio:.1f}× the smallest. "
                       "Accuracy can mislead here, so look at precision, recall and F1 too.")
        else:
            st.success(f"Classes are reasonably balanced (largest is {ratio:.1f}× the smallest).")
