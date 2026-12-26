import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import unsupervised as un
from views.common import PALETTE, dataset_picker, explain, header

df, name, target = dataset_picker()

header("🧩 Clustering & PCA",
       "Find groups of similar patients without using any labels, squeeze many features into 2D to see them, "
       "and flag unusual records.",
       ["Unsupervised learning", "K-Means", "DBSCAN", "Hierarchical clustering", "Elbow method",
        "Silhouette score", "PCA", "Isolation Forest"])

num_cols = [c for c in df.select_dtypes("number").columns if c != target and df[c].nunique() > 2]
if len(num_cols) < 2:
    st.error("This dataset needs at least two numeric columns.")
    st.stop()

features = st.multiselect("Features to cluster on", num_cols, default=num_cols[: min(8, len(num_cols))])
if len(features) < 2:
    st.warning("Pick at least two features.")
    st.stop()

X = un.numeric_matrix(df, features)
Z, var, pca_model = un.pca(X, 2)

tab_cluster, tab_pca, tab_anomaly = st.tabs(["Clustering", "PCA", "Anomaly detection"])

with tab_cluster:
    left, right = st.columns([1, 2])
    with left:
        method = st.radio("Algorithm", ["K-Means", "Hierarchical (Agglomerative)", "DBSCAN"])
        if method == "DBSCAN":
            eps = st.slider("eps (neighbourhood radius)", 0.3, 5.0, 2.0, 0.1)
            min_samples = st.slider("min_samples", 2, 30, 8)
            k, linkage = 3, "ward"
        else:
            k = st.slider("Number of clusters (k)", 2, 10, 2 if target and df[target].nunique() == 2 else 3)
            linkage = st.selectbox("Linkage", ["ward", "complete", "average"]) if method.startswith("Hier") else "ward"
            eps, min_samples = 1.5, 5
    labels = un.cluster(X, method, k=k, eps=eps, min_samples=min_samples, linkage=linkage)
    quality = un.cluster_quality(X, labels)
    with left:
        st.metric("Clusters found", quality["clusters"])
        if "silhouette" in quality:
            st.metric("Silhouette score", f"{quality['silhouette']:.3f}", help="From -1 to 1. Higher means tighter, better-separated clusters.")
            st.metric("Davies-Bouldin", f"{quality['Davies-Bouldin']:.3f}", help="Lower is better.")
        if quality["noise points"]:
            st.metric("Noise points", quality["noise points"], help="DBSCAN leaves points in sparse areas unassigned (-1).")
    with right:
        plot = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1],
                             "cluster": np.where(labels == -1, "noise", labels.astype(str))})
        hover = {}
        if target in df.columns:
            plot["actual label"] = df[target].astype(str).to_numpy()
            hover = {"actual label": True}
        st.plotly_chart(px.scatter(plot, x="PC1", y="PC2", color="cluster", hover_data=hover, opacity=0.75,
                                   color_discrete_sequence=PALETTE, title="Clusters shown in PCA space")
                        .update_layout(height=470), width="stretch")
    if target in df.columns and df[target].nunique() <= 10:
        st.markdown("**Do the clusters match the real labels?** (the model never saw them)")
        st.dataframe(pd.crosstab(pd.Series(labels, name="cluster"), df[target].reset_index(drop=True).rename("actual")),
                     width="stretch")
    st.markdown("**Cluster profiles** (average of each feature)")
    st.dataframe(un.cluster_profile(df.reset_index(drop=True), features, labels), width="stretch")

    if method != "DBSCAN":
        with st.expander("📈 Choosing k: elbow method and silhouette"):
            curve = un.elbow(X, 10)
            fig = go.Figure()
            fig.add_scatter(x=curve["k"], y=curve["inertia"], name="Inertia (elbow)", mode="lines+markers",
                            line=dict(color=PALETTE[0]))
            fig.add_scatter(x=curve["k"], y=curve["silhouette"], name="Silhouette", mode="lines+markers",
                            yaxis="y2", line=dict(color=PALETTE[1]))
            fig.update_layout(xaxis_title="k", yaxis=dict(title="Inertia"),
                              yaxis2=dict(title="Silhouette", overlaying="y", side="right"), height=380)
            st.plotly_chart(fig, width="stretch")
            best_k = int(curve.loc[curve["silhouette"].idxmax(), "k"])
            st.caption(f"The highest silhouette score is at **k = {best_k}**. On the inertia line, look for the "
                       "'elbow' where adding clusters stops helping much.")
    explain("How the algorithms differ",
            "- **K-Means** places *k* centres and assigns each point to the nearest one, moving the centres until they settle. "
            "Fast, but assumes round clusters of similar size.\n"
            "- **Hierarchical** starts with every point as its own cluster and merges the closest pairs step by step.\n"
            "- **DBSCAN** grows clusters from dense regions and labels isolated points as noise. It finds odd shapes and "
            "doesn't need *k*, but is sensitive to `eps`.\n\n"
            "Features are standardised first, so a feature measured in large numbers doesn't dominate the distances.")

with tab_pca:
    full = un.pca(X, len(features))[1]
    cum = np.cumsum(full)
    fig = go.Figure()
    fig.add_bar(x=[f"PC{i+1}" for i in range(len(full))], y=full, name="Each component", marker_color=PALETTE[0])
    fig.add_scatter(x=[f"PC{i+1}" for i in range(len(full))], y=cum, name="Cumulative", mode="lines+markers",
                    line=dict(color=PALETTE[1]))
    fig.update_layout(yaxis_title="Share of variance explained", height=380)
    st.plotly_chart(fig, width="stretch")
    need = int(np.searchsorted(cum, 0.9) + 1)
    st.write(f"The first 2 components keep **{var.sum():.0%}** of the information. "
             f"**{need} of {len(features)}** components keep 90%.")
    loadings = pd.DataFrame(pca_model.components_.T, index=features, columns=["PC1", "PC2"]).round(3)
    st.markdown("**Loadings:** how much each feature contributes to each component")
    st.dataframe(loadings.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1), width="stretch")
    explain("Principal Component Analysis",
            "PCA finds new axes (components) that capture as much of the spread in the data as possible. "
            "The first component points in the direction of greatest variation, the second is at right angles to it, "
            "and so on. Keeping only the first few compresses the data and lets you plot many features in 2D.")

with tab_anomaly:
    contamination = st.slider("Expected share of unusual records", 0.01, 0.2, 0.05, 0.01)
    flags = un.anomalies(X, contamination)
    plot = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "status": np.where(flags, "anomaly", "normal")})
    st.plotly_chart(px.scatter(plot, x="PC1", y="PC2", color="status", opacity=0.75,
                               color_discrete_map={"normal": "#94a3b8", "anomaly": PALETTE[1]})
                    .update_layout(height=430), width="stretch")
    st.write(f"**{int(flags.sum())} records** flagged as unusual.")
    st.dataframe(df.reset_index(drop=True).loc[flags, features].head(20), width="stretch")
    explain("Isolation Forest",
            "Builds random trees that split the data at random points. Unusual records are easier to isolate, so they "
            "end up near the top of the trees after only a few splits. In healthcare this can surface data-entry errors "
            "or patients who need a closer look.")
