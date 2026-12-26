"""CareAI Lab: an end-to-end AI and machine learning workbench with a hospital theme.

Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="CareAI Lab", page_icon="🏥", layout="wide")

pages = {
    "Overview": [
        st.Page("views/home.py", title="Home", icon="🏠", default=True),
    ],
    "Machine Learning": [
        st.Page("views/data_explorer.py", title="Data Explorer", icon="📊"),
        st.Page("views/automl.py", title="AutoML Studio", icon="🤖"),
        st.Page("views/clustering.py", title="Clustering & PCA", icon="🧩"),
        st.Page("views/nn_playground.py", title="Neural Network Playground", icon="🧠"),
    ],
    "AI Planning & Agents": [
        st.Page("views/pathfinding.py", title="Pathfinding", icon="🗺️"),
        st.Page("views/route_optimization.py", title="Route Optimisation", icon="🚚"),
        st.Page("views/reinforcement.py", title="Reinforcement Learning", icon="🎮"),
    ],
}

st.navigation(pages).run()
