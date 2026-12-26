import streamlit as st

st.title("🏥 CareAI Lab")
st.markdown(
    "#### An end-to-end AI and machine learning workbench, built around a hospital\n"
    "Analyse patient data, train and explain prediction models, and run the AI behind a "
    "hospital delivery robot: how it finds paths, plans multi-stop routes and learns from experience."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Modules", "7")
c2.metric("ML models", "15+")
c3.metric("Search & optimisation algorithms", "9")
c4.metric("RL algorithms", "2")

st.divider()
st.subheader("What's inside")

left, right = st.columns(2)
with left:
    st.markdown("##### 🤖 Machine learning")
    st.page_link("views/data_explorer.py", label="**Data Explorer**: profiling, data quality, outliers, correlations", icon="📊")
    st.page_link("views/automl.py", label="**AutoML Studio**: train 8 models, tune, explain and predict", icon="🤖")
    st.page_link("views/clustering.py", label="**Clustering & PCA**: K-Means, DBSCAN, hierarchical, anomalies", icon="🧩")
    st.page_link("views/nn_playground.py", label="**Neural Network Playground**: watch a network learn", icon="🧠")
with right:
    st.markdown("##### 🦾 AI planning and agents")
    st.page_link("views/pathfinding.py", label="**Pathfinding**: BFS, DFS, UCS, Greedy and A* on a hospital map and a maze", icon="🗺️")
    st.page_link("views/route_optimization.py", label="**Route Optimisation**: TSP with 2-opt, simulated annealing and a genetic algorithm", icon="🚚")
    st.page_link("views/reinforcement.py", label="**Reinforcement Learning**: Q-learning and SARSA agents", icon="🎮")

st.divider()
st.subheader("The story")
st.markdown(
    "1. **Understand the data.** Explore patient datasets and check their quality before trusting them.\n"
    "2. **Predict.** Train models that diagnose tumours, estimate diabetes progression or flag heart-disease risk, "
    "compare them fairly with cross-validation, and see which features drive each prediction.\n"
    "3. **Find structure.** Group similar patients without labels and spot unusual records.\n"
    "4. **Move.** A delivery robot finds the fastest corridor route, even when corridors are congested.\n"
    "5. **Plan.** It orders a round of deliveries to many wards so the total distance is as short as possible.\n"
    "6. **Learn.** Without being given a map, it learns by trial and error to reach a ward and avoid wet floors."
)

st.info("Pick a page in the sidebar. Every page explains the AI or ML concept it uses in a 📘 box.")
