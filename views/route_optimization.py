import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import optimization as O
from views.common import PALETTE, explain, header

header("🚚 Route Optimisation",
       "The robot leaves the pharmacy, delivers to every ward once and returns. In what order should it visit them? "
       "This is the Travelling Salesman Problem, and the number of possible orders explodes as wards are added.",
       ["Travelling Salesman Problem", "Combinatorial optimisation", "Greedy heuristic", "2-opt local search",
        "Simulated annealing", "Genetic algorithm", "Metaheuristics"])

c1, c2, c3 = st.columns(3)
n_wards = c1.slider("Number of wards", 5, 60, 25)
seed = c2.number_input("Layout seed", 0, 9999, 3)
c3.metric("Possible round trips", f"{math.factorial(n_wards - 1) // 2:.2e}" if n_wards > 3 else "1")
points = O.random_wards(n_wards, int(seed))

with st.expander("⚙️ Algorithm settings"):
    a, b = st.columns(2)
    with a:
        st.markdown("**Simulated annealing**")
        sa_iter = st.slider("Iterations", 2000, 60000, 20000, 1000)
        sa_temp = st.slider("Starting temperature", 1.0, 100.0, 20.0)
        sa_cool = st.select_slider("Cooling rate", [0.999, 0.9995, 0.9998, 0.9999], value=0.9995)
    with b:
        st.markdown("**Genetic algorithm**")
        ga_pop = st.slider("Population", 20, 200, 80, 10)
        ga_gen = st.slider("Generations", 50, 600, 250, 25)
        ga_mut = st.slider("Mutation rate", 0.0, 0.8, 0.2, 0.05)

params = {"Simulated Annealing": dict(iterations=sa_iter, start_temp=sa_temp, cooling=sa_cool),
          "Genetic Algorithm": dict(population=ga_pop, generations=ga_gen, mutation_rate=ga_mut)}


@st.cache_data(show_spinner="Optimising routes...")
def run_all(points, seed, params_key):
    p = dict(params_key)
    return {s: O.solve(s, list(points), seed=seed, **dict(p.get(s, ()))) for s in O.SOLVERS}


key = tuple((k, tuple(sorted(v.items()))) for k, v in params.items())
results = run_all(tuple(points), int(seed), key)
best = min(results.values(), key=lambda r: r.length)

board = pd.DataFrame([{"Algorithm": s, "Route length": round(r.length, 1),
                       "vs best": f"+{(r.length / best.length - 1):.1%}" if r.length > best.length + 1e-9 else "best"}
                      for s, r in results.items()])
st.dataframe(board, hide_index=True, width="stretch")

pick = st.radio("Show route", O.SOLVERS, index=O.SOLVERS.index(best.solver), horizontal=True)
r = results[pick]

left, right = st.columns([3, 2])
with left:
    fig = go.Figure()
    xs = [points[i][0] for i in r.tour]
    ys = [points[i][1] for i in r.tour]
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=PALETTE[0], width=3), name="route")
    fig.add_scatter(x=[p[0] for p in points[1:]], y=[p[1] for p in points[1:]], mode="markers+text",
                    text=[str(i) for i in range(1, len(points))], textposition="top center",
                    marker=dict(size=11, color=PALETTE[3]), name="wards")
    fig.add_scatter(x=[points[0][0]], y=[points[0][1]], mode="markers", marker=dict(size=20, color=PALETTE[1], symbol="star"),
                    name="pharmacy")
    fig.update_layout(height=560, title=f"{pick}: {r.length:.1f} m", xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x"), legend=dict(orientation="h"), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
with right:
    conv = go.Figure()
    for i, (s, res) in enumerate(results.items()):
        if len(res.history) > 1:
            conv.add_scatter(y=res.history, mode="lines", name=s, line=dict(color=PALETTE[i]))
    conv.update_layout(title="How each algorithm improved", xaxis_title="Iteration (scaled per algorithm)",
                       yaxis_title="Best route length", height=360, legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(conv, width="stretch")
    st.caption("Simulated annealing is logged every 100 iterations, the genetic algorithm every generation, "
               "and 2-opt every improving move.")

explain("The four approaches",
        "- **Nearest neighbour** (greedy): always go to the closest unvisited ward. Fast, but on these layouts usually 5–20% longer than the best route found.\n"
        "- **2-opt local search:** if two route segments cross, reverse the section between them to uncross them. "
        "Repeat until no swap helps. Stops at a *local* optimum.\n"
        "- **Simulated annealing:** makes random 2-opt changes, and sometimes accepts a *worse* route, with probability "
        "e^(−Δ/T). The temperature T falls over time, so it explores early and settles later, escaping local optima.\n"
        "- **Genetic algorithm:** keeps a population of routes. The shortest ones are selected as parents, combined with "
        "**ordered crossover**, randomly **mutated** by reversing a section of the route, and the best few are carried over unchanged "
        "(**elitism**). One starting route comes from nearest neighbour, which gives evolution a head start.\n\n"
        "Checking every order is impossible beyond about 12 wards, so real delivery and logistics systems use heuristics "
        "and metaheuristics like these.")
