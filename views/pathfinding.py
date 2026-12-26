import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import search as S
from views.common import PALETTE, explain, header

header("🗺️ Pathfinding",
       "A hospital robot must deliver emergency supplies. Compare five search algorithms on the hospital floor "
       "plan and on a random maze, step by step.",
       ["State-space search", "BFS", "DFS", "Uniform-Cost Search", "Greedy Best-First", "A*",
        "Admissible heuristics", "Frontier & explored set"])

st.dataframe(pd.DataFrame([{"Algorithm": a, "Type": t, "How it chooses the next node": d}
                           for a, (t, d) in S.ALGORITHM_INFO.items()]), hide_index=True, width="stretch")

tab_hospital, tab_grid = st.tabs(["🏥 Hospital floor", "🧱 Maze grid"])

# =========================================================== hospital graph
with tab_hospital:
    nodes = list(S.HOSPITAL_LOCATIONS)
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox("Start", nodes, index=0)
    goal = c2.selectbox("Goal", nodes, index=nodes.index("Emergency_Ward"))
    algo = c3.selectbox("Algorithm", S.ALGORITHMS, index=4)

    edges = sorted({tuple(sorted((a, b))) for a in S.build_hospital_graph() for b in S.build_hospital_graph()[a]})
    with st.expander("🚧 Corridor congestion (makes a corridor slower)"):
        jammed = st.multiselect("Congested corridors", [f"{a} ↔ {b}" for a, b in edges])
        factor = st.slider("Congestion factor", 1.5, 10.0, 4.0, 0.5)
    congestion = {tuple(e.split(" ↔ ")): factor for e in jammed}
    graph = S.build_hospital_graph(congestion)

    res = S.run_on_graph(algo, graph, start, goal)
    all_results = {a: S.run_on_graph(a, graph, start, goal) for a in S.ALGORITHMS}
    best_cost = min(r.cost for r in all_results.values())

    def draw(result):
        fig = go.Figure()
        on_path = set(zip(result.path, result.path[1:])) if result.found else set()
        for a, b in edges:
            xa, ya = S.HOSPITAL_LOCATIONS[a]
            xb, yb = S.HOSPITAL_LOCATIONS[b]
            used = (a, b) in on_path or (b, a) in on_path
            busy = (a, b) in congestion or (b, a) in congestion
            fig.add_scatter(x=[xa, xb], y=[ya, yb], mode="lines", hoverinfo="skip", showlegend=False,
                            line=dict(color=PALETTE[2] if used else (PALETTE[1] if busy else "#cbd5e1"),
                                      width=7 if used else 2, dash="dot" if busy and not used else "solid"))
            fig.add_annotation(x=(xa + xb) / 2, y=(ya + yb) / 2, text=f"{graph[a][b]:.1f}", showarrow=False,
                               font=dict(size=10, color="#475569"), bgcolor="white")
        order = {n: i + 1 for i, n in enumerate(result.expanded)}
        colours = [PALETTE[0] if n == start else PALETTE[1] if n == goal else
                   (PALETTE[3] if n in order else "#e2e8f0") for n in nodes]
        fig.add_scatter(x=[S.HOSPITAL_LOCATIONS[n][0] for n in nodes], y=[S.HOSPITAL_LOCATIONS[n][1] for n in nodes],
                        mode="markers+text", text=[n.replace("_", " ") for n in nodes], textposition="top center",
                        marker=dict(size=26, color=colours, line=dict(width=2, color="white")),
                        hovertext=[f"{n}<br>expanded #{order[n]}" if n in order else f"{n}<br>not expanded" for n in nodes],
                        hoverinfo="text", showlegend=False)
        fig.add_scatter(x=[S.HOSPITAL_LOCATIONS[n][0] for n in order], y=[S.HOSPITAL_LOCATIONS[n][1] for n in order],
                        mode="text", text=[str(order[n]) for n in order], textfont=dict(color="white", size=12),
                        hoverinfo="skip", showlegend=False)
        fig.update_layout(height=520, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                          margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
        return fig

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(draw(res), width="stretch")
        st.caption("Numbers on nodes show the order they were expanded. Green = path found, red dotted = congested, "
                   "orange = expanded, grey = never looked at.")
    with right:
        if res.found:
            st.success(f"**{algo}** route: {' → '.join(p.replace('_', ' ') for p in res.path)}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Path cost", f"{res.cost:.2f}")
            m2.metric("Nodes expanded", res.nodes_expanded)
            m3.metric("Max frontier", res.max_frontier)
            if res.cost > best_cost + 1e-9:
                st.warning(f"Not optimal: the cheapest route costs {best_cost:.2f}.")
            else:
                st.info("This is the cheapest route.")
        else:
            st.error("No route found.")
        st.markdown("**Step-by-step trace**")
        trace = pd.DataFrame(res.trace)
        trace["frontier"] = trace["frontier"].apply(lambda f: ", ".join(map(str, f)))
        st.dataframe(trace, hide_index=True, width="stretch", height=300)

    st.markdown("#### All five algorithms on this problem")
    comp = pd.DataFrame([{"Algorithm": a, "Path cost": round(r.cost, 2), "Steps": len(r.path) - 1 if r.found else None,
                          "Nodes expanded": r.nodes_expanded, "Max frontier": r.max_frontier,
                          "Optimal": "✅" if abs(r.cost - best_cost) < 1e-9 else "❌"} for a, r in all_results.items()])
    left, right = st.columns([3, 2])
    left.dataframe(comp, hide_index=True, width="stretch")
    right.plotly_chart(px.bar(comp, x="Algorithm", y="Nodes expanded", color="Optimal",
                              color_discrete_map={"✅": PALETTE[2], "❌": PALETTE[1]}).update_layout(height=280),
                       width="stretch")
    explain("Why A* wins",
            "A* adds two numbers for every node: **g(n)**, the cost already travelled, and **h(n)**, an estimate of the "
            "cost still to go. Here h(n) is the straight-line distance to the goal. A corridor can never be shorter "
            "than a straight line, so the estimate never overestimates: the heuristic is **admissible**, which "
            "guarantees A* finds the cheapest route. Because it aims at the goal, it usually expands fewer nodes than "
            "UCS. Greedy uses only h(n), so it's quick but can be fooled, especially when corridors are congested.")

# =========================================================== grid maze
with tab_grid:
    c1, c2, c3, c4 = st.columns(4)
    size = c1.slider("Grid size", 10, 40, 25)
    density = c2.slider("Wall density", 0.0, 0.45, 0.28, 0.01)
    seed = c3.number_input("Maze seed", 0, 9999, 7)
    diagonal = c4.toggle("Diagonal moves", value=False)
    c5, c6 = st.columns(2)
    heuristic = c5.selectbox("Heuristic (for Greedy and A*)", list(S.GRID_HEURISTICS),
                             index=2 if diagonal else 0)
    algo_g = c6.selectbox("Algorithm", S.ALGORITHMS, index=4, key="grid_algo")
    if diagonal and heuristic == "Manhattan":
        st.warning("Manhattan distance overestimates when diagonal moves are allowed, so it isn't admissible and "
                   "A* may not find the shortest path. Use Octile or Euclidean.")

    grid = S.make_grid(size, size, density, int(seed))
    start_g, goal_g = (0, 0), (size - 1, size - 1)
    res_g = S.run_on_grid(algo_g, grid, start_g, goal_g, heuristic, diagonal)

    z = np.array(grid, dtype=float) * -1  # walls -1, free 0
    for i, cell in enumerate(res_g.expanded):
        z[cell] = 1 + i / max(len(res_g.expanded), 1)  # explored cells shaded by expansion order
    fig = go.Figure(go.Heatmap(z=z, colorscale=[[0, "#1e293b"], [0.33, "#1e293b"], [0.34, "white"], [0.5, "white"],
                                                 [0.51, "#fde68a"], [1, "#f97316"]],
                               zmin=-1, zmax=2, showscale=False, hoverinfo="skip"))
    if res_g.found:
        fig.add_scatter(x=[c for r, c in res_g.path], y=[r for r, c in res_g.path], mode="lines",
                        line=dict(color=PALETTE[0], width=5), name="path")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=16, color=PALETTE[2], symbol="square"), name="start")
    fig.add_scatter(x=[size - 1], y=[size - 1], mode="markers", marker=dict(size=16, color=PALETTE[1], symbol="star"),
                    name="goal")
    fig.update_layout(height=600, yaxis=dict(autorange="reversed", scaleanchor="x", visible=False),
                      xaxis=dict(visible=False), margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))

    left, right = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch")
    left.caption("Dark = wall. Yellow to orange = cells explored (darker = later). Blue line = path found.")
    with right:
        if res_g.found:
            st.metric("Path length", f"{res_g.cost:.1f}")
        else:
            st.error("No path: walls block the goal. Lower the density or change the seed.")
        st.metric("Cells explored", f"{res_g.nodes_expanded} of {sum(r.count(0) for r in grid)} free cells")
        st.metric("Max frontier size", res_g.max_frontier)
        rows = []
        for a in S.ALGORITHMS:
            r = S.run_on_grid(a, grid, start_g, goal_g, heuristic, diagonal)
            rows.append({"Algorithm": a, "Path length": round(r.cost, 1) if r.found else None,
                         "Cells explored": r.nodes_expanded, "Max frontier": r.max_frontier})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    explain("What to look for",
            "- **BFS** spreads out in rings, exploring almost everything, but finds the path with the fewest moves.\n"
            "- **DFS** dives down one corridor at a time, so its path is often long and winding.\n"
            "- **UCS** behaves like BFS here because every move costs the same.\n"
            "- **Greedy** heads straight for the goal and explores very little, but can take detours.\n"
            "- **A\\*** explores a narrow band towards the goal and still finds the shortest path.\n\n"
            "Switch the heuristic to *Zero* and A* turns into UCS: proof that the heuristic is what saves the work.")
