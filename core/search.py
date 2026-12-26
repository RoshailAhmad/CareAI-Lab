"""Search algorithms for the hospital robot.

One generic engine runs five algorithms (BFS, DFS, UCS, Greedy Best-First, A*)
on any problem that can list neighbours with step costs: the hospital floor
graph and the grid maze both use it.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from typing import Callable, Hashable, Iterable

Node = Hashable
NeighbourFn = Callable[[Node], Iterable[tuple[Node, float]]]
HeuristicFn = Callable[[Node], float]

ALGORITHMS = ["BFS", "DFS", "UCS", "Greedy Best-First", "A*"]

ALGORITHM_INFO = {
    "BFS": ("Uninformed", "Expands the shallowest node first (FIFO queue). Fewest steps, ignores cost."),
    "DFS": ("Uninformed", "Expands the deepest node first (LIFO stack). Low memory, not optimal."),
    "UCS": ("Uninformed", "Expands the cheapest path so far, f(n) = g(n). Optimal for positive costs."),
    "Greedy Best-First": ("Informed", "Expands the node that looks closest to the goal, f(n) = h(n). Fast, not optimal."),
    "A*": ("Informed", "Expands the node with the lowest f(n) = g(n) + h(n). Optimal with an admissible heuristic."),
}


@dataclass
class SearchResult:
    algorithm: str
    path: list | None
    cost: float
    expanded: list = field(default_factory=list)  # nodes in the order they were expanded
    max_frontier: int = 0
    trace: list = field(default_factory=list)  # per-step snapshots for the step table

    @property
    def found(self) -> bool:
        return self.path is not None

    @property
    def nodes_expanded(self) -> int:
        return len(self.expanded)


def _reconstruct(came_from: dict, node: Node) -> list:
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    return path[::-1]


def search(
    algorithm: str,
    start: Node,
    goal: Node,
    neighbours: NeighbourFn,
    heuristic: HeuristicFn | None = None,
    record_trace: bool = False,
    max_expansions: int = 200_000,
) -> SearchResult:
    """Run one of ALGORITHMS from start to goal (graph search, no re-expansion)."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    h = heuristic or (lambda n: 0.0)
    tie = count()  # tie-breaker so the heap never compares nodes

    def priority(g: float, n: Node) -> float:
        if algorithm == "UCS":
            return g
        if algorithm == "Greedy Best-First":
            return h(n)
        return g + h(n)  # A*

    came_from: dict = {}
    g_cost = {start: 0.0}
    closed: set = set()
    result = SearchResult(algorithm, None, math.inf)

    if algorithm in ("BFS", "DFS"):
        frontier: deque = deque([start])
        in_frontier = {start}
        pop = frontier.popleft if algorithm == "BFS" else frontier.pop
        while frontier and len(result.expanded) < max_expansions:
            result.max_frontier = max(result.max_frontier, len(frontier))
            node = pop()
            in_frontier.discard(node)
            if node in closed:
                continue
            closed.add(node)
            result.expanded.append(node)
            if record_trace:
                result.trace.append({"step": len(result.expanded), "expanded": node,
                                     "g(n)": round(g_cost[node], 2), "frontier": list(frontier)})
            if node == goal:
                result.path, result.cost = _reconstruct(came_from, node), g_cost[node]
                return result
            for nxt, step in neighbours(node):
                if nxt not in closed and nxt not in in_frontier:
                    came_from[nxt] = node
                    g_cost[nxt] = g_cost[node] + step
                    frontier.append(nxt)
                    in_frontier.add(nxt)
        return result

    heap = [(priority(0.0, start), next(tie), start)]
    while heap and len(result.expanded) < max_expansions:
        result.max_frontier = max(result.max_frontier, len(heap))
        f, _, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        result.expanded.append(node)
        if record_trace:
            result.trace.append({"step": len(result.expanded), "expanded": node,
                                 "g(n)": round(g_cost[node], 2), "h(n)": round(h(node), 2),
                                 "f(n)": round(f, 2),
                                 "frontier": sorted({n for *_, n in heap if n not in closed}, key=str)})
        if node == goal:
            result.path, result.cost = _reconstruct(came_from, node), g_cost[node]
            return result
        for nxt, step in neighbours(node):
            if nxt in closed:
                continue
            new_g = g_cost[node] + step
            if algorithm == "Greedy Best-First":
                if nxt in g_cost:  # greedy keeps the first parent it finds
                    continue
            elif nxt in g_cost and new_g >= g_cost[nxt]:
                continue
            g_cost[nxt] = new_g
            came_from[nxt] = node
            heapq.heappush(heap, (priority(new_g, nxt), next(tie), nxt))
    return result


# ---------------------------------------------------------------------------
# Hospital floor graph (extends the original emergency-supply-robot graph)
# ---------------------------------------------------------------------------
HOSPITAL_LOCATIONS = {
    "Pharmacy": (0, 0),
    "Main_Corridor": (2, 1),
    "Reception": (0, 3),
    "Patient_Wing": (1, 5),
    "Nursing_Station": (4, 2),
    "Radiology": (4, 5),
    "Laboratory": (6, 4),
    "ICU": (7, 1),
    "Operating_Theatre": (9, 3),
    "Emergency_Ward": (9, 7),
}

_CORRIDORS = [
    ("Pharmacy", "Main_Corridor"), ("Pharmacy", "Reception"),
    ("Main_Corridor", "Nursing_Station"), ("Reception", "Patient_Wing"),
    ("Reception", "Main_Corridor"), ("Patient_Wing", "Radiology"),
    ("Nursing_Station", "Radiology"), ("Nursing_Station", "Laboratory"),
    ("Nursing_Station", "ICU"), ("Radiology", "Laboratory"),
    ("Radiology", "Emergency_Ward"), ("Laboratory", "Operating_Theatre"),
    ("ICU", "Operating_Theatre"), ("Operating_Theatre", "Emergency_Ward"),
    ("Laboratory", "Emergency_Ward"),
]


def euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.dist(a, b)


def build_hospital_graph(congestion: dict | None = None) -> dict:
    """Undirected weighted graph. Edge cost = corridor length x congestion factor."""
    congestion = congestion or {}
    graph: dict = {n: {} for n in HOSPITAL_LOCATIONS}
    for a, b in _CORRIDORS:
        factor = congestion.get((a, b), congestion.get((b, a), 1.0))
        cost = round(euclidean(HOSPITAL_LOCATIONS[a], HOSPITAL_LOCATIONS[b]) * factor, 2)
        graph[a][b] = cost
        graph[b][a] = cost
    return graph


def run_on_graph(algorithm: str, graph: dict, start: str, goal: str, record_trace: bool = True) -> SearchResult:
    return search(
        algorithm, start, goal,
        neighbours=lambda n: graph[n].items(),
        heuristic=lambda n: euclidean(HOSPITAL_LOCATIONS[n], HOSPITAL_LOCATIONS[goal]),
        record_trace=record_trace,
    )


# ---------------------------------------------------------------------------
# Grid maze
# ---------------------------------------------------------------------------
def make_grid(rows: int, cols: int, wall_density: float, seed: int) -> list[list[int]]:
    """0 = free, 1 = wall. Start (0,0) and goal (rows-1, cols-1) are always free."""
    rng = random.Random(seed)
    grid = [[1 if rng.random() < wall_density else 0 for _ in range(cols)] for _ in range(rows)]
    grid[0][0] = grid[rows - 1][cols - 1] = 0
    return grid


def grid_neighbours(grid: list[list[int]], diagonal: bool = False) -> NeighbourFn:
    rows, cols = len(grid), len(grid[0])
    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    if diagonal:
        moves += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

    def fn(cell):
        r, c = cell
        for dr, dc, cost in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                if dr and dc and (grid[r][nc] or grid[nr][c]):
                    continue  # no corner cutting through walls
                yield (nr, nc), cost

    return fn


GRID_HEURISTICS = {
    "Manhattan": lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]),
    "Euclidean": lambda a, b: math.dist(a, b),
    "Octile": lambda a, b: (max(abs(a[0] - b[0]), abs(a[1] - b[1]))
                            + (math.sqrt(2) - 1) * min(abs(a[0] - b[0]), abs(a[1] - b[1]))),
    "Zero (no heuristic)": lambda a, b: 0.0,
}


def run_on_grid(algorithm: str, grid, start, goal, heuristic: str = "Manhattan", diagonal: bool = False) -> SearchResult:
    hfn = GRID_HEURISTICS[heuristic]
    return search(algorithm, start, goal, grid_neighbours(grid, diagonal), heuristic=lambda n: hfn(n, goal))
