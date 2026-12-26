"""Route optimisation for multi-stop deliveries (the Travelling Salesman Problem).

The robot leaves the pharmacy, visits every selected ward once and comes back.
Four solvers, from a simple heuristic to two metaheuristics:
nearest neighbour, 2-opt local search, simulated annealing and a genetic algorithm.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

SOLVERS = ["Nearest Neighbour", "2-opt Local Search", "Simulated Annealing", "Genetic Algorithm"]


@dataclass
class TourResult:
    solver: str
    tour: list[int]  # indices into the points list, starting and ending at 0
    length: float
    history: list[float] = field(default_factory=list)  # best length after each iteration


def tour_length(tour: list[int], points: list[tuple[float, float]]) -> float:
    return sum(math.dist(points[a], points[b]) for a, b in zip(tour, tour[1:]))


def _close(order: list[int]) -> list[int]:
    return [0] + order + [0]


def nearest_neighbour(points) -> TourResult:
    unvisited = set(range(1, len(points)))
    order, cur = [], 0
    while unvisited:
        cur = min(unvisited, key=lambda j: math.dist(points[cur], points[j]))
        order.append(cur)
        unvisited.remove(cur)
    tour = _close(order)
    length = tour_length(tour, points)
    return TourResult("Nearest Neighbour", tour, length, [length])


def two_opt(points, start: list[int] | None = None) -> TourResult:
    """Repeatedly reverse a segment if that shortens the tour, until no move helps."""
    tour = start or nearest_neighbour(points).tour
    best = tour_length(tour, points)
    history = [best]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(tour) - 2):
            for j in range(i + 1, len(tour) - 1):
                a, b, c, d = points[tour[i - 1]], points[tour[i]], points[tour[j]], points[tour[j + 1]]
                delta = math.dist(a, c) + math.dist(b, d) - math.dist(a, b) - math.dist(c, d)
                if delta < -1e-9:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    best += delta
                    history.append(best)
                    improved = True
    return TourResult("2-opt Local Search", tour, tour_length(tour, points), history)


def simulated_annealing(points, iterations: int = 20_000, start_temp: float = 10.0,
                        cooling: float = 0.9995, seed: int = 0) -> TourResult:
    """Accept worse tours with probability exp(-delta / T) so the search can escape local minima."""
    rng = random.Random(seed)
    order = list(range(1, len(points)))
    rng.shuffle(order)
    current = _close(order)
    cur_len = tour_length(current, points)
    best, best_len = current[:], cur_len
    temp = start_temp
    history = []
    n = len(current)
    for it in range(iterations):
        if n > 4:
            i, j = sorted(rng.sample(range(1, n - 1), 2))
            candidate = current[:i] + current[i:j + 1][::-1] + current[j + 1:]
            cand_len = tour_length(candidate, points)
            delta = cand_len - cur_len
            if delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
                current, cur_len = candidate, cand_len
                if cur_len < best_len:
                    best, best_len = current[:], cur_len
        temp *= cooling
        if it % 100 == 0:
            history.append(best_len)
    history.append(best_len)
    return TourResult("Simulated Annealing", best, best_len, history)


def _ordered_crossover(p1: list[int], p2: list[int], rng: random.Random) -> list[int]:
    i, j = sorted(rng.sample(range(len(p1)), 2))
    child = [None] * len(p1)
    child[i:j + 1] = p1[i:j + 1]
    fill = [g for g in p2 if g not in child]
    for k in range(len(child)):
        if child[k] is None:
            child[k] = fill.pop(0)
    return child


def genetic_algorithm(points, population: int = 80, generations: int = 250,
                      mutation_rate: float = 0.2, elite: int = 4, seed: int = 0) -> TourResult:
    """Evolve a population of tours: tournament selection, ordered crossover,
    inversion mutation and elitism. One individual starts from the nearest-neighbour
    tour (a common "seeded" initialisation); the rest are random."""
    rng = random.Random(seed)
    genes = list(range(1, len(points)))
    if len(genes) < 3:
        return nearest_neighbour(points)

    def fitness(order):
        return tour_length(_close(order), points)

    pop = [nearest_neighbour(points).tour[1:-1]] + [rng.sample(genes, len(genes)) for _ in range(population - 1)]
    history = []
    for _ in range(generations):
        pop.sort(key=fitness)
        history.append(fitness(pop[0]))
        nxt = pop[:elite]
        while len(nxt) < population:
            p1 = min(rng.sample(pop, 3), key=fitness)
            p2 = min(rng.sample(pop, 3), key=fitness)
            child = _ordered_crossover(p1, p2, rng)
            if rng.random() < mutation_rate:  # inversion: reverse a random segment
                a, b = sorted(rng.sample(range(len(child)), 2))
                child[a:b + 1] = reversed(child[a:b + 1])
            nxt.append(child)
        pop = nxt
    best = min(pop, key=fitness)
    history.append(fitness(best))
    tour = _close(best)
    return TourResult("Genetic Algorithm", tour, tour_length(tour, points), history)


def solve(solver: str, points, seed: int = 0, **params) -> TourResult:
    if solver == "Nearest Neighbour":
        return nearest_neighbour(points)
    if solver == "2-opt Local Search":
        return two_opt(points)
    if solver == "Simulated Annealing":
        return simulated_annealing(points, seed=seed, **params)
    if solver == "Genetic Algorithm":
        return genetic_algorithm(points, seed=seed, **params)
    raise ValueError(f"Unknown solver: {solver}")


def random_wards(n: int, seed: int, size: float = 100.0) -> list[tuple[float, float]]:
    """Point 0 is the pharmacy (depot) in the centre; the rest are wards."""
    rng = random.Random(seed)
    return [(size / 2, size / 2)] + [(rng.uniform(0, size), rng.uniform(0, size)) for _ in range(n)]
