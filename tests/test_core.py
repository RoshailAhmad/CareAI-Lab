import math

import numpy as np
import pytest

from core import data, ml, nn, optimization, rl, search, unsupervised


# ---------------- Search ----------------
def test_astar_and_ucs_find_the_same_optimal_cost():
    g = search.build_hospital_graph()
    ucs = search.run_on_graph("UCS", g, "Pharmacy", "Emergency_Ward")
    astar = search.run_on_graph("A*", g, "Pharmacy", "Emergency_Ward")
    assert ucs.found and astar.found
    assert math.isclose(ucs.cost, astar.cost)
    assert astar.nodes_expanded <= ucs.nodes_expanded  # the heuristic saves work


@pytest.mark.parametrize("algo", search.ALGORITHMS)
def test_every_algorithm_returns_a_valid_path(algo):
    g = search.build_hospital_graph()
    res = search.run_on_graph(algo, g, "Pharmacy", "Emergency_Ward")
    assert res.path[0] == "Pharmacy" and res.path[-1] == "Emergency_Ward"
    for a, b in zip(res.path, res.path[1:]):
        assert b in g[a]
    assert math.isclose(res.cost, sum(g[a][b] for a, b in zip(res.path, res.path[1:])))


def test_congestion_changes_the_optimal_route():
    base = search.run_on_graph("A*", search.build_hospital_graph(), "Pharmacy", "Emergency_Ward")
    edge = (base.path[1], base.path[2])
    jammed = search.build_hospital_graph({edge: 10.0})
    res = search.run_on_graph("A*", jammed, "Pharmacy", "Emergency_Ward")
    assert res.path != base.path


def test_grid_bfs_is_optimal_in_steps_and_matches_astar():
    grid = search.make_grid(15, 15, 0.2, seed=3)
    bfs = search.run_on_grid("BFS", grid, (0, 0), (14, 14))
    astar = search.run_on_grid("A*", grid, (0, 0), (14, 14), "Manhattan")
    if bfs.found:
        assert math.isclose(bfs.cost, astar.cost)


def test_grid_unreachable_goal():
    grid = [[0, 1, 0], [1, 1, 0], [0, 0, 0]]
    assert not search.run_on_grid("A*", grid, (0, 0), (2, 2)).found


# ---------------- Optimisation ----------------
def test_tsp_solvers_visit_every_ward_once():
    pts = optimization.random_wards(9, seed=1)
    for solver in optimization.SOLVERS:
        res = optimization.solve(solver, pts, seed=1)
        assert res.tour[0] == res.tour[-1] == 0
        assert sorted(res.tour[1:-1]) == list(range(1, len(pts)))
        assert math.isclose(res.length, optimization.tour_length(res.tour, pts))


def test_two_opt_never_worse_than_nearest_neighbour():
    pts = optimization.random_wards(15, seed=4)
    assert optimization.two_opt(pts).length <= optimization.nearest_neighbour(pts).length + 1e-9


# ---------------- Reinforcement learning ----------------
def test_q_learning_reaches_goal_and_sarsa_takes_the_safer_route():
    world = rl.default_world()
    q = rl.train(world, rl.RLConfig(algorithm="Q-learning", episodes=800, seed=1))
    sarsa = rl.train(world, rl.RLConfig(algorithm="SARSA", episodes=800, seed=1))
    q_path, q_ok = rl.greedy_path(world, q.q)
    s_path, s_ok = rl.greedy_path(world, sarsa.q)
    assert q_ok and s_ok
    assert len(q_path) < len(s_path)  # Q-learning: shortest route along the wet floor
    assert rl.steps_next_to_hazard(world, s_path) < rl.steps_next_to_hazard(world, q_path)  # SARSA: safer


def test_sarsa_runs():
    res = rl.train(rl.default_world(), rl.RLConfig(algorithm="SARSA", episodes=50))
    assert len(res.episode_rewards) == 50


# ---------------- Supervised ML ----------------
@pytest.mark.parametrize("name,task", [
    ("Breast Cancer Diagnosis (classification)", "classification"),
    ("Diabetes Progression (regression)", "regression"),
    ("Heart Disease Risk (classification, synthetic)", "classification"),
    ("Titanic Survival (classification)", "classification"),
])
def test_pipeline_trains_on_every_builtin_dataset(name, task):
    df = data.load_builtin(name)
    prep = ml.prepare(df, data.BUILTIN[name]["target"])
    assert prep.task == task
    zoo = ml.CLASSIFIERS if task == "classification" else ml.REGRESSORS
    results = ml.train_models(prep, list(zoo)[:2], folds=3)
    key = "F1" if task == "classification" else "R²"
    assert results[0].metrics[key] >= results[-1].metrics[key]


def test_titanic_drops_ids_and_free_text():
    prep = ml.prepare(data.load_builtin("Titanic Survival (classification)"), "Survived")
    for col in ["PassengerId", "Name", "Ticket", "Cabin"]:
        assert col in prep.dropped


def test_breast_cancer_model_is_accurate_and_explainable():
    prep = ml.prepare(data.load_builtin("Breast Cancer Diagnosis (classification)"), "diagnosis")
    best = ml.train_models(prep, ["Logistic Regression"], folds=3)[0]
    assert best.metrics["Accuracy"] > 0.93
    imp = ml.feature_importance(best, prep, repeats=2)
    assert len(imp) == len(prep.features)
    label, proba = ml.predict_one(best, prep, prep.X_test.iloc[0].to_dict())
    assert label in prep.classes and math.isclose(sum(proba.values()), 1.0)


def test_tuning_returns_best_params():
    prep = ml.prepare(data.load_builtin("Heart Disease Risk (classification, synthetic)"), "heart_disease")
    best, table = ml.tune(prep, "K-Nearest Neighbours", folds=3)
    assert "n_neighbors" in best.extras["best_params"]
    assert len(table) == 8


# ---------------- Unsupervised ----------------
def test_clustering_and_pca():
    df = data.load_builtin("Breast Cancer Diagnosis (classification)")
    cols = [c for c in df.columns if c != "diagnosis"][:10]
    X = unsupervised.numeric_matrix(df, cols)
    labels = unsupervised.cluster(X, "K-Means", k=2)
    q = unsupervised.cluster_quality(X, labels)
    assert q["clusters"] == 2 and q["silhouette"] > 0.2
    Z, var, _ = unsupervised.pca(X, 2)
    assert Z.shape == (len(df), 2) and var.sum() <= 1
    assert unsupervised.anomalies(X, 0.05).sum() > 0


# ---------------- Neural network ----------------
def test_hidden_layer_beats_linear_model_on_circles():
    X, y = nn.make_dataset("Circles", noise=0.1)
    linear = nn.train(X, y, (), linear_baseline=True)
    mlp = nn.train(X, y, (16, 16), epochs=400)
    assert mlp.test_acc > linear.test_acc + 0.2


def test_data_profile_and_quality():
    df = data.load_builtin("Titanic Survival (classification)")
    prof = data.profile(df)
    assert prof.loc["Age", "missing"] == 177
    q = data.quality_score(df)
    assert "PassengerId" in q["id_like_columns"]
