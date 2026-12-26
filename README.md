<div align="center">

# 🏥 CareAI Lab

**An end-to-end AI and machine learning workbench built around a hospital: analyse patient data, train and explain prediction models, and run the AI behind a hospital delivery robot**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-interactive%20charts-3F4F75?logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/tests-35%20passing-16A34A?logo=pytest&logoColor=white)

[Modules](#-modules) •
[Screenshots](#-screenshots) •
[AI and ML concepts](#-ai-and-ml-concepts-covered) •
[Architecture](#%EF%B8%8F-architecture) •
[Run it](#-run-it-locally) •
[Tests](#-tests)

</div>

---

## 💡 What it is

CareAI Lab brings together two sides of artificial intelligence in one interactive app:

- **Machine learning on patient data:** explore datasets, train and compare 16 models, tune them, explain their predictions, find patient groups without labels, and watch a neural network learn.
- **AI for a hospital delivery robot:** find the fastest route through the hospital, plan a delivery round across many wards, and let the robot learn a safe route by trial and error with reinforcement learning.

Every page explains the concept it uses in plain language and suggests experiments, so it works as both a tool and a teaching lab.

---

## 🧭 Modules

| | Module | What you can do | Key techniques |
|---|---|---|---|
| 📊 | **Data Explorer** | Profile any dataset: data-quality warnings, missing values, distributions, outliers, correlations and class balance | EDA, IQR outlier rule, Pearson and Spearman correlation, skewness |
| 🤖 | **AutoML Studio** | Pick a target and train up to 8 models, compare them with cross-validation, tune the best, explain it, predict for a new patient and download the model | Preprocessing pipelines, k-fold CV, grid search, ROC/AUC, confusion matrix, permutation importance, learning curves |
| 🧩 | **Clustering & PCA** | Group similar patients without labels, choose the number of clusters, compress features to 2D and flag unusual records | K-Means, DBSCAN, hierarchical clustering, elbow method, silhouette score, PCA, Isolation Forest |
| 🧠 | **Neural Network Playground** | Design a network layer by layer and watch its decision boundary and loss curve on 5 tricky datasets | Multilayer perceptron, activation functions, backpropagation, Adam, L2 regularisation, overfitting |
| 🗺️ | **Pathfinding** | Route the robot across a hospital floor plan (with congested corridors) or a random maze, with a step-by-step trace | BFS, DFS, Uniform-Cost Search, Greedy Best-First, A*, admissible heuristics |
| 🚚 | **Route Optimisation** | Order a delivery round to up to 60 wards and compare four solvers and how they converge | Travelling Salesman Problem, nearest neighbour, 2-opt, simulated annealing, genetic algorithm |
| 🎮 | **Reinforcement Learning** | Train an agent that learns to reach a ward while avoiding wet floors, with no map | Q-learning, SARSA, epsilon-greedy exploration, discount factor, value functions |

### Datasets included

| Dataset | Task | Source |
|---|---|---|
| Breast Cancer Diagnosis | Classification (malignant / benign) | Wisconsin Diagnostic dataset, via scikit-learn |
| Diabetes Progression | Regression | Diabetes dataset (Efron et al.), via scikit-learn |
| Heart Disease Risk | Classification | **Synthetic**, generated with realistic clinical ranges and missing values |
| Titanic Survival | Classification | Kaggle Titanic dataset |

You can also **upload your own CSV** on any data page.

---

## 📸 Screenshots

### AutoML Studio: leaderboard with cross-validation
![AutoML leaderboard](screenshots/automl.png)

<details>
<summary><b>AutoML Studio: evaluation (confusion matrix and ROC curve)</b></summary>
<br>

![AutoML evaluation](screenshots/automl-evaluation.png)

</details>

### Pathfinding: A* on the hospital floor plan, with step-by-step trace
![Pathfinding](screenshots/pathfinding.png)

### Reinforcement learning: Q-learning (left) vs SARSA (right)
Q-learning learns the shortest route along the wet floor. SARSA learns a longer, safer route, the classic *cliff walking* result.

![Reinforcement learning](screenshots/reinforcement-learning.png)

<details>
<summary><b>More screenshots</b></summary>
<br>

**Neural Network Playground**
![Neural network playground](screenshots/neural-network.png)

**Route Optimisation**
![Route optimisation](screenshots/route-optimisation.png)

**Clustering & PCA**
![Clustering](screenshots/clustering.png)

**Data Explorer**
![Data explorer](screenshots/data-explorer.png)

**Home**
![Home](screenshots/home.png)

</details>

---

## 🧠 AI and ML concepts covered

<details open>
<summary><b>Machine learning</b></summary>
<br>

- **Supervised learning:** classification and regression, with automatic task detection
- **Models:** logistic and linear regression, ridge regression, k-nearest neighbours, naive Bayes, decision trees, random forests, gradient boosting, support vector machines and neural networks
- **Data preparation:** median and most-frequent imputation, standardisation, one-hot encoding, dropping IDs and free text, all inside a scikit-learn `Pipeline` to prevent data leakage
- **Evaluation:** stratified k-fold cross-validation, accuracy, precision, recall, F1, ROC curve and AUC, confusion matrix, R², MAE and RMSE
- **Model selection:** grid-search hyperparameter tuning
- **Explainability:** permutation feature importance
- **Diagnostics:** learning curves to spot overfitting and underfitting
- **Unsupervised learning:** K-Means, DBSCAN, agglomerative clustering, silhouette, Davies-Bouldin and Calinski-Harabasz scores, PCA with explained variance and loadings, Isolation Forest anomaly detection
- **Deep learning basics:** multilayer perceptrons, ReLU, tanh and sigmoid activations, backpropagation, the Adam optimiser and L2 regularisation

</details>

<details open>
<summary><b>Classical AI</b></summary>
<br>

- **Uninformed search:** breadth-first, depth-first and uniform-cost search
- **Informed search:** greedy best-first and A*, with Manhattan, Euclidean and octile heuristics, and a warning when a heuristic isn't admissible
- **Combinatorial optimisation:** the Travelling Salesman Problem
- **Local search and metaheuristics:** 2-opt, simulated annealing (with temperature and cooling schedule) and a genetic algorithm (tournament selection, ordered crossover, inversion mutation, elitism)
- **Reinforcement learning:** Markov decision processes, tabular Q-learning (off-policy) and SARSA (on-policy), epsilon-greedy exploration with decay, discount factor, state-value maps

</details>

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph UI["Streamlit app (views/)"]
      H[🏠 Home]
      DE[📊 Data Explorer]
      AM[🤖 AutoML Studio]
      CL[🧩 Clustering & PCA]
      NN[🧠 NN Playground]
      PF[🗺️ Pathfinding]
      RO[🚚 Route Optimisation]
      RL[🎮 Reinforcement Learning]
    end
    subgraph CORE["Core library (core/), no Streamlit code"]
      D[data.py<br/>datasets, profiling, quality checks]
      M[ml.py<br/>pipelines, model zoo, CV, tuning, explainability]
      U[unsupervised.py<br/>clustering, PCA, anomalies]
      N[nn.py<br/>MLP training, decision boundaries]
      S[search.py<br/>generic search engine, 5 algorithms]
      O[optimization.py<br/>TSP solvers]
      R[rl.py<br/>grid world, Q-learning, SARSA]
    end
    DE --> D
    AM --> D & M
    CL --> D & U
    NN --> N
    PF --> S
    RO --> O
    RL --> R
    T[🧪 tests/<br/>35 pytest tests] -.-> CORE
    T -.-> UI
```

The **core library** holds all the AI and ML logic and has no Streamlit code, so it can be tested on its own and reused elsewhere. The **views** only handle the interface and charts.

<details>
<summary><b>How the AutoML pipeline works</b></summary>
<br>

```mermaid
flowchart LR
    A[Dataset + target] --> B{Detect task}
    B -->|few categories| C[Classification]
    B -->|many numbers| D[Regression]
    C & D --> E[Drop IDs, free text,<br/>mostly-empty columns]
    E --> F[Train / test split<br/>stratified]
    F --> G[Pipeline:<br/>impute → scale → one-hot → model]
    G --> H[k-fold cross-validation<br/>on training data]
    H --> I[Leaderboard]
    I --> J[Tune best model<br/>grid search]
    I --> K[Explain<br/>permutation importance]
    I --> L[Predict + export .joblib]
```

</details>

<details>
<summary><b>One search engine, five algorithms</b></summary>
<br>

`core/search.py` has a single `search()` function. It takes any problem that can list a node's neighbours and step costs, so the same code runs on the hospital graph and the maze grid. The algorithm only changes how the frontier is ordered:

| Algorithm | Frontier | Priority |
|---|---|---|
| BFS | FIFO queue | order added |
| DFS | LIFO stack | last added first |
| UCS | priority queue | g(n) |
| Greedy Best-First | priority queue | h(n) |
| A* | priority queue | g(n) + h(n) |

</details>

---

## 🚀 Run it locally

**Requirements:** Python 3.10 or later.

```bash
git clone https://github.com/RoshailAhmad/CareAI-Lab.git
cd CareAI-Lab
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at **http://localhost:8501**.

<details>
<summary><b>Deploy free on Streamlit Community Cloud</b></summary>
<br>

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, set the main file to `app.py` and click **Deploy**.

</details>

---

## 🧪 Tests

```bash
pip install pytest
pytest -q
```

**35 tests** cover both layers:

- **Core logic:** A* and UCS find the same optimal cost, A* expands fewer nodes, congestion changes the route, every TSP solver visits each ward exactly once, 2-opt never does worse than nearest neighbour, Q-learning and SARSA reach the goal and SARSA takes the safer route, every built-in dataset trains, the breast cancer model is over 93% accurate, a hidden layer beats a linear model on circular data.
- **The app:** every page loads, and the full AutoML flow (train, explain, learning curve, predict) runs on all four datasets, using Streamlit's `AppTest`.

---

## 📁 Project structure

```
CareAI-Lab/
├── app.py                      # entry point and page navigation
├── core/                       # AI and ML logic (no Streamlit)
│   ├── data.py                 # datasets, profiling, data quality
│   ├── ml.py                   # supervised learning, tuning, explainability
│   ├── unsupervised.py         # clustering, PCA, anomaly detection
│   ├── nn.py                   # neural network playground
│   ├── search.py               # BFS, DFS, UCS, Greedy, A*
│   ├── optimization.py         # TSP: nearest neighbour, 2-opt, SA, GA
│   └── rl.py                   # Q-learning and SARSA
├── views/                      # one file per page
├── data/titanic.csv
├── tests/
│   ├── test_core.py            # 23 tests for the core library
│   └── test_app.py             # 12 tests that run the app headlessly
├── screenshots/
├── requirements.txt
└── .streamlit/config.toml      # theme
```

---

## 🗺️ Roadmap

- [ ] SHAP values for per-patient explanations
- [ ] Deep Q-network (DQN) for larger worlds
- [ ] Animated, step-by-step playback of the search algorithms
- [ ] Time-series forecasting of hospital bed demand

---

## 👤 Author

**Roshail Ahmad**, BS Software Engineering, FAST NUCES Islamabad

This project grew out of two earlier assignments, an [EDA interface](https://github.com/RoshailAhmad/my-streamlit-app) and an [informed search visualiser](https://github.com/RoshailAhmad/informed-search-streamlit) for an emergency supply robot, and extends them into a complete AI and ML workbench.
