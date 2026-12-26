import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import nn
from views.common import PALETTE, explain, header

header("🧠 Neural Network Playground",
       "Train a small neural network on 2D data and watch the decision boundary it learns. "
       "Compare it with a straight-line model to see why hidden layers matter.",
       ["Multilayer perceptron", "Activation functions", "Backpropagation", "Adam optimiser",
        "Regularisation", "Overfitting", "Decision boundary"])

with st.sidebar:
    st.subheader("Data")
    dataset = st.selectbox("Dataset", nn.DATASETS)
    noise = st.slider("Noise", 0.0, 0.5, 0.2, 0.05)
    n = st.slider("Points", 100, 1000, 400, 50)
    st.subheader("Network")
    layers = st.slider("Hidden layers", 0, 4, 2, help="0 hidden layers is plain logistic regression: a straight line.")
    neurons = st.slider("Neurons per layer", 2, 64, 16)
    activation = st.selectbox("Activation", ["relu", "tanh", "logistic"])
    lr = st.select_slider("Learning rate", [0.0005, 0.001, 0.003, 0.01, 0.03, 0.1], value=0.01)
    alpha = st.select_slider("L2 regularisation (alpha)", [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0], value=1e-4)
    epochs = st.slider("Max epochs", 50, 1500, 400, 50)
    seed = st.number_input("Random seed", 0, 999, 0)

X, y = nn.make_dataset(dataset, n=n, noise=noise, seed=int(seed))
hidden = tuple([neurons] * layers)
res = nn.train(X, y, hidden, activation, lr, alpha, epochs, int(seed), linear_baseline=(layers == 0))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Architecture", "2 → " + (" → ".join(map(str, hidden)) + " → " if hidden else "") + "1")
c2.metric("Trainable parameters", f"{res.n_params:,}")
c3.metric("Train accuracy", f"{res.train_acc:.1%}")
c4.metric("Test accuracy", f"{res.test_acc:.1%}", delta=f"{(res.test_acc - res.train_acc):+.1%} vs train")

left, right = st.columns([3, 2])
with left:
    fig = go.Figure()
    fig.add_contour(x=res.grid_x, y=res.grid_y, z=res.grid_proba, colorscale="RdBu", opacity=0.55,
                    showscale=False, contours=dict(start=0, end=1, size=0.1), hoverinfo="skip")
    fig.add_contour(x=res.grid_x, y=res.grid_y, z=res.grid_proba, showscale=False, hoverinfo="skip",
                    contours=dict(start=0.5, end=0.5, coloring="lines"), line=dict(width=3, color="black"))
    for Xs, ys, sym, label in [(res.X_train, res.y_train, "circle", "train"), (res.X_test, res.y_test, "x", "test")]:
        for cls, colour in [(0, PALETTE[1]), (1, PALETTE[0])]:
            m = ys == cls
            fig.add_scatter(x=Xs[m, 0], y=Xs[m, 1], mode="markers", name=f"class {cls} ({label})",
                            marker=dict(color=colour, symbol=sym, size=7, line=dict(width=1, color="white")))
    fig.update_layout(title="Decision boundary (black line = 50% probability)", height=520,
                      xaxis=dict(scaleanchor="y", showgrid=False), yaxis=dict(showgrid=False),
                      legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch")
with right:
    if res.loss_curve:
        lc = go.Figure(go.Scatter(y=res.loss_curve, mode="lines", line=dict(color=PALETTE[4], width=3)))
        lc.update_layout(title="Training loss per epoch", xaxis_title="Epoch", yaxis_title="Log loss", height=300)
        st.plotly_chart(lc, width="stretch")
        st.caption(f"Trained for {len(res.loss_curve)} epochs. Final loss {res.loss_curve[-1]:.4f}.")
    else:
        st.info("With 0 hidden layers this is logistic regression, which can only draw a straight line. "
                "Try **Circles** or **XOR** and add a hidden layer to see the difference.")
    gap = res.train_acc - res.test_acc
    if gap > 0.08:
        st.warning("Train accuracy is well above test accuracy: the network is **overfitting**. "
                   "Try more regularisation, fewer neurons or more points.")
    elif res.test_acc < 0.75:
        st.warning("Low accuracy: the network may be **underfitting**. Add layers or neurons, or train longer.")
    else:
        st.success("The network generalises well to unseen test points.")

st.subheader("Try these experiments")
st.markdown(
    "1. **Circles, 0 hidden layers:** under 50% accuracy, because no straight line separates a ring from its centre. "
    "Add one hidden layer of 16 neurons and it reaches about 100%.\n"
    "2. **Spiral:** one layer of 8 neurons gets about 75%. Two layers of 16 get about 99%. Depth lets the network "
    "build up complex shapes from simple ones.\n"
    "3. **Overfitting:** Moons, 100 points, noise 0.5, 4 layers of 64 neurons, alpha 0. Train accuracy hits 100% "
    "while test accuracy is about 80%, and the boundary wraps around individual points. Raise alpha to 1.0: train "
    "accuracy drops to match test, because the network stops memorising noise.\n"
    "4. **Learning rate:** at 0.0005 the loss is still high after 400 epochs. At 0.1 it converges in under 100.")

explain("How a neural network learns",
        "Each neuron computes a weighted sum of its inputs and passes it through an **activation function** "
        "(ReLU, tanh or sigmoid). Without activations, stacking layers would still only give a straight line.\n\n"
        "Training repeats four steps: make predictions (**forward pass**), measure the error with a **loss function** "
        "(log loss), work out how each weight affected the error (**backpropagation**), and nudge the weights to "
        "reduce it (the **Adam** optimiser). The learning rate controls the size of each nudge. "
        "**L2 regularisation** penalises large weights, which keeps the boundary smooth and reduces overfitting.")
