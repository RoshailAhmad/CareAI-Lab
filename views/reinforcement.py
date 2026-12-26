import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import rl
from views.common import PALETTE, explain, header

header("🎮 Reinforcement Learning",
       "No map, no instructions. The robot only gets a reward signal: −1 per step, a penalty for stepping on a wet floor "
       "(and it slips back to the start), and +100 for reaching the ward. Over hundreds of attempts it learns the best "
       "route by itself.",
       ["Markov decision process", "Q-learning", "SARSA", "Exploration vs exploitation",
        "Epsilon-greedy", "Discount factor", "Temporal-difference learning"])

with st.sidebar:
    st.subheader("Environment")
    world_kind = st.radio("World", ["Hospital floor (fixed)", "Random"], horizontal=True)
    if world_kind == "Random":
        size = st.slider("Size", 5, 15, 8)
        walls = st.slider("Walls", 0.0, 0.35, 0.2, 0.05)
        hazards = st.slider("Wet floors", 0.0, 0.2, 0.08, 0.02)
        wseed = st.number_input("World seed", 0, 999, 1)
    st.subheader("Agent")
    algorithm = st.radio("Algorithm", ["Q-learning", "SARSA"], horizontal=True)
    episodes = st.slider("Episodes", 50, 3000, 800, 50)
    alpha = st.slider("Learning rate (α)", 0.01, 1.0, 0.1, 0.01)
    gamma = st.slider("Discount factor (γ)", 0.5, 0.999, 0.95, 0.005)
    decay = st.select_slider("Exploration decay per episode", [0.95, 0.98, 0.99, 0.995, 0.999], value=0.99)
    hazard_reward = st.slider("Wet floor penalty", -200, -10, -50, 10)
    seed = st.number_input("Training seed", 0, 999, 0)

world = rl.default_world() if world_kind.startswith("Hospital") else rl.random_world(size, size, walls, hazards, int(wseed))
cfg = rl.RLConfig(algorithm=algorithm, episodes=episodes, alpha=alpha, gamma=gamma, epsilon_decay=decay,
                  hazard_reward=hazard_reward, seed=int(seed))


@st.cache_data(show_spinner="Training the agent...")
def train(world_bytes, shape, cfg_items):
    w = np.frombuffer(world_bytes, dtype=world.dtype).reshape(shape)
    return rl.train(w, rl.RLConfig(**dict(cfg_items)))


res = train(world.tobytes(), world.shape, tuple(vars(cfg).items()))
path, reached = rl.greedy_path(world, res.q)
risky_steps = rl.steps_next_to_hazard(world, path)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Learned route reaches the ward", "Yes ✅" if reached else "Not yet ❌")
c2.metric("Route length", f"{len(path) - 1} steps")
c3.metric("Steps next to a wet floor", risky_steps, help="Lower means a safer route with more margin for error.")
c4.metric("Success rate (last 100 episodes)", f"{np.mean(res.success[-100:]):.0%}")

left, right = st.columns([1, 1])
with left:
    arrows = rl.policy_arrows(world, res.q)
    z = world.astype(float)
    colours = [[0, "white"], [0.166, "white"], [0.167, "#334155"], [0.5, "#334155"], [0.501, "#fca5a5"],
               [0.833, "#fca5a5"], [0.834, "#86efac"], [1, "#86efac"]]
    fig = go.Figure(go.Heatmap(z=z, colorscale=colours, zmin=0, zmax=3, showscale=False, hoverinfo="skip"))
    fig.add_scatter(x=[c for r in range(world.shape[0]) for c in range(world.shape[1])],
                    y=[r for r in range(world.shape[0]) for c in range(world.shape[1])],
                    mode="text", text=[arrows[r][c] for r in range(world.shape[0]) for c in range(world.shape[1])],
                    textfont=dict(size=16, color="#334155"), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[c for r, c in path], y=[r for r, c in path], mode="lines+markers",
                    line=dict(color=PALETTE[0], width=4), marker=dict(size=6), name="learned route")
    fig.update_layout(title="Learned policy (arrows) and greedy route", height=480,
                      yaxis=dict(autorange="reversed", scaleanchor="x", visible=False), xaxis=dict(visible=False),
                      margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("White = floor, dark = wall, red = wet floor, green = ward. Each arrow is the best action the agent learned there.")
with right:
    values = res.q.max(axis=2)
    values[world == rl.WALL] = np.nan
    st.plotly_chart(go.Figure(go.Heatmap(z=values, colorscale="Viridis", colorbar=dict(title="V(s)")))
                    .update_layout(title="State values: how good each cell is", height=480,
                                   yaxis=dict(autorange="reversed", scaleanchor="x", visible=False),
                                   xaxis=dict(visible=False), margin=dict(l=0, r=0, t=40, b=0)),
                    width="stretch")

rolling = pd.Series(res.episode_rewards).rolling(25, min_periods=1).mean()
fig = go.Figure()
fig.add_scatter(y=res.episode_rewards, mode="lines", name="reward per episode", line=dict(color="#cbd5e1"))
fig.add_scatter(y=rolling, mode="lines", name="moving average (25)", line=dict(color=PALETTE[0], width=3))
fig.add_scatter(y=np.array(res.epsilons) * max(res.episode_rewards), mode="lines", name="exploration ε (scaled)",
                line=dict(color=PALETTE[3], dash="dash"))
fig.update_layout(title="Learning progress", xaxis_title="Episode", yaxis_title="Total reward", height=360,
                  legend=dict(orientation="h", y=1.15))
st.plotly_chart(fig, width="stretch")

st.subheader("Try these experiments")
st.markdown(
    "1. **Q-learning vs SARSA** (on the fixed hospital floor): Q-learning learns the shortest route, 11 steps right along "
    "the wet floor. Switch to **SARSA** and it learns a longer, safer route through the middle of the corridor. "
    "SARSA learns from the actions it actually takes, including random exploratory ones, so it knows that walking next "
    "to the wet floor sometimes ends in a slip. Q-learning assumes it will always act perfectly. This is the classic "
    "*cliff walking* experiment from Sutton and Barto's reinforcement learning textbook.\n"
    "2. **Learning progress:** set 50 episodes and compare the reward curve with 800. Early episodes score hundreds of "
    "points below zero as the robot keeps slipping; by the end it reaches the ward almost every time.\n"
    "3. **Exploration:** set the exploration decay to 0.95. The robot stops exploring after a few dozen episodes and may "
    "settle on a worse route than with 0.995.\n"
    "4. **Random worlds:** switch the world to *Random* and try different seeds and wall densities.")

explain("How Q-learning works",
        "The agent keeps a table **Q(s, a)**: the expected total future reward of taking action *a* in cell *s*. "
        "After every step it updates one entry:\n\n"
        "`Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s′,·) − Q(s,a) ]`\n\n"
        "- **α (learning rate):** how much each new experience changes the estimate.\n"
        "- **γ (discount factor):** how much future rewards count compared with immediate ones.\n"
        "- **ε-greedy:** with probability ε the agent tries a random action (**exploration**), otherwise it takes the best "
        "known one (**exploitation**). ε shrinks every episode, so it explores early and exploits later.\n\n"
        "**SARSA** uses the action it actually takes next instead of the best one, `r + γ · Q(s′, a′)`, which makes it "
        "more cautious while it's still exploring.")
