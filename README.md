# Waymax-PPO-Autonomous-Driving-Agent 🚗 🧠

**Train Proximal Policy Optimization (PPO) agents on real-world Waymo Open Motion Dataset (WOMD) logs.**

![Waymax Demo](assets/waymax_demo.gif)

## 🚀 Overview
This repository bridges the gap between **Google's Waymax** (JAX-based Simulator) and **Stable-Baselines3** (PyTorch-based RL Agent). 

Using a custom **Direct Dynamics Adapter**, it enables standard RL agents to interact directly with the high-fidelity physics engine of Waymax, bypassing complex API mismatches and enabling training on real-world chaotic traffic scenarios.

## ✨ Key Features
*   **Direct Dynamics Integration:** Interactions bypass high-level wrappers to manipulate `waymax.dynamics` directly.
*   **Hybrid Architecture:** Seamless JAX (Simulator) $\leftrightarrow$ NumPy (Agent) data bridge.
*   **Standard Gym Interface:** Fully compatible with `gymnasium`, `stable-baselines3`, `rllib`, etc.

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

## ⚡ Quick Start

### 1. Train an Agent
Trains a PPO agent to control the Self-Driving Car (SDC).
```bash
python scripts/train_waymax.py
```

### 2. Visualize Results
Generates a GIF of the agent's performance.
```bash
python scripts/visualize_waymax.py
```

### 3. Analyze Performance
Returns metrics (Collision/Offroad rates).
```bash
python scripts/analyze_waymax_episode.py
```

## 🧠 Technical Details
The `WaymaxGymEnv` adapter (`src/waymax_adapter.py`) handles:
*   **Action Mapping:** Single-agent `(Steer, Gas)` $\rightarrow$ Multi-agent JAX Tensor `(32, 5)`.
*   **Observation:** Extracting ego-features from the JAX simulation state.
*   **Reward Function:** Custom reward logic (Speed + Collision Avoidance + Lane Keeping).

---
*Autonomous Driving RL Research Project*
