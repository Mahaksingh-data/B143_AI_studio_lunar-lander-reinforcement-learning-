# Autonomous Lunar Lander Control using D3QN

This repository presents a complete Deep Reinforcement Learning (DRL) solution for autonomous spacecraft landing using a **Dueling Double Deep Q-Network (D3QN)** within the **Gymnasium LunarLander-v3** environment.

## Key Features
- D3QN Architecture (DDQN + Dueling)
- Advanced Reward Shaping
- Custom HUD & Space Visualization
- TensorBoard Logging

## Mathematical Formulation
Landing Condition:
|x| ≤ 0.14286

Out-of-Zone Penalty:
Score = Reward_env - 100 - (distance × 250)

## Project Structure
lunar_lander_rl/
├── config.yaml
├── replay_buffer.py
├── agent.py
├── train.py
├── evaluate.py
└── requirements.txt

## Installation
pip install -r requirements.txt

## Run
python train.py
tensorboard --logdir=runs
python evaluate.py

## Results
- Stable convergence
- Accurate landing
- Reduced hovering

