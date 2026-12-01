# Autonomous Parking with Reinforcement Learning

**Model-based and model-free RL agents compared on highway-env's `parking-v0`.**

A car starts at a random position in a parking lot and has to drive into a randomly chosen spot, ending with the right heading, by controlling acceleration and steering. This project trains six kinds of agent on that task: a learned dynamics model with Cross-Entropy Method planning, three value-based DQN variants on a discretised action grid, DDPG, and three goal-conditioned actor-critic agents trained with Hindsight Experience Replay (DDPG, SAC and TQC). Each agent is then evaluated on parking success rate and episode reward. Built by Matthieu El Rassi, Madhav Gupta, Taline Ouayjan and Mila Popovic.

Course project for **CSC_52081 Reinforcement Learning and Autonomous Agents (2026)** at **École Polytechnique, Palaiseau**, taught by **Professor Jesse Read**. 
Full project report included and available at [report/report.pdf](report/report.pdf), with the slides at [report/presentation.pdf](report/presentation.pdf).

## How it works

![CEM planner parking episodes](results/mb_cem/videos/mb_cem_parking_v0_planned.gif)

`parking-v0` is a goal-conditioned environment. Each observation holds the car's kinematic state (x, y, vx, vy, cos h, sin h), the same state as the achieved goal, and the target spot as the desired goal. Actions are continuous, an acceleration and a steering command in [−1, 1], and an episode ends when the car parks, crashes or runs out of time.

The model-based agent never learns a policy. It fits a dynamics model to 10,000 random transitions (structured as ẋ = A(x, u)x + B(x, u)u, with absolute position masked out so the model is translation invariant) and, at every step, uses CEM to search for the action sequence whose predicted trajectory gets closest to the goal. Only the first action is executed before it replans. The model-free agents learn a policy or Q-function from interaction, and the HER agents also relabel stored transitions with goals the car actually reached later in the same episode.

| Method | Notebook | Implementation | Main settings |
|--------|----------|----------------|---------------|
| MB-CEM | 01 | PyTorch, from scratch | 10k random transitions, 3,000 epochs; CEM horizon 8, population 300, top 30, 7 iterations |
| DQN 2013 / DQN 2015 / Double DQN | 02 | PyTorch, from scratch | 25 actions (5 steering × 5 acceleration in [−0.6, 0.6]), 2×128 MLP, ε-greedy; 300 / 800 / 800 episodes |
| DDPG | 03 | PyTorch, from scratch | 2×256 actor and critic, Ornstein–Uhlenbeck noise, 200k steps |
| DDPG + HER | 04 | Stable-Baselines3 | `future` strategy with 4 goals, 3×256, γ = 0.95, 200k steps |
| SAC + HER | 05 | Stable-Baselines3 | `future` strategy with 8 goals, 3×256, lr 5e-4, γ = 0.95, automatic entropy tuning, 200k steps |
| TQC + HER | 06 | sb3-contrib | same as SAC, plus 25 quantiles per critic with the top 2 dropped |

## Setup

Python 3.12/3.14:

```
pip install -r requirements.txt
```

Avoid Python 3.12.0 itself: a `zipfile` bug in that release stops saved Stable-Baselines3 models from loading. Every notebook uses a GPU when PyTorch can see one, but all of them also run on CPU.

## Usage

Open the notebooks from the `notebooks/` folder, since they write their outputs to `../results/<method>/`:

```
cd notebooks
jupyter lab                                                          # run interactively
python -m jupyter nbconvert --to notebook --execute 06_tqc_her.ipynb # or run one headless
```

Hyperparameters sit in the first code cells of each notebook. Training runs save the best and final models, evaluation logs, plots and videos under `results/`; only the MB-CEM run is committed.

## Notebooks

The notebooks are committed with the outputs of the runs reported below, so the training logs, plots and videos can be viewed directly on GitHub.

- [01_mb_cem.ipynb](notebooks/01_mb_cem.ipynb): dynamics model training with periodic CEM evaluation, then a 300-episode evaluation; its plots and GIFs are saved in [results/mb_cem](results/mb_cem)
- [02_dqn_ddqn.ipynb](notebooks/02_dqn_ddqn.ipynb): DQN 2013, DQN 2015 and Double DQN training curves, videos and a 50-episode evaluation of each
- [03_ddpg.ipynb](notebooks/03_ddpg.ipynb): DDPG training curves, test videos and a 5,000-step evaluation
- [04_ddpg_her.ipynb](notebooks/04_ddpg_her.ipynb): DDPG + HER with the same evaluation protocol (committed without outputs)
- [05_sac_her.ipynb](notebooks/05_sac_her.ipynb): SAC + HER training curves, test videos and a 5,000-step evaluation
- [06_tqc_her.ipynb](notebooks/06_tqc_her.ipynb): TQC + HER, identical to the SAC notebook apart from the critic

## Results

| Method | Success rate | Mean episode reward | Evaluation episodes |
|--------|-------------:|--------------------:|--------------------:|
| DQN 2013 | 2.0% | −35.19 | 50 |
| DQN 2015 | 2.0% | −31.34 | 50 |
| Double DQN | 4.0% | −30.80 | 50 |
| MB-CEM | 35.3% | −18.09 ± 6.83 | 300 |
| DDPG | 2.0% | −11.23 ± 1.77 | 356 |
| DDPG + HER\* | 98.9% | −6.46 ± 2.23 | n/a |
| SAC + HER | 91.2% | −7.46 ± 6.79 | 227 |
| TQC + HER | 98.0% | −6.96 ± 2.60 | 244 |

\* Taken from the report: the DDPG + HER notebook's outputs were not saved.

The three HER agents park in 91–99% of evaluation episodes, while the agents without HER stay below 5%, apart from MB-CEM, which parks 35% of the time using only the 10,000 random transitions it trained its model on. SAC and TQC first hit 100% evaluation success at 45,000 and 50,000 steps. After that point SAC's evaluation success fell as low as 30% and TQC's as low as 65%, and over the final evaluation TQC's worst episode scored −24.2 against SAC's −99.7. Each method was trained once with a single seed, so small gaps between rows are not conclusive.

## License

[MIT](LICENSE) © 2026 Matthieu El Rassi, Madhav Gupta, Taline Ouayjan, Mila Popovic
