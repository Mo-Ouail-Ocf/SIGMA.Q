# SIGMA.Q

Minimal reinforcement learning project with organized `rl/` and `utils/` packages, shared training entrypoints, and evaluation logs.

## Run

```bash
uv run python main.py
uv run python mrq_sem.py
```

Hydra configs live in `configs/`.

Examples:

```bash
uv run python main.py env=Gym-CartPole-v1 device=cpu total_timesteps=1000 eval_freq=100
uv run python mrq_sem.py env=Gym-CartPole-v1 device=cpu total_timesteps=1000 eval_freq=100 agent.sem_groups=16
```

TensorBoard logs are written to `./runs/<project_name>`.
