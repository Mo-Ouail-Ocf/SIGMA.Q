import hydra
from omegaconf import DictConfig

from rl.agents.mrq_sem import Agent, Hyperparameters
from rl.train import run_experiment

__all__ = ["Agent", "Hyperparameters"]


@hydra.main(version_base=None, config_path="configs", config_name="mrq_sem")
def main(cfg: DictConfig):
    run_experiment(Agent, "MrQ-SEM", cfg)


if __name__ == "__main__":
    main()
