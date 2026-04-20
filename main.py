import hydra
from omegaconf import DictConfig

from rl.agents.mrq import Agent
from rl.train import run_experiment


@hydra.main(version_base=None, config_path="configs", config_name="mrq")
def main(cfg: DictConfig):
    run_experiment(Agent, "MRQ", cfg)


if __name__ == "__main__":
    main()
