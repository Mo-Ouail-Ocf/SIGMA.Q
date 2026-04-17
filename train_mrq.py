import hydra
from omegaconf import DictConfig

from rl.agents import mrq
from rl.experiment import run_training


@hydra.main(version_base=None, config_path='configs', config_name='mrq')
def main(cfg: DictConfig) -> None:
    run_training(cfg, mrq.Agent, 'MRQ')


if __name__ == '__main__':
    main()
