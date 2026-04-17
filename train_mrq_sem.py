import hydra
from omegaconf import DictConfig

from rl.agents import mrq_sem
from rl.experiment import run_training


@hydra.main(version_base=None, config_path='configs', config_name='config')
def main(cfg: DictConfig) -> None:
    run_training(cfg, mrq_sem.Agent, 'MrQ-SEM')


if __name__ == '__main__':
    main()
