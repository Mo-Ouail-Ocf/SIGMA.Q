import dataclasses
import os
import pickle
import tempfile
import time

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from utils.logger import ExperimentTracker, Logger, wandb

from .common import enforce_dataclass_type
from .envs import Env


@dataclasses.dataclass
class DefaultExperimentArguments:
    Atari_total_timesteps: int = int(25e5)
    Atari_eval_freq: int = int(1e5)

    Dmc_total_timesteps: int = int(5e5)
    Dmc_eval_freq: int = int(5e3)

    Gym_total_timesteps: int = int(1e6)
    Gym_eval_freq: int = int(5e3)

    def __post_init__(self) -> None:
        enforce_dataclass_type(self)


def project_path(folder: str, name: str) -> str:
    return os.path.join(folder, name)


def run_checkpoint_path(save_folder: str, project_name: str) -> str:
    return project_path(save_folder, project_name)


def tagged_checkpoint_path(save_folder: str, project_name: str, tag: str) -> str:
    return project_path(run_checkpoint_path(save_folder, project_name), tag)


def resolve_experiment_config(cfg: DictConfig, project_prefix: str) -> None:
    default_arguments = DefaultExperimentArguments()
    env_type = cfg.env.split('-', 1)[0]

    if 'load_tag' not in cfg.checkpoint or not cfg.checkpoint.load_tag:
        cfg.checkpoint.load_tag = 'last'
    if cfg.experiment.total_timesteps is None:
        cfg.experiment.total_timesteps = default_arguments.__dict__[f'{env_type}_total_timesteps']
    if cfg.experiment.eval_freq is None:
        cfg.experiment.eval_freq = default_arguments.__dict__[f'{env_type}_eval_freq']
    if not cfg.project_name:
        cfg.project_name = f'{project_prefix}+{cfg.env}+{cfg.seed}'
    if cfg.logging.wandb.enabled and not cfg.logging.wandb.name:
        cfg.logging.wandb.name = cfg.project_name


def ensure_output_dirs(cfg: DictConfig) -> None:
    os.makedirs(cfg.paths.eval_folder, exist_ok=True)
    os.makedirs(cfg.paths.log_folder, exist_ok=True)
    if cfg.logging.tensorboard.enabled:
        os.makedirs(cfg.paths.tensorboard_folder, exist_ok=True)
    if cfg.logging.wandb.enabled:
        os.makedirs(cfg.logging.wandb.dir, exist_ok=True)

    if cfg.checkpoint.save_experiment:
        os.makedirs(run_checkpoint_path(cfg.paths.save_folder, cfg.project_name), exist_ok=True)
        os.makedirs(tagged_checkpoint_path(cfg.paths.save_folder, cfg.project_name, 'last'), exist_ok=True)


def write_resolved_config(cfg: DictConfig) -> None:
    if not cfg.checkpoint.save_experiment:
        return

    OmegaConf.save(cfg, os.path.join(run_checkpoint_path(cfg.paths.save_folder, cfg.project_name), 'config.yaml'))


def create_tracker(cfg: DictConfig) -> ExperimentTracker:
    writer = None
    if cfg.logging.tensorboard.enabled:
        writer = SummaryWriter(log_dir=project_path(cfg.paths.tensorboard_folder, cfg.project_name))

    wandb_run = None
    if cfg.logging.wandb.enabled:
        if wandb is None:
            raise ImportError('wandb logging is enabled but the wandb package is not installed.')
        wandb_root = os.path.abspath(cfg.logging.wandb.dir)
        wandb_temp_dir = os.path.join(wandb_root, 'tmp')
        wandb_cache_dir = os.path.join(wandb_root, '.cache')
        wandb_config_dir = os.path.join(wandb_root, '.config')
        wandb_data_dir = os.path.join(wandb_root, '.data')
        wandb_artifact_dir = os.path.join(wandb_root, 'artifacts')

        for path in (
            wandb_root,
            wandb_temp_dir,
            wandb_cache_dir,
            wandb_config_dir,
            wandb_data_dir,
            wandb_artifact_dir,
        ):
            os.makedirs(path, exist_ok=True)

        os.environ['TMP'] = wandb_temp_dir
        os.environ['TEMP'] = wandb_temp_dir
        os.environ['TMPDIR'] = wandb_temp_dir
        tempfile.tempdir = wandb_temp_dir
        os.environ['WANDB_DIR'] = wandb_root
        os.environ['WANDB_CACHE_DIR'] = wandb_cache_dir
        os.environ['WANDB_CONFIG_DIR'] = wandb_config_dir
        os.environ['WANDB_DATA_DIR'] = wandb_data_dir
        os.environ['WANDB_ARTIFACT_DIR'] = wandb_artifact_dir
        os.environ['WANDB_MODE'] = cfg.logging.wandb.mode
        os.environ['WANDB_ERROR_REPORTING'] = 'false'
        os.environ['WANDB_SENTRY_DSN'] = ''
        os.environ['WANDB_DISABLE_GIT'] = 'true'
        os.environ['WANDB_DISABLE_CODE'] = 'true'
        wandb_run = wandb.init(
            project=cfg.logging.wandb.project,
            entity=cfg.logging.wandb.entity,
            group=cfg.logging.wandb.group,
            name=cfg.logging.wandb.name,
            mode=cfg.logging.wandb.mode,
            dir=cfg.logging.wandb.dir,
            tags=list(cfg.logging.wandb.tags),
            config=OmegaConf.to_container(cfg, resolve=True),
            reinit='finish_previous',
        )

    return ExperimentTracker(writer, wandb_run)


def create_experiment(cfg: DictConfig, device: torch.device, agent_cls: type, tracker: ExperimentTracker):
    env = Env(cfg.env, cfg.seed, eval_env=False)
    eval_env = Env(cfg.env, cfg.seed + 100, eval_env=True)

    agent = agent_cls(
        env.obs_shape,
        env.action_dim,
        env.max_action,
        env.pixel_obs,
        env.discrete,
        device,
        env.history,
        OmegaConf.to_container(cfg.agent, resolve=True),
    )

    logger = Logger(project_path(cfg.paths.log_folder, f'{cfg.project_name}.txt'))
    return OnlineExperiment(
        agent,
        env,
        eval_env,
        logger,
        tracker,
        [],
        0,
        cfg.experiment.total_timesteps,
        0.0,
        cfg.experiment.eval_freq,
        cfg.experiment.eval_eps,
        cfg.paths.eval_folder,
        cfg.project_name,
        cfg.checkpoint.save_experiment,
        cfg.checkpoint.save_freq,
        cfg.paths.save_folder,
    )


def load_experiment(cfg: DictConfig, device: torch.device, agent_cls: type, tracker: ExperimentTracker):
    exp_dir = resolve_load_checkpoint_path(cfg)
    exp_dict = np.load(project_path(exp_dir, 'exp_var.npy'), allow_pickle=True).item()
    np.random.set_state(exp_dict['np_seed'])
    torch.set_rng_state(exp_dict['torch_seed'])

    evals = np.loadtxt(project_path(cfg.paths.save_folder, f'{cfg.project_name}.txt')).tolist()
    if isinstance(evals, float):
        evals = [evals]

    with open(project_path(exp_dir, 'env.pickle'), 'rb') as env_handle:
        env = pickle.load(env_handle)
    with open(project_path(exp_dir, 'eval_env.pickle'), 'rb') as eval_env_handle:
        eval_env = pickle.load(eval_env_handle)

    agent_dict = np.load(project_path(exp_dir, 'agent_var.npy'), allow_pickle=True).item()
    agent = agent_cls(
        env.obs_shape,
        env.action_dim,
        env.max_action,
        env.pixel_obs,
        env.discrete,
        device,
        env.history,
        dataclasses.asdict(agent_dict['hp']),
    )
    agent.load(exp_dir)

    logger = Logger(project_path(cfg.paths.log_folder, f'{cfg.project_name}.txt'))
    logger.title(
        'Loaded experiment\n'
        f'Starting from: {exp_dict["t"]} time steps.'
    )

    exp = OnlineExperiment(
        agent,
        env,
        eval_env,
        logger,
        tracker,
        evals,
        exp_dict['t'],
        cfg.experiment.total_timesteps,
        exp_dict['time_passed'],
        exp_dict['eval_freq'],
        exp_dict['eval_eps'],
        cfg.paths.eval_folder,
        cfg.project_name,
        cfg.checkpoint.save_experiment,
        cfg.checkpoint.save_freq,
        cfg.paths.save_folder,
    )
    exp.best_eval_reward = exp_dict.get('best_eval_reward', exp.best_eval_reward)
    return exp


def resolve_load_checkpoint_path(cfg: DictConfig) -> str:
    tagged_dir = tagged_checkpoint_path(cfg.paths.save_folder, cfg.project_name, cfg.checkpoint.load_tag)
    if os.path.exists(project_path(tagged_dir, 'exp_var.npy')):
        return tagged_dir

    legacy_dir = run_checkpoint_path(cfg.paths.save_folder, cfg.project_name)
    if os.path.exists(project_path(legacy_dir, 'exp_var.npy')):
        return legacy_dir

    raise FileNotFoundError(
        f'No checkpoint found for project {cfg.project_name!r} '
        f'with tag {cfg.checkpoint.load_tag!r} in {cfg.paths.save_folder!r}.'
    )


class OnlineExperiment:
    def __init__(
        self,
        agent: object,
        env: object,
        eval_env: object,
        logger: Logger,
        tracker: ExperimentTracker,
        evals: list,
        t: int,
        total_timesteps: int,
        time_passed: float,
        eval_freq: int,
        eval_eps: int,
        eval_folder: str,
        project_name: str,
        save_full: bool = False,
        save_freq: int = int(1e5),
        save_folder: str = '',
    ):
        self.agent = agent
        self.env = env
        self.eval_env = eval_env
        self.logger = logger
        self.tracker = tracker
        self.evals = evals

        self.t = t
        self.time_passed = time_passed
        self.start_time = time.time()

        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq
        self.eval_eps = eval_eps

        self.eval_folder = eval_folder
        self.project_name = project_name
        self.save_full = save_full
        self.save_freq = save_freq
        self.save_folder = save_folder

        self.init_timestep = True
        self.latest_episode_reward = None
        self.latest_eval_reward = self.evals[-1] if self.evals else None
        self.best_eval_reward = max(self.evals) if self.evals else None
        self.last_checkpoint_t = None

    def run(self) -> None:
        state = self.env.reset()
        progress_total = self.total_timesteps + 1

        with tqdm(
            total=progress_total,
            initial=min(self.t, progress_total),
            desc=self.project_name,
            dynamic_ncols=True,
        ) as progress_bar:
            self.update_progress_bar(progress_bar)

            while self.t <= self.total_timesteps:
                self.maybe_evaluate(progress_bar)
                if (
                    self.save_full
                    and self.t % self.save_freq == 0
                    and not self.init_timestep
                    and self.last_checkpoint_t != self.t
                ):
                    save_experiment(self, tags=('last',), title='Saved last checkpoint')

                action = self.agent.select_action(np.array(state))
                if action is None:
                    action = self.env.action_space.sample()

                next_state, reward, terminated, truncated = self.env.step(action)
                self.agent.replay_buffer.add(state, action, next_state, reward, terminated, truncated)
                state = next_state

                train_metrics = self.agent.train()
                if train_metrics is not None:
                    self.tracker.log_metrics(train_metrics, self.t + 1)
                self.tracker.log_scalar('train/step_reward', reward, self.t + 1)

                if terminated or truncated:
                    self.latest_episode_reward = self.env.ep_total_reward
                    self.logger.log_print(
                        f'Total T: {self.t + 1}, '
                        f'Episode Num: {self.env.ep_num}, '
                        f'Episode T: {self.env.ep_timesteps}, '
                        f'Reward: {self.env.ep_total_reward:.3f}'
                    )
                    self.tracker.log_scalar('episode/reward', self.env.ep_total_reward, self.t + 1)
                    self.tracker.log_scalar('episode/length', self.env.ep_timesteps, self.t + 1)
                    self.tracker.log_scalar('episode/number', self.env.ep_num, self.t + 1)
                    state = self.env.reset()
                    self.update_progress_bar(progress_bar)

                self.t += 1
                progress_bar.update(1)
                self.init_timestep = False

        if self.save_full and self.last_checkpoint_t != self.t:
            save_experiment(self, tags=('last',), title='Saved final last checkpoint')

        np.savetxt(project_path(self.eval_folder, f'{self.project_name}.txt'), self.evals, fmt='%.14f')

    def maybe_evaluate(self, progress_bar: tqdm) -> None:
        if self.t % self.eval_freq != 0:
            return
        if self.t != 0 and self.init_timestep:
            return

        total_reward = np.zeros(self.eval_eps)
        for episode in range(self.eval_eps):
            state, terminated, truncated = self.eval_env.reset(), False, False
            while not (terminated or truncated):
                action = self.agent.select_action(np.array(state), use_exploration=False)
                state, _, terminated, truncated = self.eval_env.step(action)
            total_reward[episode] = self.eval_env.ep_total_reward

        mean_reward = total_reward.mean()
        self.evals.append(mean_reward)
        self.latest_eval_reward = mean_reward
        is_best = self.best_eval_reward is None or mean_reward >= self.best_eval_reward
        if is_best:
            self.best_eval_reward = mean_reward

        self.tracker.log_scalar('eval/mean_reward', mean_reward, self.t)
        self.tracker.log_scalar('eval/std_reward', total_reward.std(), self.t)
        if self.best_eval_reward is not None:
            self.tracker.log_scalar('eval/best_reward', self.best_eval_reward, self.t)
        self.tracker.log_scalar(
            'time/minutes_elapsed',
            round((time.time() - self.start_time + self.time_passed) / 60.0, 2),
            self.t,
        )
        self.tracker.flush()

        self.logger.title(
            f'Evaluation at {self.t} time steps\n'
            f'Average total reward over {self.eval_eps} episodes: {mean_reward:.3f}\n'
            f'Best evaluation reward: {self.best_eval_reward:.3f}\n'
            f'Total time passed: {round((time.time() - self.start_time + self.time_passed) / 60.0, 2)} minutes'
        )

        np.savetxt(project_path(self.eval_folder, f'{self.project_name}.txt'), self.evals, fmt='%.14f')
        if self.save_full:
            tags = ['last']
            if is_best:
                tags.append('best')
            title = 'Saved best and last checkpoints' if is_best else 'Saved last checkpoint'
            save_experiment(self, tags=tuple(tags), title=title)
        self.update_progress_bar(progress_bar)

    def update_progress_bar(self, progress_bar: tqdm) -> None:
        postfix = {}
        if self.latest_episode_reward is not None:
            postfix['episode_reward'] = f'{self.latest_episode_reward:.2f}'
        if self.latest_eval_reward is not None:
            postfix['eval_reward'] = f'{self.latest_eval_reward:.2f}'
        if postfix:
            progress_bar.set_postfix(postfix)


def save_experiment(exp: OnlineExperiment, tags: tuple[str, ...] = ('last',), title: str = 'Saved checkpoint') -> None:
    elapsed = time.time() - exp.start_time
    exp.time_passed += elapsed
    var_dict = {key: exp.__dict__[key] for key in ['t', 'eval_freq', 'eval_eps']}
    var_dict['time_passed'] = exp.time_passed
    var_dict['best_eval_reward'] = exp.best_eval_reward
    var_dict['np_seed'] = np.random.get_state()
    var_dict['torch_seed'] = torch.get_rng_state()

    for tag in tags:
        tag_dir = tagged_checkpoint_path(exp.save_folder, exp.project_name, tag)
        os.makedirs(tag_dir, exist_ok=True)
        np.save(project_path(tag_dir, 'exp_var.npy'), var_dict)
        with open(project_path(tag_dir, 'env.pickle'), 'wb') as env_handle:
            pickle.dump(exp.env, file=env_handle)
        with open(project_path(tag_dir, 'eval_env.pickle'), 'wb') as eval_env_handle:
            pickle.dump(exp.eval_env, file=eval_env_handle)
        exp.agent.save(tag_dir)

    np.savetxt(project_path(exp.save_folder, f'{exp.project_name}.txt'), exp.evals, fmt='%.14f')
    exp.start_time = time.time()
    exp.last_checkpoint_t = exp.t

    exp.logger.title(title)
    exp.tracker.flush()


def log_experiment_details(exp: OnlineExperiment, cfg: DictConfig, device: torch.device) -> None:
    exp.logger.title('Experiment')
    exp.logger.log_print(f'Algorithm:\t{exp.agent.name}')
    exp.logger.log_print(f'Env:\t\t{exp.env.env_name}')
    exp.logger.log_print(f'Seed:\t\t{exp.env.seed}')
    exp.logger.log_print(f'Device:\t\t{device}')
    if exp.tracker.tensorboard_dir:
        exp.logger.log_print(f'TensorBoard:\t{exp.tracker.tensorboard_dir}')
    if exp.tracker.wandb_run is not None:
        exp.logger.log_print(f'WandB:\t\t{exp.tracker.wandb_run.name}')

    exp.logger.title('Hydra config')
    exp.logger.log_print(OmegaConf.to_yaml(cfg))

    exp.logger.title('Environment hyperparameters')
    if hasattr(exp.env.env, 'hp'):
        exp.logger.log_print(exp.env.env.hp)
    exp.logger.log_print(f'Obs shape:\t\t{exp.env.obs_shape}')
    exp.logger.log_print(f'Action dim:\t\t{exp.env.action_dim}')
    exp.logger.log_print(f'Discrete actions:\t{exp.env.discrete}')
    exp.logger.log_print(f'Pixel observations:\t{exp.env.pixel_obs}')

    exp.logger.title('Agent hyperparameters')
    exp.logger.log_print(exp.agent.hp)
    exp.logger.log_print('-' * 40)

    exp.tracker.add_text('experiment/config', OmegaConf.to_yaml(cfg), 0)
    exp.tracker.add_text(
        'experiment/summary',
        (
            f'algorithm={exp.agent.name}\n'
            f'env={exp.env.env_name}\n'
            f'seed={exp.env.seed}\n'
            f'device={device}\n'
            f'obs_shape={exp.env.obs_shape}\n'
            f'action_dim={exp.env.action_dim}\n'
            f'discrete={exp.env.discrete}\n'
            f'pixel_obs={exp.env.pixel_obs}'
        ),
        0,
    )
    exp.tracker.add_text('experiment/agent_hparams', str(exp.agent.hp), 0)


def run_training(cfg: DictConfig, agent_cls: type, project_prefix: str) -> None:
    resolve_experiment_config(cfg, project_prefix)
    ensure_output_dirs(cfg)
    write_resolved_config(cfg)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.device == 'cuda' else 'cpu')

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    tracker = create_tracker(cfg)
    try:
        if cfg.checkpoint.load_experiment:
            exp = load_experiment(cfg, device, agent_cls, tracker)
        else:
            exp = create_experiment(cfg, device, agent_cls, tracker)

        log_experiment_details(exp, cfg, device)
        exp.run()
    finally:
        tracker.close()
