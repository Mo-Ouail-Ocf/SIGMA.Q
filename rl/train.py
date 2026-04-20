# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import dataclasses
import os
import pickle
import time

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from utils import Logger, enforce_dataclass_type

from .env_preprocessing import Env


@dataclasses.dataclass
class DefaultExperimentArguments:
    Atari_total_timesteps: int = 25e5
    Atari_eval_freq: int = 1e5

    Dmc_total_timesteps: int = 5e5
    Dmc_eval_freq: int = 5e3

    Gym_total_timesteps: int = 1e6
    Gym_eval_freq: int = 5e3

    def __post_init__(self):
        enforce_dataclass_type(self)


class OnlineExperiment:
    def __init__(
        self,
        agent: object,
        env: object,
        eval_env: object,
        logger: object,
        evals: list,
        t: int,
        total_timesteps: int,
        time_passed: float,
        eval_freq: int,
        eval_eps: int,
        eval_folder: str,
        project_name: str,
        save_full: bool = False,
        save_freq: int = 1e5,
        save_folder: str = "",
        tb_writer: SummaryWriter | None = None,
        show_progress: bool = True,
    ):
        self.agent = agent
        self.env = env
        self.eval_env = eval_env
        self.evals = evals

        self.logger = logger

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
        self.tb_writer = tb_writer
        self.show_progress = show_progress

        self.init_timestep = True

    def run(self):
        state = self.env.reset()
        progress = tqdm(
            total=self.total_timesteps + 1,
            initial=self.t,
            desc=self.project_name,
            dynamic_ncols=True,
            disable=not self.show_progress,
        )
        try:
            while self.t <= self.total_timesteps:
                self.maybe_evaluate()
                if self.save_full and self.t % self.save_freq == 0 and not self.init_timestep:
                    save_experiment(self)

                action = self.agent.select_action(np.array(state))
                if action is None:
                    action = self.env.action_space.sample()

                next_state, reward, terminated, truncated = self.env.step(action)
                self.agent.replay_buffer.add(state, action, next_state, reward, terminated, truncated)
                state = next_state

                self.agent.train()

                if terminated or truncated:
                    self.logger.log_print(
                        f"Total T: {self.t + 1}, "
                        f"Episode Num: {self.env.ep_num}, "
                        f"Episode T: {self.env.ep_timesteps}, "
                        f"Reward: {self.env.ep_total_reward:.3f}"
                    )
                    if self.tb_writer is not None:
                        self.tb_writer.add_scalar("train/episode_reward", self.env.ep_total_reward, self.t + 1)
                        self.tb_writer.add_scalar("train/episode_length", self.env.ep_timesteps, self.t + 1)
                    progress.set_postfix(
                        episode=self.env.ep_num,
                        reward=f"{self.env.ep_total_reward:.2f}",
                        buffer=self.agent.replay_buffer.size,
                    )
                    state = self.env.reset()
                elif self.t % 100 == 0:
                    progress.set_postfix(
                        episode=self.env.ep_num,
                        step=self.t,
                        buffer=self.agent.replay_buffer.size,
                    )

                self.t += 1
                progress.update(1)
                self.init_timestep = False
        finally:
            progress.close()
            if self.tb_writer is not None:
                self.tb_writer.flush()
                self.tb_writer.close()

    def maybe_evaluate(self):
        if self.t % self.eval_freq != 0:
            return

        # Save after evaluation to avoid evaluating twice after resume.
        if self.t != 0 and self.init_timestep:
            return

        total_reward = np.zeros(self.eval_eps)
        for ep in range(self.eval_eps):
            state, terminated, truncated = self.eval_env.reset(), False, False
            while not (terminated or truncated):
                action = self.agent.select_action(np.array(state), use_exploration=False)
                state, _, terminated, truncated = self.eval_env.step(action)
            total_reward[ep] = self.eval_env.ep_total_reward

        self.evals.append(total_reward.mean())

        self.logger.title(
            f"Evaluation at {self.t} time steps\n"
            f"Average total reward over {self.eval_eps} episodes: {total_reward.mean():.3f}\n"
            f"Total time passed: {round((time.time() - self.start_time + self.time_passed) / 60.0, 2)} minutes"
        )
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("eval/average_reward", total_reward.mean(), self.t)
            self.tb_writer.add_scalar("eval/min_reward", total_reward.min(), self.t)
            self.tb_writer.add_scalar("eval/max_reward", total_reward.max(), self.t)

        np.savetxt(f"{self.eval_folder}/{self.project_name}.txt", self.evals, fmt="%.14f")


def save_experiment(exp: OnlineExperiment):
    exp.time_passed += time.time() - exp.start_time
    var_dict = {k: exp.__dict__[k] for k in ["t", "eval_freq", "eval_eps"]}
    var_dict["time_passed"] = exp.time_passed + time.time() - exp.start_time
    var_dict["np_seed"] = np.random.get_state()
    var_dict["torch_seed"] = torch.get_rng_state()
    np.save(f"{exp.save_folder}/{exp.project_name}/exp_var.npy", var_dict)

    np.savetxt(f"{exp.save_folder}/{exp.project_name}.txt", exp.evals, fmt="%.14f")
    with open(f"{exp.save_folder}/{exp.project_name}/env.pickle", "wb") as f:
        pickle.dump(exp.env, file=f)
    with open(f"{exp.save_folder}/{exp.project_name}/eval_env.pickle", "wb") as f:
        pickle.dump(exp.eval_env, file=f)
    exp.agent.save(f"{exp.save_folder}/{exp.project_name}")

    exp.logger.title("Saved experiment")


def load_experiment(
    save_folder: str,
    project_name: str,
    device: torch.device,
    cfg: DictConfig,
    agent_cls: type[object],
):
    exp_dict = np.load(f"{save_folder}/{project_name}/exp_var.npy", allow_pickle=True).item()
    np.random.set_state(exp_dict["np_seed"])
    torch.set_rng_state(exp_dict["torch_seed"])

    evals = np.atleast_1d(np.loadtxt(f"{save_folder}/{project_name}.txt")).tolist()
    with open(f"{save_folder}/{project_name}/env.pickle", "rb") as f:
        env = pickle.load(f)
    with open(f"{save_folder}/{project_name}/eval_env.pickle", "rb") as f:
        eval_env = pickle.load(f)

    agent_dict = np.load(f"{save_folder}/{project_name}/agent_var.npy", allow_pickle=True).item()
    hp = agent_dict["hp"]
    hp_dict = dataclasses.asdict(hp) if dataclasses.is_dataclass(hp) else dict(hp)
    agent = agent_cls(
        env.obs_shape,
        env.action_dim,
        env.max_action,
        env.pixel_obs,
        env.discrete,
        device,
        env.history,
        hp_dict,
    )
    agent.load(f"{save_folder}/{project_name}")

    logger = Logger(f"{cfg.log_folder}/{cfg.project_name}.txt")
    logger.title(
        "Loaded experiment\n"
        f"Starting from: {exp_dict['t']} time steps."
    )

    return OnlineExperiment(
        agent,
        env,
        eval_env,
        logger,
        evals,
        exp_dict["t"],
        args.total_timesteps,
        exp_dict["time_passed"],
        exp_dict["eval_freq"],
        exp_dict["eval_eps"],
        cfg.eval_folder,
        cfg.project_name,
        cfg.save_experiment,
        cfg.save_freq,
        cfg.save_folder,
    )


def run_experiment(agent_cls: type[object], default_project_prefix: str, cfg: DictConfig):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")

    default_arguments = DefaultExperimentArguments()
    env_type = cfg.env.split("-", 1)[0]
    if cfg.total_timesteps is None:
        cfg.total_timesteps = default_arguments.__dict__[f"{env_type}_total_timesteps"]
    if cfg.eval_freq is None:
        cfg.eval_freq = default_arguments.__dict__[f"{env_type}_eval_freq"]

    if not cfg.project_name:
        cfg.project_name = f"{default_project_prefix}+{cfg.env}+{cfg.seed}"
    if not os.path.exists(cfg.eval_folder):
        os.makedirs(cfg.eval_folder)
    if not os.path.exists(cfg.log_folder):
        os.makedirs(cfg.log_folder)
    if cfg.save_experiment and not os.path.exists(f"{cfg.save_folder}/{cfg.project_name}"):
        os.makedirs(f"{cfg.save_folder}/{cfg.project_name}")
    if cfg.tensorboard.enabled and not os.path.exists(cfg.tensorboard.folder):
        os.makedirs(cfg.tensorboard.folder)

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    agent_hp = OmegaConf.to_container(cfg.agent, resolve=True) if "agent" in cfg else {}
    tb_writer = None
    if cfg.tensorboard.enabled:
        tb_log_dir = os.path.join(cfg.tensorboard.folder, cfg.project_name)
        tb_writer = SummaryWriter(log_dir=tb_log_dir)
        tb_writer.add_text("config/yaml", OmegaConf.to_yaml(cfg))

    if cfg.load_experiment:
        exp = load_experiment(cfg.save_folder, cfg.project_name, device, cfg, agent_cls)
    else:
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
            agent_hp,
        )
        logger = Logger(f"{cfg.log_folder}/{cfg.project_name}.txt")
        exp = OnlineExperiment(
            agent,
            env,
            eval_env,
            logger,
            [],
            0,
            cfg.total_timesteps,
            0,
            cfg.eval_freq,
            cfg.eval_eps,
            cfg.eval_folder,
            cfg.project_name,
            cfg.save_experiment,
            cfg.save_freq,
            cfg.save_folder,
            tb_writer,
            cfg.tqdm.enabled,
        )
    if cfg.load_experiment:
        exp.tb_writer = tb_writer
        exp.show_progress = cfg.tqdm.enabled

    exp.logger.title("Experiment")
    exp.logger.log_print(f"Algorithm:\t{exp.agent.name}")
    exp.logger.log_print(f"Env:\t\t{exp.env.env_name}")
    exp.logger.log_print(f"Seed:\t\t{exp.env.seed}")

    exp.logger.title("Environment hyperparameters")
    if hasattr(exp.env.env, "hp"):
        exp.logger.log_print(exp.env.env.hp)
    exp.logger.log_print(f"Obs shape:\t\t{exp.env.obs_shape}")
    exp.logger.log_print(f"Action dim:\t\t{exp.env.action_dim}")
    exp.logger.log_print(f"Discrete actions:\t{exp.env.discrete}")
    exp.logger.log_print(f"Pixel observations:\t{exp.env.pixel_obs}")

    exp.logger.title("Agent hyperparameters")
    exp.logger.log_print(exp.agent.hp)
    exp.logger.title("Run config")
    exp.logger.log_print(OmegaConf.to_container(cfg, resolve=True))
    exp.logger.log_print("-" * 40)

    exp.run()
