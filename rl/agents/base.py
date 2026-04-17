import copy
import dataclasses
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .. import models
from ..common import enforce_dataclass_type, set_instance_vars
from ..ops import (
    TwoHot,
    compute_effective_rank,
    masked_mse,
    maybe_augment_state,
    multi_step_reward,
    realign,
)
from ..replay_buffer import ReplayBuffer


@dataclasses.dataclass
class BaseMRQHyperparameters:
    batch_size: int = 256
    buffer_size: int = int(1e6)
    discount: float = 0.99
    target_update_freq: int = 250

    buffer_size_before_training: int = int(10e3)
    exploration_noise: float = 0.2

    target_policy_noise: float = 0.2
    noise_clip: float = 0.3

    dyn_weight: float = 1
    reward_weight: float = 0.1
    done_weight: float = 0.1

    prioritized: bool = True
    alpha: float = 0.4
    min_priority: float = 1
    enc_horizon: int = 5
    Q_horizon: int = 3

    zs_dim: int = 512
    zsa_dim: int = 512
    za_dim: int = 256
    enc_hdim: int = 512
    enc_activ: str = 'elu'
    enc_lr: float = 1e-4
    enc_wd: float = 1e-4
    pixel_augs: bool = True

    value_hdim: int = 512
    value_activ: str = 'elu'
    value_lr: float = 3e-4
    value_wd: float = 1e-4
    value_grad_clip: float = 20

    policy_hdim: int = 512
    policy_activ: str = 'relu'
    policy_lr: float = 3e-4
    policy_wd: float = 1e-4
    gumbel_tau: float = 10
    pre_activ_weight: float = 1e-5

    num_bins: int = 65
    lower: float = -10
    upper: float = 10

    def __post_init__(self) -> None:
        enforce_dataclass_type(self)


class BaseMRQAgent:
    name = 'MR.Q'
    hyperparameters_cls = BaseMRQHyperparameters

    def __init__(
        self,
        obs_shape: tuple,
        action_dim: int,
        max_action: float,
        pixel_obs: bool,
        discrete: bool,
        device: torch.device,
        history: int = 1,
        hp: Dict | None = None,
    ):
        self.hp = self.hyperparameters_cls(**(hp or {}))
        set_instance_vars(self.hp, self)
        self.device = device

        if discrete:
            self.exploration_noise *= 0.5
            self.noise_clip *= 0.5
            self.target_policy_noise *= 0.5

        self.replay_buffer = ReplayBuffer(
            obs_shape,
            action_dim,
            max_action,
            pixel_obs,
            self.device,
            history,
            max(self.enc_horizon, self.Q_horizon),
            self.buffer_size,
            self.batch_size,
            self.prioritized,
            initial_priority=self.min_priority,
        )

        self.encoder = self.build_encoder(obs_shape, action_dim, pixel_obs, history).to(self.device)
        self.encoder_optimizer = torch.optim.AdamW(self.encoder.parameters(), lr=self.enc_lr, weight_decay=self.enc_wd)
        self.encoder_target = copy.deepcopy(self.encoder)

        self.policy = self.build_policy(action_dim, discrete).to(self.device)
        self.policy_optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.policy_lr, weight_decay=self.policy_wd)
        self.policy_target = copy.deepcopy(self.policy)

        self.value = self.build_value().to(self.device)
        self.value_optimizer = torch.optim.AdamW(self.value.parameters(), lr=self.value_lr, weight_decay=self.value_wd)
        self.value_target = copy.deepcopy(self.value)

        self.two_hot = TwoHot(self.device, self.lower, self.upper, self.num_bins)

        self.pixel_obs = pixel_obs
        self.state_shape = self.replay_buffer.state_shape
        self.discrete = discrete
        self.action_dim = action_dim
        self.max_action = max_action

        self.reward_scale, self.target_reward_scale = 1, 0
        self.training_steps = 0

    def build_encoder(
        self,
        obs_shape: tuple,
        action_dim: int,
        pixel_obs: bool,
        history: int,
    ) -> models.Encoder:
        return models.Encoder(
            obs_shape[0] * history,
            action_dim,
            pixel_obs,
            self.num_bins,
            self.zs_dim,
            self.za_dim,
            self.zsa_dim,
            self.enc_hdim,
            self.enc_activ,
        )

    def build_policy(self, action_dim: int, discrete: bool) -> models.Policy:
        return models.Policy(
            action_dim,
            discrete,
            self.gumbel_tau,
            self.zs_dim,
            self.policy_hdim,
            self.policy_activ,
        )

    def build_value(self) -> models.Value:
        return models.Value(self.zsa_dim, self.value_hdim, self.value_activ)

    def select_action(self, state: np.ndarray, use_exploration: bool = True):
        if self.replay_buffer.size < self.buffer_size_before_training and use_exploration:
            return None

        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float, device=self.device).reshape(-1, *self.state_shape)
            zs = self.encoder.zs(state_tensor)
            action = self.policy.act(zs)
            if use_exploration:
                action = action + torch.randn_like(action) * self.exploration_noise
            if self.discrete:
                return int(action.argmax())
            return action.clamp(-1, 1).cpu().data.numpy().flatten() * self.max_action

    def train(self):
        if self.replay_buffer.size <= self.buffer_size_before_training:
            return None

        self.training_steps += 1
        metrics = {
            'train/training_steps': float(self.training_steps),
            'replay/buffer_size': float(self.replay_buffer.size),
        }

        if (self.training_steps - 1) % self.target_update_freq == 0:
            self.policy_target.load_state_dict(self.policy.state_dict())
            self.value_target.load_state_dict(self.value.state_dict())
            self.encoder_target.load_state_dict(self.encoder.state_dict())
            self.target_reward_scale = self.reward_scale
            self.reward_scale = self.replay_buffer.reward_scale()

            encoder_metrics = {
                'train/encoder_loss': 0.0,
                'train/dynamics_loss': 0.0,
                'train/reward_loss': 0.0,
                'train/done_loss': 0.0,
                'repr/zs_rank': 0.0,
                'repr/pred_zs_rank': 0.0,
                'repr/zs_norm_mean': 0.0,
                'repr/zs_norm_std': 0.0,
                'repr/pred_zs_norm_mean': 0.0,
                'repr/pred_zs_norm_std': 0.0,
            }
            for _ in range(self.target_update_freq):
                state, action, next_state, reward, not_done = self.replay_buffer.sample(
                    self.enc_horizon,
                    include_intermediate=True,
                )
                state, next_state = maybe_augment_state(state, next_state, self.pixel_obs, self.pixel_augs)
                batch_metrics = self.train_encoder(
                    state,
                    action,
                    next_state,
                    reward,
                    not_done,
                    self.replay_buffer.env_terminates,
                )
                for key, value in batch_metrics.items():
                    encoder_metrics[key] += value

            for key, value in encoder_metrics.items():
                metrics[key] = value / self.target_update_freq

        state, action, next_state, reward, not_done = self.replay_buffer.sample(
            self.Q_horizon,
            include_intermediate=False,
        )
        state, next_state = maybe_augment_state(state, next_state, self.pixel_obs, self.pixel_augs)
        reward, term_discount = multi_step_reward(reward, not_done, self.discount)

        Q, Q_target, rl_metrics = self.train_rl(
            state,
            action,
            next_state,
            reward,
            term_discount,
            self.reward_scale,
            self.target_reward_scale,
        )
        metrics.update(rl_metrics)
        metrics['train/reward_scale'] = float(self.reward_scale)
        metrics['train/target_reward_scale'] = float(self.target_reward_scale)

        if self.prioritized:
            priority = (Q - Q_target.expand(-1, 2)).abs().max(1).values
            priority = priority.clamp(min=self.min_priority).pow(self.alpha)
            self.replay_buffer.update_priority(priority)
            metrics['replay/priority_mean'] = float(priority.mean().item())

        return metrics

    def train_encoder(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        reward: torch.Tensor,
        not_done: torch.Tensor,
        env_terminates: bool,
    ) -> dict[str, float]:
        with torch.no_grad():
            encoder_target = self.encoder_target.zs(
                next_state.reshape(-1, *self.state_shape)
            ).reshape(state.shape[0], -1, self.zs_dim)

        pred_zs = self.encoder.zs(state[:, 0])
        prev_not_done = 1
        encoder_loss = state.new_tensor(0.0)
        dyn_loss_total = state.new_tensor(0.0)
        reward_loss_total = state.new_tensor(0.0)
        done_loss_total = state.new_tensor(0.0)

        for i in range(self.enc_horizon):
            pred_d, pred_zs, pred_r = self.encoder.model_all(pred_zs, action[:, i])

            dyn_loss = masked_mse(pred_zs, encoder_target[:, i], prev_not_done)
            reward_loss = (self.two_hot.cross_entropy_loss(pred_r, reward[:, i]) * prev_not_done).mean()
            done_loss = (
                masked_mse(pred_d, 1.0 - not_done[:, i].reshape(-1, 1), prev_not_done)
                if env_terminates
                else 0
            )

            encoder_loss = encoder_loss + self.dyn_weight * dyn_loss
            encoder_loss = encoder_loss + self.reward_weight * reward_loss + self.done_weight * done_loss
            dyn_loss_total = dyn_loss_total + dyn_loss.detach()
            reward_loss_total = reward_loss_total + reward_loss.detach()
            if env_terminates:
                done_loss_total = done_loss_total + done_loss.detach()
            prev_not_done = not_done[:, i].reshape(-1, 1) * prev_not_done

        self.encoder_optimizer.zero_grad(set_to_none=True)
        encoder_loss.backward()
        self.encoder_optimizer.step()

        with torch.no_grad():
            zs = self.encoder.zs(state[:, 0])
            _, pred_zs_final, _ = self.encoder.model_all(zs, action[:, 0])
            zs_norm = zs.norm(dim=-1)
            pred_zs_norm = pred_zs_final.norm(dim=-1)

        return {
            'train/encoder_loss': float(encoder_loss.detach().item()),
            'train/dynamics_loss': float((dyn_loss_total / self.enc_horizon).item()),
            'train/reward_loss': float((reward_loss_total / self.enc_horizon).item()),
            'train/done_loss': float((done_loss_total / self.enc_horizon).item()),
            'repr/zs_rank': compute_effective_rank(zs),
            'repr/pred_zs_rank': compute_effective_rank(pred_zs_final),
            'repr/zs_norm_mean': float(zs_norm.mean().item()),
            'repr/zs_norm_std': float(zs_norm.std(unbiased=False).item()),
            'repr/pred_zs_norm_mean': float(pred_zs_norm.mean().item()),
            'repr/pred_zs_norm_std': float(pred_zs_norm.std(unbiased=False).item()),
        }

    def train_rl(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        reward: torch.Tensor,
        term_discount: torch.Tensor,
        reward_scale: float,
        target_reward_scale: float,
    ):
        with torch.no_grad():
            next_zs = self.encoder_target.zs(next_state)

            noise = (torch.randn_like(action) * self.target_policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = realign(self.policy_target.act(next_zs) + noise, self.discrete)

            next_zsa = self.encoder_target(next_zs, next_action)
            Q_target = self.value_target(next_zsa).min(1, keepdim=True).values
            Q_target = (reward + term_discount * Q_target * target_reward_scale) / reward_scale

            zs = self.encoder.zs(state)
            zsa = self.encoder(zs, action)

        Q = self.value(zsa)
        value_loss = F.smooth_l1_loss(Q, Q_target.expand(-1, 2))

        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value.parameters(), self.value_grad_clip)
        self.value_optimizer.step()

        policy_action, pre_activ = self.policy(zs)
        zsa = self.encoder(zs, policy_action)
        Q_policy = self.value(zsa)
        policy_loss = -Q_policy.mean() + self.pre_activ_weight * pre_activ.pow(2).mean()

        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.policy_optimizer.step()

        metrics = {
            'train/value_loss': float(value_loss.detach().item()),
            'train/policy_loss': float(policy_loss.detach().item()),
            'train/q_mean': float(Q.detach().mean().item()),
            'train/q_target_mean': float(Q_target.detach().mean().item()),
        }
        return Q, Q_target, metrics

    def save(self, save_folder: str) -> None:
        models_to_save = [
            'encoder',
            'encoder_target',
            'encoder_optimizer',
            'policy',
            'policy_target',
            'policy_optimizer',
            'value',
            'value_target',
            'value_optimizer',
        ]
        for key in models_to_save:
            torch.save(self.__dict__[key].state_dict(), f'{save_folder}/{key}.pt')

        vars_to_save = ['hp', 'reward_scale', 'target_reward_scale', 'training_steps']
        var_dict = {key: self.__dict__[key] for key in vars_to_save}
        np.save(f'{save_folder}/agent_var.npy', var_dict)

        self.replay_buffer.save(save_folder)

    def load(self, save_folder: str) -> None:
        models_to_load = [
            'encoder',
            'encoder_target',
            'encoder_optimizer',
            'policy',
            'policy_target',
            'policy_optimizer',
            'value',
            'value_target',
            'value_optimizer',
        ]
        for key in models_to_load:
            self.__dict__[key].load_state_dict(torch.load(f'{save_folder}/{key}.pt', weights_only=True))

        var_dict = np.load(f'{save_folder}/agent_var.npy', allow_pickle=True).item()
        for key, value in var_dict.items():
            self.__dict__[key] = value

        self.replay_buffer.load(save_folder)
