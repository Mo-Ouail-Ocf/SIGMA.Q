# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
MrQ-SEM: MR.Q with Simplicial Embeddings (SEM)

This file combines the MR.Q algorithm (Fujimoto et al., 2025) with
Simplicial Embeddings (Lavoie et al., 2023; Obando-Ceron et al., 2025)
as implemented in MRS.Q (Chang et al., 2026).
"""

import dataclasses

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import models
from .base import BaseMRQAgent, BaseMRQHyperparameters


@dataclasses.dataclass
class Hyperparameters(BaseMRQHyperparameters):
    dyn_weight: float = 20
    sem_groups: int = 8


def sem(x: torch.Tensor, groups: int = 8) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(*shape[:-1], -1, groups)
    x = F.softmax(x, dim=-1)
    return x.reshape(*shape)


class Encoder(models.Encoder):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        pixel_obs: bool,
        num_bins: int = 65,
        zs_dim: int = 512,
        za_dim: int = 256,
        zsa_dim: int = 512,
        hdim: int = 512,
        activ: str = 'elu',
        sem_groups: int = 8,
    ):
        if zs_dim % sem_groups != 0:
            raise ValueError(f'zs_dim ({zs_dim}) must be divisible by sem_groups ({sem_groups}).')

        super().__init__(state_dim, action_dim, pixel_obs, num_bins, zs_dim, za_dim, zsa_dim, hdim, activ)
        self.sem_groups = sem_groups
        self.ln_pred_zs = nn.LayerNorm(zs_dim)

        if not pixel_obs:
            self.ln_zs = nn.LayerNorm(zs_dim)

    def model_all(self, zs: torch.Tensor, action: torch.Tensor):
        pred_done, pred_zs, pred_reward = super().model_all(zs, action)
        return pred_done, sem(self.ln_pred_zs(pred_zs), self.sem_groups), pred_reward

    def mlp_zs(self, state: torch.Tensor):
        zs = self.zs_mlp(state)
        return sem(self.ln_zs(zs), self.sem_groups)


class Agent(BaseMRQAgent):
    name = 'MrQ-SEM'
    hyperparameters_cls = Hyperparameters

    def build_encoder(self, obs_shape: tuple, action_dim: int, pixel_obs: bool, history: int) -> Encoder:
        return Encoder(
            obs_shape[0] * history,
            action_dim,
            pixel_obs,
            self.num_bins,
            self.zs_dim,
            self.za_dim,
            self.zsa_dim,
            self.enc_hdim,
            self.enc_activ,
            self.sem_groups,
        )
