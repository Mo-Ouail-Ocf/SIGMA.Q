# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import dataclasses

from .base import BaseMRQAgent, BaseMRQHyperparameters


@dataclasses.dataclass
class Hyperparameters(BaseMRQHyperparameters):
    pass


class Agent(BaseMRQAgent):
    name = 'MR.Q'
    hyperparameters_cls = Hyperparameters
