# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# Modified by Camille Billouard, CNES, 2025.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Learning-rate schedulers."""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional, Type

import numpy as np
from torch.optim import Optimizer, lr_scheduler
from torch.optim.lr_scheduler import LRScheduler

from nerfstudio.configs.base_config import InstantiateConfig


@dataclass
class SchedulerConfig(InstantiateConfig):
    """Base scheduler configuration."""

    _target: Type = field(default_factory=lambda: Scheduler)
    """Target class to instantiate."""


class Scheduler:
    """Base scheduler: builds a torch scheduler for an optimizer."""

    config: SchedulerConfig

    def __init__(self, config: SchedulerConfig) -> None:
        self.config = config

    @abstractmethod
    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        """Returns the torch scheduler of the optimizer."""


@dataclass
class ExponentialDecaySchedulerConfig(SchedulerConfig):
    """Exponential decay with an optional warm-up."""

    _target: Type = field(default_factory=lambda: ExponentialDecayScheduler)
    """Target class to instantiate."""
    lr_pre_warmup: float = 1e-8
    """Learning rate before the warm-up."""
    lr_final: Optional[float] = None
    """Final learning rate (None: the initial one)."""
    warmup_steps: int = 0
    """Number of warm-up steps."""
    max_steps: int = 100000
    """Step at which the final learning rate is reached."""
    ramp: Literal["linear", "cosine"] = "cosine"
    """Shape of the warm-up ramp."""


class ExponentialDecayScheduler(Scheduler):
    """Ramps up to ``lr_init`` in ``warmup_steps`` steps, then decays exponentially to ``lr_final``
    at ``max_steps`` (constant afterwards)."""

    config: ExponentialDecaySchedulerConfig

    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        """Learning-rate scheduler of an optimizer."""
        cfg = self.config
        lr_final = lr_init if cfg.lr_final is None else cfg.lr_final

        def func(step):
            """Learning-rate multiplier at a step."""
            if step < cfg.warmup_steps:
                if cfg.ramp == "cosine":
                    lr = cfg.lr_pre_warmup + (lr_init - cfg.lr_pre_warmup) * np.sin(
                        0.5 * np.pi * np.clip(step / cfg.warmup_steps, 0, 1)
                    )
                else:
                    lr = cfg.lr_pre_warmup + (lr_init - cfg.lr_pre_warmup) * step / cfg.warmup_steps
            else:
                t = np.clip((step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps), 0, 1)
                lr = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
            return lr / lr_init  # LambdaLR multiplies the initial learning rate

        return lr_scheduler.LambdaLR(optimizer, lr_lambda=func)


@dataclass
class PlateauThenFinalDecaySchedulerConfig(SchedulerConfig):
    """Constant learning rate, then a cosine decay at the end of the training budget of a tile."""

    _target: Type = field(default_factory=lambda: PlateauThenFinalDecayScheduler)
    """Target class to instantiate."""
    lr_final: Optional[float] = 1e-4
    """Final learning rate (None: the initial one)."""
    iters_per_window: int = 3000
    """Training steps of a window."""
    num_visits: int = 1
    """Number of windows that contain the tile: its budget is num_visits * iters_per_window steps."""
    plateau_fraction: float = 0.6
    """Fraction of the budget spent at the initial learning rate."""


class PlateauThenFinalDecayScheduler(Scheduler):
    """Per-tile schedule indexed on the active steps of the tile.

    The scheduler of a tile only steps while the tile is in the window, and its state is saved and
    reloaded with the tile, so its step counts the active steps of the tile. The learning rate stays
    at ``lr_init`` for the first ``plateau_fraction`` of the budget (several windows, while the
    neighbouring tiles still change), then follows a cosine decay to ``lr_final`` over the rest.
    """

    config: PlateauThenFinalDecaySchedulerConfig

    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        """Learning-rate scheduler of an optimizer."""
        cfg = self.config
        lr_final = lr_init if cfg.lr_final is None else cfg.lr_final
        budget = max(int(cfg.num_visits), 1) * max(int(cfg.iters_per_window), 1)

        def func(step):
            """Learning-rate multiplier at a step."""
            t = step / budget
            if t < cfg.plateau_fraction:
                return 1.0
            within = np.clip((t - cfg.plateau_fraction) / (1.0 - cfg.plateau_fraction), 0.0, 1.0)
            lr = lr_final + 0.5 * (lr_init - lr_final) * (1.0 + np.cos(np.pi * within))
            return lr / lr_init

        return lr_scheduler.LambdaLR(optimizer, lr_lambda=func)
