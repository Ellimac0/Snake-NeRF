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

"""Optimizers and schedulers of the parameter groups (one group per tile, one for the color field)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type

import torch
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parameter import Parameter

from nerfstudio.configs import base_config
from nerfstudio.utils import writer


@dataclass
class OptimizerConfig(base_config.PrintableConfig):
    """Optimizer configuration."""

    _target: Type = torch.optim.Adam
    """Optimizer class."""
    lr: float = 0.0005
    """Initial learning rate."""
    eps: float = 1e-08
    """Epsilon of the optimizer."""
    max_norm: Optional[float] = None
    """Gradient clipping norm (None: no clipping)."""

    def setup(self, params) -> torch.optim.Optimizer:
        """Instantiates the optimizer on the given parameters."""
        kwargs = vars(self).copy()
        kwargs.pop("_target")
        kwargs.pop("max_norm")
        return self._target(params, **kwargs)


@dataclass
class AdamOptimizerConfig(OptimizerConfig):
    """Adam optimizer configuration."""

    _target: Type = torch.optim.Adam
    weight_decay: float = 0
    """Weight decay."""


class Optimizers:
    """One optimizer and one scheduler per parameter group.

    Args:
        config: group name -> {"optimizer": OptimizerConfig, "scheduler": SchedulerConfig}.
        param_groups: group name -> parameters, for the groups present in memory.
    """

    def __init__(self, config: Dict[str, Any], param_groups: Dict[str, List[Parameter]]) -> None:
        self.config = config
        self.optimizers: Dict[str, torch.optim.Optimizer] = {}
        self.schedulers: Dict[str, Any] = {}
        self.parameters: Dict[str, List[Parameter]] = {}
        for name, params in param_groups.items():
            self.add_group(name, params)

    def add_group(self, name: str, params: List[Parameter]) -> None:
        """Creates (or re-creates) the optimizer and scheduler of a group."""
        if name not in self.config:
            raise RuntimeError(
                f"No optimizer configured for the parameter group '{name}' (configured: {list(self.config)})"
            )
        group_config = self.config[name]
        self.optimizers[name] = group_config["optimizer"].setup(params=params)
        self.parameters[name] = params
        if group_config["scheduler"]:
            self.schedulers[name] = (
                group_config["scheduler"]
                .setup()
                .get_scheduler(optimizer=self.optimizers[name], lr_init=group_config["optimizer"].lr)
            )

    def remove_group(self, name: str) -> None:
        """Deletes the optimizer and the scheduler of a group and drops their parameter references."""
        scheduler = self.schedulers.pop(name, None)
        if scheduler is not None:
            scheduler.optimizer = None
        optimizer = self.optimizers.pop(name, None)
        if optimizer is not None:
            optimizer.param_groups.clear()
            optimizer.state.clear()
        params = self.parameters.pop(name, None)
        if isinstance(params, list):
            params.clear()

    def zero_grad_some(self, names: List[str]) -> None:
        """Zeroes the gradients of the given groups."""
        for name in names:
            self.optimizers[name].zero_grad()

    def optimizer_scaler_step_some(self, grad_scaler: GradScaler, names: List[str]) -> None:
        """Optimizer step of the given groups through the gradient scaler (groups without any
        gradient are skipped)."""
        for name in names:
            optimizer = self.optimizers[name]
            max_norm = self.config[name]["optimizer"].max_norm
            if max_norm is not None:
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters[name], max_norm)
            if any(any(p.grad is not None for p in g["params"]) for g in optimizer.param_groups):
                grad_scaler.step(optimizer)

    def scheduler_step_some(self, step: int, names: List[str]) -> None:
        """Scheduler step of the given groups; logs their learning rates."""
        for name in names:
            scheduler = self.schedulers[name]
            scheduler.step()
            writer.put_scalar(name=f"learning_rate/{name}", scalar=scheduler.get_last_lr()[0], step=step)

    def state_of(self, name: str) -> Dict[str, Any]:
        """Optimizer and scheduler states of a group, for a checkpoint."""
        return {
            "optimizer": self.optimizers[name].state_dict(),
            "scheduler": self.schedulers[name].state_dict() if name in self.schedulers else None,
        }

    def load_state_of(self, name: str, state: Dict[str, Any]) -> None:
        """Restores the optimizer and scheduler states of a group from a checkpoint."""
        self.optimizers[name].load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None and name in self.schedulers:
            self.schedulers[name].load_state_dict(state["scheduler"])
