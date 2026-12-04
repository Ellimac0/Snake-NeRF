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

"""Base configuration classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple, Type

from nerfstudio.utils import writer


class PrintableConfig:
    """Configuration printed one field per line."""

    def __str__(self):
        lines = [self.__class__.__name__ + ":"]
        for key, val in vars(self).items():
            if isinstance(val, Tuple):
                val = "[" + "\n".join(str(item) for item in val) + "]"
            lines += f"{key}: {str(val)}".split("\n")
        return "\n    ".join(lines)


@dataclass
class InstantiateConfig(PrintableConfig):
    """Configuration that instantiates the class given in ``_target``."""

    _target: Type

    def setup(self, **kwargs) -> Any:
        """Returns the instantiated object."""
        return self._target(self, **kwargs)


@dataclass
class MachineConfig(PrintableConfig):
    """Machine configuration."""

    seed: int = 42
    """Random seed of python, numpy and torch."""
    device_type: str = "cuda"
    """Device used for training (the custom CUDA kernels require "cuda")."""


@dataclass
class LocalWriterConfig(InstantiateConfig):
    """Terminal statistics configuration."""

    _target: Type = writer.LocalWriter
    """Target class to instantiate."""
    enable: bool = True
    """Prints training statistics in the terminal."""
    stats_to_track: Tuple[writer.EventName, ...] = (
        writer.EventName.ITER_TRAIN_TIME,
        writer.EventName.TRAIN_RAYS_PER_SEC,
        writer.EventName.TEST_RAYS_PER_SEC,
        writer.EventName.ETA,
        writer.EventName.CURR_PSNR,
        writer.EventName.CURR_GPU,
        writer.EventName.CURR_CPU,
    )
    """Statistics printed in the terminal."""
    max_log_size: int = 10
    """Maximum number of rows printed before wrapping (0: print everything)."""

    def setup(self, banner_messages: Optional[List[str]] = None, **kwargs) -> Any:
        """Instantiates the local writer."""
        return self._target(self, banner_messages=banner_messages, **kwargs)


@dataclass
class LoggingConfig(PrintableConfig):
    """Logging and profiling configuration."""

    relative_log_dir: Path = Path("./")
    """Log folder, relative to the run folder."""
    steps_per_log: int = 10
    """Steps between two logs of the training statistics."""
    max_buffer_size: int = 20
    """Number of values of the running averages."""
    local_writer: LocalWriterConfig = field(default_factory=LocalWriterConfig)
    """Terminal statistics."""
    profiler: str = "basic"
    """"basic": prints the time of the decorated functions at the end of the run; "none": disabled."""
