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

"""Configuration of an experiment: output folders, logging, pipeline and optimizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml

from nerfstudio.configs.base_config import InstantiateConfig, LoggingConfig, MachineConfig
from nerfstudio.pipelines.pipeline import SnakePipelineConfig
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ExperimentConfig(InstantiateConfig):
    """Full configuration of an experiment. The run folder is
    ``output_dir/experiment_name/method_name/run_name`` (the timestamp replaces the run name when
    it is not given)."""

    output_dir: Path = Path("outputs")
    """Root folder of the runs."""
    method_name: Optional[str] = None
    """Method name, set by the method configuration."""
    experiment_name: str = "unnamed"
    """Experiment name."""
    project_name: Optional[str] = "snake-nerf"
    """Project name of the Weights & Biases logger."""
    timestamp: str = "{timestamp}"
    """Run timestamp, set at launch."""
    run_name: Optional[str] = None
    """Name of the run folder (replaces the timestamp). Required with --load-config; the folder must
    not exist."""
    save_code_snapshot: bool = True
    """Archives the sources of the package in the run folder (code_snapshot.tar.gz)."""
    machine: MachineConfig = field(default_factory=MachineConfig)
    """Machine configuration."""
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    """Logging configuration."""
    pipeline: SnakePipelineConfig = field(default_factory=SnakePipelineConfig)
    """Pipeline configuration."""
    optimizers: Dict[str, Any] = field(default_factory=dict)
    """Parameter group name -> {"optimizer": ..., "scheduler": ...}."""
    vis: Literal["wandb", "tensorboard"] = "wandb"
    """Experiment logger."""
    relative_model_dir: Path = Path("nerfstudio_models/")
    """Checkpoint folder, relative to the run folder."""
    relative_images_dir: Path = Path("nerfstudio_tifs/")
    """Evaluation output folder, relative to the run folder."""

    def is_wandb_enabled(self) -> bool:
        """Weights & Biases logging."""
        return self.vis == "wandb"

    def is_tensorboard_enabled(self) -> bool:
        """TensorBoard logging."""
        return self.vis == "tensorboard"

    def set_timestamp(self) -> None:
        """Sets the run timestamp to the current time."""
        if self.timestamp == "{timestamp}":
            self.timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    def get_base_dir(self) -> Path:
        """Run folder."""
        assert self.method_name is not None, "Please set the method name in the config or on the command line"
        run_dir = self.run_name if self.run_name else self.timestamp
        return Path(f"{self.output_dir}/{self.experiment_name}/{self.method_name}/{run_dir}")

    def print_to_terminal(self) -> None:
        """Prints the configuration."""
        CONSOLE.rule("Config")
        CONSOLE.print(self)
        CONSOLE.rule("")

    def save_config(self) -> None:
        """Writes the configuration to ``config.yml`` in the run folder."""
        base_dir = self.get_base_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        config_yaml_path = base_dir / "config.yml"
        CONSOLE.log(f"Saving config to: {config_yaml_path}")
        config_yaml_path.write_text(yaml.dump(self), "utf8")
