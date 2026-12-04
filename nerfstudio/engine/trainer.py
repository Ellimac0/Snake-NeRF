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

"""Trainer: training loop, window slides, checkpoints and evaluations.

Checkpoints (``<run>/nerfstudio_models/``):

* ``tile_<id>.ckpt``: weights, occupancy grid, optimizer and scheduler states and active steps of a
  tile. Rewritten every time the tile leaves (or ends) a window.
* ``color_field_step-<step>.ckpt``: weights, optimizer and scheduler states of the shared color
  field, written at every window slide and at the end of the run.

A run that stopped (e.g. at the end of a GPU allocation) resumes from the last slide with
``--load-dir <run folder> --load-step <step of a color_field checkpoint>``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rich import box, style  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402
from torch.cuda.amp.grad_scaler import GradScaler  # noqa: E402

from nerfstudio.configs.experiment_config import ExperimentConfig  # noqa: E402
from nerfstudio.engine.callbacks import TrainingCallbackAttributes, TrainingCallbackLocation  # noqa: E402
from nerfstudio.engine.optimizers import Optimizers  # noqa: E402
from nerfstudio.models.snake_nerf import tile_module_names, tile_param_group  # noqa: E402
from nerfstudio.pipelines.grid_manager import WindowSlide  # noqa: E402
from nerfstudio.pipelines.pipeline import SnakePipeline  # noqa: E402
from nerfstudio.utils import profiler, profiling, run_logs, run_record, writer  # noqa: E402
from nerfstudio.utils.misc import step_check  # noqa: E402
from nerfstudio.utils.rich_utils import CONSOLE  # noqa: E402
from nerfstudio.utils.writer import EventName, TimeWriter  # noqa: E402

COLOR_FIELD = "color_field"


def tile_checkpoint_path(checkpoint_dir: Path, tile: int) -> Path:
    """Checkpoint file of a tile."""
    return Path(checkpoint_dir) / f"tile_{int(tile)}.ckpt"


def color_field_checkpoint_path(checkpoint_dir: Path, step: int) -> Path:
    """Checkpoint file of the color field at a step."""
    return Path(checkpoint_dir) / f"color_field_step-{int(step):09d}.ckpt"


@dataclass
class TrainerConfig(ExperimentConfig):
    """Training configuration."""

    _target: Type = field(default_factory=lambda: Trainer)
    """Target class to instantiate."""
    steps_per_eval_image: int = 500
    """Steps between two evaluation images."""
    eval_image_offset: int = 0
    """The evaluation image is rendered when (step + eval_image_offset) % steps_per_eval_image == 0.
    With steps_per_eval_image = steps per window and an offset of 2, it is rendered two steps
    before every slide."""
    eval_image_render: bool = True
    """False: the evaluation image is not rendered during training (render it afterwards with
    ns-eval); the training curves are still saved."""
    max_num_iterations: int = 1000000
    """Number of training steps."""
    mixed_precision: bool = False
    """Mixed precision training (with a gradient scaler)."""
    load_dir: Optional[Path] = None
    """Run folder to resume (the folder that contains nerfstudio_models/)."""
    load_step: Optional[int] = None
    """Step to resume from: the step of a color_field_step-<step>.ckpt (written at every slide)."""
    load_config: Optional[Path] = None
    """config.yml of a previous run, used as default values (see ns-train --help)."""
    log_gradients: bool = True
    """Logs the gradient norm of every parameter."""
    log_memory: bool = True
    """Logs the GPU memory used and the RAM of the process at every step."""
    profile_timing: bool = False
    """Measures the time and memory of every training phase and writes them to
    profile_<timestamp>.json at every window slide (and at the end of the run)."""


class Trainer:
    """Runs the training of a pipeline.

    Args:
        config: training configuration.
    """

    pipeline: SnakePipeline
    optimizers: Optimizers

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self.device: str = "cuda:0" if config.machine.device_type == "cuda" else config.machine.device_type
        self.mixed_precision = config.mixed_precision and self.device != "cpu"
        self.grad_scaler = GradScaler(enabled=self.mixed_precision)
        self._start_step = 0
        self.step = 0

        # A resumed run goes on in the folder of the run it resumes.
        self.base_dir: Path = Path(config.load_dir) if config.load_dir is not None else config.get_base_dir()
        self.images_dir: Path = self.base_dir / config.relative_images_dir
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir: Path = self.base_dir / config.relative_model_dir
        CONSOLE.log(f"Saving checkpoints to: {self.checkpoint_dir}")

        # Curves saved next to the logs (numpy and png).
        self.curves: Dict[str, List[float]] = {"psnr_train": [], "gpu_memory": [], "cpu_memory": []}
        self._log_memory_usage()

    def setup(self) -> None:
        """Builds the pipeline and the optimizers, resumes a run if asked, sets up the loggers."""
        profile = self.config.profile_timing
        self.config.pipeline.profile_timing = profile
        self.config.pipeline.model.profile_timing = profile
        self.config.pipeline.datamanager.profile_timing = profile

        self.pipeline = self.config.pipeline.setup(device=self.device, test_mode="val")
        self.optimizers = Optimizers(self.config.optimizers.copy(), self.pipeline.get_param_groups())

        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.run_logger = run_logs.RunLogger(self.base_dir)

        self._load_checkpoint()
        self._refresh_callbacks()
        run_logs.write_run_info(self)
        run_record.write_params(self.config, self.base_dir, stage="setup")

        log_dir = self.base_dir / self.config.logging.relative_log_dir
        writer.setup_event_writer(
            self.config.is_wandb_enabled(),
            self.config.is_tensorboard_enabled(),
            log_dir=log_dir,
            experiment_name=self.config.experiment_name,
            project_name=self.config.project_name,
        )
        writer.setup_local_writer(self.config.logging, max_iter=self.config.max_num_iterations)
        writer.put_config(name="config", config_dict=dataclasses.asdict(self.config), step=0)
        profiler.setup_profiler(self.config.logging, log_dir)

    def _refresh_callbacks(self) -> None:
        """Callbacks of the window tiles (rebuilt whenever the tiles in memory change)."""
        self.callbacks = self.pipeline.get_training_callbacks(
            TrainingCallbackAttributes(
                optimizers=self.optimizers, grad_scaler=self.grad_scaler, pipeline=self.pipeline, trainer=self
            )
        )

    # ------------------------------------------------------------------ training loop

    def train(self) -> None:
        """Trains the model."""
        with TimeWriter(writer, EventName.TOTAL_TRAIN_TIME):
            self._log_window_event(self._start_step, "start")
            for step in range(self._start_step, self.config.max_num_iterations):
                self.step = step
                with TimeWriter(writer, EventName.ITER_TRAIN_TIME, step=step) as train_t:
                    self.pipeline.train()
                    for callback in self.callbacks:
                        callback.run_callback_at_location(
                            step, location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION
                        )
                    loss, loss_dict, metrics_dict = self.train_iteration(step)

                # The first two steps are skipped: their timings are not representative.
                if step > 1:
                    rays_per_sec = self.pipeline.datamanager.get_train_rays_per_batch() / max(0.001, train_t.duration)
                    writer.put_time(name=EventName.TRAIN_RAYS_PER_SEC, duration=rays_per_sec, step=step)
                    writer.put_time(name=EventName.CURR_PSNR, duration=metrics_dict["psnr"], step=step)
                    if self.config.log_memory:
                        gpu, cpu = self._log_memory_usage()
                        writer.put_time(name=EventName.CURR_GPU, duration=gpu, step=step)
                        writer.put_time(name=EventName.CURR_CPU, duration=cpu, step=step)

                if self.pipeline.last_slide is not None:
                    self.slide_step(step, self.pipeline.last_slide)
                elif self.config.profile_timing and step + 1 == self.config.max_num_iterations:
                    self._dump_profile()

                if step_check(step, self.config.logging.steps_per_log, run_at_zero=True):
                    self.run_logger.log_train(step, loss, loss_dict, metrics_dict)
                    writer.put_scalar(name="Train Loss", scalar=loss, step=step)
                    writer.put_dict(name="Train Loss Dict", scalar_dict=loss_dict, step=step)
                    writer.put_dict(name="Train Metrics Dict", scalar_dict=metrics_dict, step=step)
                    if torch.cuda.is_available():
                        writer.put_scalar(
                            name="GPU Memory (MB)", scalar=torch.cuda.max_memory_allocated() / (1024**2), step=step
                        )

                self.eval_iteration(step)
                writer.write_out_storage()
        self._after_train()

    def _window_groups(self, tiles: List[int]) -> List[str]:
        """Parameter groups updated by a step on the given window: its tiles and the color field."""
        return [tile_param_group(t) for t in tiles if tile_param_group(t) in self.optimizers.optimizers] + [COLOR_FIELD]

    @profiler.time_function
    def train_iteration(self, step: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """One optimization step on a batch of rays.

        Only the optimizers of the tiles of the window rendered by this step are used (the window
        may slide at the end of the step).
        """
        groups = self._window_groups(list(self.pipeline.active_tiles))
        self.optimizers.zero_grad_some(groups)
        device_type = self.device.split(":")[0]
        with torch.autocast(device_type=device_type, enabled=self.mixed_precision):
            _, loss_dict, metrics_dict = self.pipeline.get_train_loss_dict(step=step)
            loss = functools.reduce(torch.add, loss_dict.values())
        self.grad_scaler.scale(loss).backward()
        self.curves["psnr_train"].append(float(metrics_dict["psnr"]))
        self.optimizers.optimizer_scaler_step_some(self.grad_scaler, groups)

        if self.config.log_gradients:
            total_grad = 0
            for tag, value in self.pipeline.model.named_parameters():
                if value.grad is not None:
                    grad = value.grad.norm()
                    metrics_dict[f"Gradients/{tag}"] = grad
                    total_grad += grad
            metrics_dict["Gradients/Total"] = cast(torch.Tensor, total_grad)

        scale = self.grad_scaler.get_scale()
        self.grad_scaler.update()
        # A smaller scale means that the step was skipped (inf or NaN gradients): no scheduler step.
        if scale <= self.grad_scaler.get_scale():
            self.optimizers.scheduler_step_some(step, groups)
        return loss, loss_dict, metrics_dict

    @profiler.time_function
    def eval_iteration(self, step: int) -> None:
        """Renders the evaluation image when it is due (two steps before every slide by default)."""
        if not step_check(step + self.config.eval_image_offset, self.config.steps_per_eval_image):
            return
        self._save_curves()
        if not self.config.eval_image_render:
            self.run_logger.log_eval(step, "eval_image_skipped", {}, extra={"tiles": list(self.pipeline.active_tiles)})
            return
        start = time.time()
        with TimeWriter(writer, EventName.TEST_RAYS_PER_SEC, write=False) as test_t:
            metrics, images = self.pipeline.get_eval_image_metrics_and_images(step=step, images_dir=self.images_dir)
        writer.put_time(name=EventName.TEST_RAYS_PER_SEC, duration=metrics["num_rays"] / test_t.duration, step=step)
        writer.put_dict(name="Eval Images Metrics", scalar_dict=metrics, step=step)
        self.run_logger.log_eval(
            step,
            "eval_image",
            metrics,
            extra={"tiles": list(self.pipeline.active_tiles), "duration_s": time.time() - start},
        )
        for name, image in images.items():
            writer.put_image(name="Eval Images/" + name, image=image, step=step)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ window slides

    def slide_step(self, step: int, slide: WindowSlide) -> None:
        """Swaps the tiles in memory at the end of a window: saves the finished window, releases the
        tiles that leave, creates (and reloads) the tiles that enter, loads the new crops."""
        self._log_window_event(
            step,
            "slide",
            next_tiles=slide.next_tiles,
            saved=slide.to_save,
            removed=slide.to_remove,
            instantiated=slide.to_instantiate,
            loaded=slide.to_load,
        )
        self._save_curves()
        with profiling.profile_block("step_IO_window", enabled=self.config.profile_timing) as p_io:
            if slide.to_save:
                self.save_checkpoints(step, slide.to_save)
            if slide.to_remove:
                self.remove_tiles(slide.to_remove)
            if slide.to_instantiate:
                self.add_tiles(slide.to_instantiate, slide.to_load)
            self.pipeline.datamanager.load_window(slide.next_tiles)
        self._refresh_callbacks()
        if self.config.profile_timing:
            self.pipeline.profile.add("p_IO_window", p_io.result)
            self._dump_profile()

    def add_tiles(self, tiles: List[int], to_load: List[int], resume_optimizers: bool = True) -> None:
        """Creates tiles, their optimizers, and reloads the ones that have a checkpoint."""
        model = self.pipeline.model
        model.instantiate_tiles(tiles)
        groups = self.pipeline.get_param_groups()
        for tile in tiles:
            name = tile_param_group(tile)
            self.optimizers.add_group(name, groups[name])
        model.to(self.device)
        for tile in to_load:
            path = tile_checkpoint_path(self.checkpoint_dir, tile)
            if not path.exists():
                CONSOLE.print(f"[yellow]{path} does not exist: tile {tile} starts from scratch[/yellow]")
                continue
            state = torch.load(path, map_location=self.device, weights_only=False)
            model.load_state_dict(state["model"], strict=False)
            model.tile_steps[int(tile)] = int(state["tile_step"])
            if resume_optimizers:
                self.optimizers.load_state_of(tile_param_group(tile), state["optimizer"])
        model.to(self.device)

    def remove_tiles(self, tiles: List[int]) -> None:
        """Releases tiles from memory with their optimizers."""
        for tile in tiles:
            self.optimizers.remove_group(tile_param_group(tile))
        self.pipeline.model.remove_tiles(tiles)

    def save_checkpoints(self, step: int, tiles: List[int]) -> None:
        """Writes the checkpoints of the given tiles and of the color field."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model = self.pipeline.model
        model_state = model.state_dict()
        for tile in tiles:
            names = set(tile_module_names(tile))
            torch.save(
                {
                    "step": step,
                    "model": {k: v for k, v in model_state.items() if k.split(".")[0] in names},
                    "optimizer": self.optimizers.state_of(tile_param_group(tile)),
                    "tile_step": int(model.tile_steps.get(int(tile), 0)),
                },
                tile_checkpoint_path(self.checkpoint_dir, tile),
            )
        torch.save(
            {
                "step": step,
                "model": {k: v for k, v in model_state.items() if k.split(".")[0] == COLOR_FIELD},
                "optimizer": self.optimizers.state_of(COLOR_FIELD),
                "scaler": self.grad_scaler.state_dict(),
            },
            color_field_checkpoint_path(self.checkpoint_dir, step),
        )

    def _load_checkpoint(self) -> None:
        """Resumes a run at the window that follows the color field checkpoint ``load_step``.

        ``color_field_step-<S>.ckpt`` is written at the slide of step S = k * steps_per_window - 1:
        windows 0..k-1 are finished and window k starts at step S + 1.
        """
        if self.config.load_dir is None:
            return
        load_step = self.config.load_step
        gridmanager = self.pipeline.gridmanager
        steps_per_window = int(gridmanager.config.steps_per_window)
        if load_step is None or (load_step + 1) % steps_per_window != 0:
            raise ValueError(
                f"--load-step must be the step of a color_field checkpoint written at a slide: "
                f"{steps_per_window - 1}, {2 * steps_per_window - 1}, ... (got {load_step})"
            )
        window = (load_step + 1) // steps_per_window
        if window >= len(gridmanager.windows):
            raise ValueError(f"step {load_step} is after the last window: the training was finished")

        # The tiles of window 0 created with the pipeline are replaced by those of the resumed window.
        self.remove_tiles(list(self.pipeline.active_tiles))
        gridmanager.set_window(window)
        tiles = list(gridmanager.active_tiles)
        model = self.pipeline.model
        model.mark_tiles_trained(sorted({t for w in gridmanager.windows[:window] for t in w}))
        model.counter = 0
        model.set_active_tiles(tiles)

        color_path = color_field_checkpoint_path(self.checkpoint_dir, load_step)
        if not color_path.exists():
            raise FileNotFoundError(f"{color_path} does not exist")
        color_state = torch.load(color_path, map_location=self.device, weights_only=False)
        model.load_state_dict(color_state["model"], strict=False)
        self.optimizers.load_state_of(COLOR_FIELD, color_state["optimizer"])
        self.grad_scaler.load_state_dict(color_state["scaler"])

        to_load = [t for t in tiles if tile_checkpoint_path(self.checkpoint_dir, t).exists()]
        CONSOLE.print(f"Resuming window {window}: tiles {tiles}, reloaded from disk {to_load}")
        self.add_tiles(tiles, to_load)
        self.pipeline.datamanager.load_window(tiles)
        self._start_step = load_step + 1

    # ------------------------------------------------------------------ end of training

    def _after_train(self) -> None:
        """Saves the last window and the curves, prints a summary."""
        self._log_window_event(self.step, "end")
        self._save_curves()
        self.save_checkpoints(self.step, list(self.pipeline.active_tiles))
        writer.write_out_storage()
        table = Table(title=None, show_header=False, box=box.MINIMAL, title_style=style.Style(bold=True))
        table.add_row("Config File", str(self.base_dir / "config.yml"))
        table.add_row("Checkpoint Directory", str(self.checkpoint_dir))
        CONSOLE.print(Panel(table, title="[bold][green]:tada: Training Finished :tada:[/bold]", expand=False))
        for callback in self.callbacks:
            callback.run_callback_at_location(step=self.step, location=TrainingCallbackLocation.AFTER_TRAIN)

    # ------------------------------------------------------------------ logs

    def _log_window_event(self, step: int, event: str, **fields) -> None:
        """Window event in logs/windows.jsonl (start, slide, end)."""
        self.run_logger.log_window_event(
            step,
            event,
            window_index=self.pipeline.gridmanager.window_index,
            tiles=list(self.pipeline.active_tiles),
            **fields,
        )

    def _log_memory_usage(self) -> Tuple[float, float]:
        """Records the GPU memory used (GB) and the RAM of the process (GB)."""
        gpu = round(profiling.gpu_used_mb() * 0.001048576, 2)
        cpu = profiling.process_ram_mb() / 1024
        self.curves["gpu_memory"].append(gpu)
        self.curves["cpu_memory"].append(cpu)
        return gpu, cpu

    def _save_curves(self) -> None:
        """Writes the training curves (numpy arrays and png plots) in the run folder."""
        for name, values in self.curves.items():
            np.save(self.base_dir / f"{name}.npy", np.asarray(values))
            fig = plt.figure(figsize=(10, 10))
            plt.plot(values)
            plt.ylabel(name)
            fig.savefig(self.base_dir / f"{name}.png")
            plt.close(fig)

    def _dump_profile(self) -> None:
        """Writes the time and memory measurements collected so far, with the tile altitudes."""
        tiles = self.pipeline.datamanager.train_dataparser_outputs.metadata["tiles"]
        dump = {
            "tile_altitudes": {k: {"alt_min": v["alt_min"], "alt_max": v["alt_max"]} for k, v in tiles.items()},
            **self.pipeline.profile.as_dict(),
        }
        path = self.base_dir / f"profile_{self.timestamp}.json"
        path.write_text(json.dumps(run_logs.to_builtin(dump), indent=2))
