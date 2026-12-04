#!/usr/bin/env python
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

"""Train Snake-NeRF.

    ns-train <method> [options]

Examples:

    ns-train scalesat_dfc_jax214_reco2
    ns-train scalesat_dfc_jax214_reco2 --pipeline.model.max-res 4096 --run-name maxres4096
    ns-train scalesat_dfc_jax214_reco2 --load-config <run>/config.yml --load-dir <run> --load-step 3999
                              (resume a run after its second window)
    ns-train scalesat_dfc_jax214_reco2 --load-config <run>/config.yml --run-name <new name>
                              (run again the configuration of a previous run, options override it)

``ns-train <method> -h`` lists every option of a method.
"""

from __future__ import annotations

import random
import sys
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro

from nerfstudio.configs.config_utils import convert_markup_to_ansi
from nerfstudio.configs.method_configs import AnnotatedBaseConfigUnion
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.utils import profiler, run_record
from nerfstudio.utils.available_devices import get_available_devices
from nerfstudio.utils.rich_utils import CONSOLE

# The input sizes of the networks do not change: let cuDNN pick its fastest kernels.
torch.backends.cudnn.benchmark = True  # type: ignore


def set_random_seed(seed: int) -> None:
    """Seeds python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(config: TrainerConfig, relaunch: Optional[dict] = None) -> None:
    """Writes the configuration of the run in a new folder and trains.

    Args:
        config: training configuration (method defaults and command-line options).
        relaunch: set when the configuration comes from --load-config: source YAML, fields absent
            from it and fields reset for the relaunch (written in run_command.txt).
    """
    available = get_available_devices()
    if config.machine.device_type not in available:
        raise RuntimeError(
            f"Device type '{config.machine.device_type}' is not available (available: {available}). "
            "Set it with --machine.device-type."
        )
    config.set_timestamp()
    config.print_to_terminal()
    relaunch = relaunch or {}
    if config.load_dir is not None:
        # Resumption: the run goes on in its own folder, whose config.yml and params.json are kept
        # (the trainer appends the changed parameters to params.json).
        base_dir = Path(config.load_dir)
        if not (base_dir / config.relative_model_dir).is_dir():
            raise SystemExit(f"--load-dir {base_dir}: no {config.relative_model_dir} folder, not a run folder.")
        record_suffix = f"_resume_{config.timestamp}"
    else:
        # One run, one new folder: the folder of another run is never overwritten.
        base_dir = config.get_base_dir()
        if base_dir.exists() and any(base_dir.iterdir()):
            raise SystemExit(f"{base_dir} already exists and is not empty: choose another --run-name.")
        config.save_config()
        run_record.write_params(config, base_dir, stage="launch")
        record_suffix = ""
    run_record.write_run_record(
        config,
        base_dir,
        argv=sys.argv[1:],
        source_config=relaunch.get("source"),
        missing_fields=relaunch.get("missing", []),
        reset_fields=relaunch.get("reset", []),
        snapshot=config.save_code_snapshot,
        suffix=record_suffix,
    )

    set_random_seed(config.machine.seed)
    try:
        trainer = config.setup()
        trainer.setup()
        trainer.train()
    except KeyboardInterrupt:
        CONSOLE.print(traceback.format_exc())
    finally:
        profiler.flush_profiler(config.logging)


def relaunch_from_yaml(argv: list, load_config: str) -> None:
    """``ns-train <method> --load-config <run>/config.yml --run-name <name> [options]``.

    The YAML gives the default values and the command-line options apply on top of it. With
    ``--load-dir`` (resumption of the run) no ``--run-name`` is needed: the run goes on in its folder.
    """
    method, rest = run_record.split_method_name(argv)
    source = Path(load_config)
    if not source.is_file():
        raise SystemExit(f"--load-config: file not found: {source}")
    base, missing = run_record.load_run_config(source)
    reset = run_record.prepare_relaunch(base)
    if method is not None and method != base.method_name:
        CONSOLE.print(
            f"[yellow]Method {method!r} on the command line, {base.method_name!r} in the YAML: the YAML wins.[/yellow]"
        )
    if missing:
        CONSOLE.print(
            f"[yellow]{len(missing)} fields absent from {source} (the code is more recent than the run), "
            "current default values used:[/yellow]"
        )
        for name in missing:
            CONSOLE.print(f"[yellow]  {name}[/yellow]")
    if reset:
        CONSOLE.print("Relaunch from scratch, reset: " + ", ".join(reset) + " (to resume a run, use --load-dir)")

    cli_type = tyro.conf.SuppressFixed[tyro.conf.FlagConversionOff[type(base)]]  # type: ignore[valid-type]
    config = tyro.cli(cli_type, default=base, args=rest, description=convert_markup_to_ansi(__doc__))
    if not config.run_name and config.load_dir is None:
        raise SystemExit(
            "--run-name is required with --load-config (name of the new folder), e.g.\n"
            f"  ns-train {base.method_name} --load-config {source} --run-name {base.method_name}_relaunch1"
        )
    main(config, relaunch={"source": source, "missing": missing, "reset": reset})


def entrypoint() -> None:
    """Entry point of ``ns-train``."""
    tyro.extras.set_accent_color("bright_yellow")
    argv = sys.argv[1:]
    load_config = run_record.find_option(argv, "--load-config", "--load_config")
    if load_config is not None:
        relaunch_from_yaml(argv, load_config)
        return
    main(tyro.cli(AnnotatedBaseConfigUnion, description=convert_markup_to_ansi(__doc__)))


if __name__ == "__main__":
    entrypoint()
