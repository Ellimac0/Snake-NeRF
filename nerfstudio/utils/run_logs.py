# Copyright 2025 Camille Billouard, CNES.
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

"""Logs written during a run, for offline analysis.

Files written in the run folder::

    run_info.json               grid, tiles (UTM footprint, altitudes), window schedule, data paths
    logs/train_scalars.jsonl    one line per log step: step, loss, loss terms, metrics
    logs/eval_scalars.jsonl     metrics of the evaluation images
    logs/windows.jsonl          one event per window slide (step, tiles, time)
    nerfstudio_tifs[/Eval]/eval_windows.json
                                pixel window [col, row, width, height] of every tile in the
                                evaluation image, and the step of its last write

Tile ids follow the convention of the grid manager:
``tile_id = column * rows + row`` (column 0 at the west, row 0 at the south).

No public function raises: a failure is reported once and ignored, logging never stops a run.
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch

SCHEMA_VERSION = 1
EVAL_WINDOWS_FILENAME = "eval_windows.json"
RUN_INFO_FILENAME = "run_info.json"
LOGS_DIRNAME = "logs"

_WARNED: set = set()


def _never_raise(key: str):
    """Decorator: the function returns None and reports the error once instead of raising."""

    def decorator(fn):
        """Wraps fn so that it never raises."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            """Calls fn, reports its first error and returns None on failure."""
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001  logging must never stop a run
                if key not in _WARNED:
                    _WARNED.add(key)
                    print(f"[run_logs] {key} ignored after an error: {exc!r}")
                return None

        return wrapper

    return decorator


def to_builtin(value: Any) -> Any:
    """Converts tensors, numpy values, paths, tuples... to JSON types (non-finite floats -> None)."""
    if isinstance(value, torch.Tensor):
        value = value.detach()
        return to_builtin(value.item()) if value.numel() == 1 else value.cpu().tolist()
    if isinstance(value, np.generic):
        return to_builtin(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_builtin(v) for v in value]
    return str(value)


def scalar_items(values: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Keeps the scalar entries (numbers, one-element tensors) as floats."""
    out: Dict[str, Optional[float]] = {}
    for key, val in (values or {}).items():
        if isinstance(val, torch.Tensor):
            if val.numel() != 1:
                continue
            val = val.detach().item()
        elif isinstance(val, np.generic):
            val = val.item()
        if isinstance(val, bool):
            val = int(val)
        if isinstance(val, (int, float)):
            out[str(key)] = float(val) if math.isfinite(float(val)) else None
    return out


def atomic_write_json(path: Path, data: Any) -> None:
    """Writes a JSON file through a temporary file and a rename (never a truncated file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(to_builtin(data), f, indent=1)
    os.replace(tmp, path)


def read_json(path: Path, default: Any) -> Any:
    """Reads a JSON file, or returns ``default`` if it is missing or invalid."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class JsonlLog:
    """Appends one JSON line per call."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write(self, record: Dict[str, Any]) -> None:
        """Appends one JSON line."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(to_builtin(record)) + "\n")


class RunLogger:
    """Training, evaluation and window logs of a run folder."""

    def __init__(self, base_dir: Path) -> None:
        logs = Path(base_dir) / LOGS_DIRNAME
        self._train = JsonlLog(logs / "train_scalars.jsonl")
        self._eval = JsonlLog(logs / "eval_scalars.jsonl")
        self._windows = JsonlLog(logs / "windows.jsonl")

    @_never_raise("train_scalars.jsonl")
    def log_train(self, step: int, loss: Any, loss_dict: Dict, metrics_dict: Dict) -> None:
        """Logs the training loss and metrics of a step."""
        record: Dict[str, Any] = {"step": int(step), "time": time.time()}
        record.update(scalar_items({"loss": loss}))
        record.update({f"loss/{k}": v for k, v in scalar_items(loss_dict).items()})
        record.update(scalar_items(metrics_dict))
        self._train.write(record)

    @_never_raise("eval_scalars.jsonl")
    def log_eval(self, step: int, kind: str, metrics: Dict, extra: Optional[Dict] = None) -> None:
        """Logs the metrics of an evaluation."""
        record: Dict[str, Any] = {"step": int(step), "kind": kind, "time": time.time()}
        record.update(scalar_items(metrics))
        record.update(to_builtin(extra or {}))
        self._eval.write(record)

    @_never_raise("windows.jsonl")
    def log_window_event(self, step: int, event: str, **fields: Any) -> None:
        """Logs a window event (start, slide, end)."""
        record: Dict[str, Any] = {"step": int(step), "event": event, "time": time.time()}
        record.update(to_builtin(fields))
        self._windows.write(record)


def collect_run_info(trainer: Any) -> Dict[str, Any]:
    """What is needed to analyse a run without reading the code."""
    cfg = trainer.config
    pipeline = trainer.pipeline
    gridmanager = pipeline.gridmanager
    datamanager = pipeline.datamanager
    dataparser = datamanager.dataparser
    tiles = datamanager.train_dataparser_outputs.metadata["tiles"]
    return {
        "schema": SCHEMA_VERSION,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "method_name": cfg.method_name,
        "experiment_name": cfg.experiment_name,
        "run_name": cfg.run_name,
        "timestamp": cfg.timestamp,
        "base_dir": str(trainer.base_dir),
        "images_dir": str(trainer.images_dir),
        "max_num_iterations": int(cfg.max_num_iterations),
        "steps_per_eval_image": int(cfg.steps_per_eval_image),
        "eval_image_offset": int(cfg.eval_image_offset),
        "steps_per_log": int(cfg.logging.steps_per_log),
        "load_dir": str(cfg.load_dir) if cfg.load_dir is not None else None,
        "load_step": cfg.load_step,
        "grid": {
            "grid_size": to_builtin(gridmanager.config.grid_size),
            "tile_id_convention": "tile_id = column * rows + row (column 0 at the west, row 0 at the south)",
            "window_size": int(gridmanager.config.window_size),
            "steps_per_window": int(gridmanager.config.steps_per_window),
            "windows": to_builtin(gridmanager.windows),
        },
        "tiles": {
            str(int(key)): {
                "aabb_utm": to_builtin(tile["aabb_utm"]),
                "aabb_norm": to_builtin(tile["aabb_norm"]),
                "alt_min": tile["alt_min"],
                "alt_max": tile["alt_max"],
                "zone": f"{tile['zone_number']}{tile['zone_letter']}",
            }
            for key, tile in tiles.items()
        },
        "dataparser": {
            "json_dir": str(dataparser.json_dir),
            "image_dir": str(dataparser.image_dir),
            "eval_id": dataparser.config.eval_id,
            "geoid_offset": dataparser.config.geoid_offset,
            "utm_center": to_builtin(dataparser.center),
            "utm_range": to_builtin(dataparser.range),
            "alt_min": dataparser.alt_min,
            "alt_max": dataparser.alt_max,
        },
        "train_images": [str(p) for p in datamanager.train_dataset.image_filenames],
        "eval_images": [str(p) for p in datamanager.eval_dataset.image_filenames],
    }


@_never_raise("run_info.json")
def write_run_info(trainer: Any) -> None:
    """Writes run_info.json; a resumed run keeps the history of the previous launches."""
    path = Path(trainer.base_dir) / RUN_INFO_FILENAME
    info = collect_run_info(trainer)
    previous = read_json(path, None)
    if isinstance(previous, dict):
        history = previous.pop("history", [])
        history.append({k: previous.get(k) for k in ("written_at", "timestamp", "load_dir", "load_step")})
        info["history"] = history
    atomic_write_json(path, info)


def _empty_eval_windows() -> Dict[str, Any]:
    """Empty content of eval_windows.json."""
    return {
        "schema": SCHEMA_VERSION,
        "window_convention": "[col_off, row_off, width, height] in pixels of the full evaluation image",
        "fill_value": -32768.0,
        "image": {},
        "tiles": {},
        "evals": [],
    }


@_never_raise("eval_windows.json")
def update_eval_windows(
    images_dir: Path, step: int, tiles: Dict[int, Iterable[int]], image_meta: Optional[Dict[str, Any]] = None
) -> None:
    """Records the pixel window of every tile rendered at this evaluation.

    The last write wins in the GeoTIFFs: ``last_step`` tells which render fills the window.
    """
    path = Path(images_dir) / EVAL_WINDOWS_FILENAME
    data = read_json(path, None) or _empty_eval_windows()
    if image_meta:
        data.setdefault("image", {}).update(to_builtin(image_meta))
    for tile, window in tiles.items():
        record = data["tiles"].setdefault(str(int(tile)), {"first_step": int(step), "n_writes": 0})
        record["window"] = [int(v) for v in window]
        record["last_step"] = int(step)
        record["n_writes"] = int(record.get("n_writes", 0)) + 1
    data["evals"].append({"step": int(step), "tiles": [int(t) for t in tiles], "time": time.time()})
    atomic_write_json(path, data)


@_never_raise("eval_windows.json (image)")
def annotate_eval_image(images_dir: Path, step: int, image_path: Optional[str], metrics: Optional[Dict] = None) -> None:
    """Adds the path of the evaluation image and the image metrics to the last evaluation."""
    path = Path(images_dir) / EVAL_WINDOWS_FILENAME
    data = read_json(path, None)
    if data is None:
        return
    if image_path:
        data.setdefault("image", {})["path"] = str(image_path)
    if metrics and data.get("evals"):
        last = data["evals"][-1]
        if int(last.get("step", -1)) == int(step):
            last["metrics"] = scalar_items(metrics)
    atomic_write_json(path, data)
