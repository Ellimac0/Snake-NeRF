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

"""Time and memory measurements of code blocks (CPU wall time, CUDA time, CPU and GPU memory).

Used when ``profile_timing`` is enabled: every training step records the cost of each phase
(data, ray generation, masking, ordering, field queries, gather, rendering, loss) and the trainer
dumps the aggregated values at every window slide.

    with profile_block("forward", enabled=True) as p:
        outputs = model(ray_bundle)
    print(p.result.wall_ms)
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional

import psutil
import pynvml
import torch

_PROCESS = psutil.Process(os.getpid())
_NVML_READY: Optional[bool] = None


def _nvml_ready() -> bool:
    """Initializes NVML once; False when no NVIDIA driver is available."""
    global _NVML_READY
    if _NVML_READY is None:
        try:
            pynvml.nvmlInit()
            _NVML_READY = True
        except pynvml.NVMLError:
            _NVML_READY = False
    return _NVML_READY


def process_ram_mb() -> float:
    """Resident memory of the current process (MB)."""
    return _PROCESS.memory_info().rss / 1024**2


def gpu_used_mb(device: int = 0) -> float:
    """GPU memory used on the device by all processes, as reported by NVML (MB)."""
    if not torch.cuda.is_available() or not _nvml_ready():
        return 0.0
    handle = pynvml.nvmlDeviceGetHandleByIndex(device)
    return pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1024**2


def _torch_allocated_mb() -> float:
    """Memory allocated by PyTorch (MB)."""
    return torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0


def _torch_reserved_mb() -> float:
    """Memory reserved by PyTorch (MB)."""
    return torch.cuda.memory_reserved() / 1024**2 if torch.cuda.is_available() else 0.0


@dataclass
class ProfileResult:
    """Measurements of one block."""

    name: str
    gpu_ms: Optional[float]
    """CUDA time between the start and end events (None without CUDA)."""
    wall_ms: float
    """Wall-clock time (CPU, GPU and framework overhead)."""
    cpu_before_mb: float
    cpu_after_mb: float
    cpu_delta_mb: float
    torch_before_mb: float
    torch_after_mb: float
    torch_delta_mb: float
    torch_peak_mb: float
    """Peak memory allocated by PyTorch during the block."""
    torch_reserv_mb: float
    """Memory held by the PyTorch caching allocator."""
    nvml_before_mb: float
    nvml_after_mb: float
    nvml_delta_mb: float
    kernel_overhead_mb: float
    """NVML delta minus PyTorch delta: memory allocated outside PyTorch (custom CUDA kernels)."""


# Measured quantities, in the order of ProfileResult (everything but the name).
RESULT_FIELDS: List[str] = [f.name for f in fields(ProfileResult) if f.name != "name"]


class profile_block:
    """Context manager measuring the time and memory of a block; ``.result`` is set on exit.

    Args:
        name: label of the block.
        device: CUDA device index.
        enabled: when False, the block runs unmeasured and ``.result`` stays None.
    """

    def __init__(self, name: str = "block", device: int = 0, enabled: bool = True):
        self.name = name
        self.device = device
        self.enabled = enabled
        self.result: Optional[ProfileResult] = None
        self._cuda = torch.cuda.is_available()

    def __enter__(self):
        if not self.enabled:
            return self
        if self._cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self._cpu_before = process_ram_mb()
        self._torch_before = _torch_allocated_mb()
        self._nvml_before = gpu_used_mb(self.device)
        if self._cuda:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self._wall_start = time.perf_counter()
        return self

    def __exit__(self, *_):
        if not self.enabled:
            return False
        if self._cuda:
            self._end_event.record()
            torch.cuda.synchronize(self.device)
        wall_ms = (time.perf_counter() - self._wall_start) * 1000
        cpu_after = process_ram_mb()
        torch_after = _torch_allocated_mb()
        nvml_after = gpu_used_mb(self.device)
        self.result = ProfileResult(
            name=self.name,
            gpu_ms=self._start_event.elapsed_time(self._end_event) if self._cuda else None,
            wall_ms=wall_ms,
            cpu_before_mb=self._cpu_before,
            cpu_after_mb=cpu_after,
            cpu_delta_mb=cpu_after - self._cpu_before,
            torch_before_mb=self._torch_before,
            torch_after_mb=torch_after,
            torch_delta_mb=torch_after - self._torch_before,
            torch_peak_mb=torch.cuda.max_memory_allocated(self.device) / 1024**2 if self._cuda else 0.0,
            torch_reserv_mb=_torch_reserved_mb(),
            nvml_before_mb=self._nvml_before,
            nvml_after_mb=nvml_after,
            nvml_delta_mb=nvml_after - self._nvml_before,
            kernel_overhead_mb=(nvml_after - self._nvml_before) - (torch_after - self._torch_before),
        )
        return False


class ProfileAggregator:
    """Accumulates the per-step measurements of a run, phase by phase.

    ``phases[name]`` holds the name of the block and one list per measured quantity; ``metrics``
    holds the per-step training PSNR and the per-tile metrics.
    """

    def __init__(self) -> None:
        self.phases: Dict[str, Dict] = {}
        self.metrics: Dict[str, List[float]] = {}

    def add(self, phase: str, result: Optional[ProfileResult]) -> None:
        """Appends the measurements of one block to its phase."""
        if result is None:
            return
        if phase not in self.phases:
            self.phases[phase] = {"name": result.name, **{key: [] for key in RESULT_FIELDS}}
        values = asdict(result)
        for key in RESULT_FIELDS:
            self.phases[phase][key].append(values[key])

    def add_metrics(self, metrics: Dict[str, torch.Tensor]) -> None:
        """Appends the training PSNR and the per-tile metrics of one step."""
        for key, value in metrics.items():
            if key == "psnr" or key.startswith(("psnr_tile_", "ray_fraction_tile_")):
                self.metrics.setdefault(key, []).append(float(value))

    def as_dict(self) -> Dict:
        """Everything recorded so far, JSON serializable."""
        return {"phases": self.phases, "metrics": self.metrics}
