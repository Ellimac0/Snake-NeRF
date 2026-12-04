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

"""Basic profiler: running average duration of the decorated functions, printed at the end of the run.

Enabled with ``--logging.profiler basic`` (default), disabled with ``--logging.profiler none``.
"""

from __future__ import annotations

import functools
import time
from contextlib import ContextDecorator
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, List, TypeVar, Union, overload

from nerfstudio.configs import base_config as cfg
from nerfstudio.utils.rich_utils import CONSOLE

PROFILER: List["Profiler"] = []

CallableT = TypeVar("CallableT", bound=Callable)


@overload
def time_function(name_or_func: CallableT) -> CallableT: ...


@overload
def time_function(name_or_func: str) -> ContextManager[Any]: ...


def time_function(name_or_func: Union[CallableT, str]) -> Union[CallableT, ContextManager[Any]]:
    """Times a function (decorator) or a block of code (``with time_function("name"):``)."""
    return _TimeFunction(name_or_func)


class _TimeFunction(ContextDecorator):
    """Decorator / context manager that records the duration of a call."""

    def __init__(self, name: str):
        self.name = name
        self.start = 0.0

    def __new__(cls, func: Union[str, Callable]):
        instance = super().__new__(cls)
        if isinstance(func, str):
            instance.__init__(func)
            return instance
        if callable(func):
            instance.__init__(func.__qualname__)
            return instance(func)
        raise ValueError(f"Argument func of type {type(func)} is not a string or a callable.")

    def __enter__(self):
        self.start = time.time()

    def __exit__(self, *args, **kwargs):
        if PROFILER:
            PROFILER[0].update_time(self.name, self.start, time.time())

    def __call__(self, func: Callable):
        @functools.wraps(func)
        def inner(*args, **kwargs):
            """Calls the function inside the timing context."""
            with self:
                return func(*args, **kwargs)

        return inner


def flush_profiler(config: cfg.LoggingConfig) -> None:
    """Prints the profile if the profiler is enabled."""
    if config.profiler != "none" and PROFILER:
        PROFILER[0].print_profile()


def setup_profiler(config: cfg.LoggingConfig, log_dir: Path) -> None:
    """Creates the profiler (``log_dir`` is kept for API compatibility)."""
    if config.profiler != "none":
        PROFILER.append(Profiler(config))


class Profiler:
    """Running average of the duration of every profiled function."""

    def __init__(self, config: cfg.LoggingConfig):
        self.config = config
        self.profiler_dict: Dict[str, Dict[str, float]] = {}

    def update_time(self, func_name: str, start_time: float, end_time: float) -> None:
        """Adds a duration to the running average of a function."""
        val = end_time - start_time
        func_dict = self.profiler_dict.get(func_name, {"val": 0.0, "step": 0})
        prev_val, prev_step = func_dict["val"], func_dict["step"]
        self.profiler_dict[func_name] = {"val": (prev_val * prev_step + val) / (prev_step + 1), "step": prev_step + 1}

    def print_profile(self) -> None:
        """Prints the mean durations, longest first."""
        CONSOLE.print("Printing profiling stats, from longest to shortest duration in seconds")
        for k in sorted(self.profiler_dict, key=lambda k: self.profiler_dict[k]["val"], reverse=True):
            CONSOLE.print(f"{k:<20}: {self.profiler_dict[k]['val']:0.4f}")
