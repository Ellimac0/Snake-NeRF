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

"""Schedule of the sliding window over the tile grid.

Tiles are numbered column by column: ``tile_id = column * rows + row`` (column 0 is the
westernmost one, row 0 the southernmost one). A window of ``window_size x window_size`` tiles
travels the grid in boustrophedon order ("snake"): up the first band of columns, down the next
one, and so on. Two consecutive windows share ``window_size * (window_size - 1)`` tiles, which
stay in memory; the order minimises the loading and unloading of tiles, not the final quality
(tiles are fitted independently).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Sequence, Type

import numpy as np

from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.utils.rich_utils import CONSOLE


class WindowSlide(NamedTuple):
    """Tile movements of one window slide."""

    next_tiles: List[int]
    """Tiles of the new window."""
    to_save: List[int]
    """Tiles of the finished window, written to disk."""
    to_remove: List[int]
    """Tiles that leave memory."""
    to_instantiate: List[int]
    """Tiles created in memory (never trained, or reloaded from disk)."""
    to_load: List[int]
    """Tiles reloaded from their checkpoint."""


def snake_windows(grid_size: Sequence[int], window_size: int) -> List[List[int]]:
    """All the windows of the run, in boustrophedon order.

    Args:
        grid_size: [rows, cols] of the tile grid.
        window_size: side of the square window, in tiles.
    """
    rows, cols = int(grid_size[0]), int(grid_size[1])
    if rows * cols == 1:
        return [[0]]
    # grid[c, r] = tile id of column c, row r
    grid = np.arange(rows * cols).reshape((cols, rows))
    windows = []
    for c in range(cols - window_size + 1):
        starts = range(rows - window_size + 1)
        for r in starts if c % 2 == 0 else reversed(starts):
            windows.append(grid[c : c + window_size, r : r + window_size].flatten().tolist())
    return windows


def tile_neighbors(grid_size: Sequence[int]) -> Dict[int, List[int]]:
    """8-neighbourhood of every tile of the grid."""
    rows, cols = int(grid_size[0]), int(grid_size[1])
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    neighbors = {}
    for c in range(cols):
        for r in range(rows):
            neighbors[c * rows + r] = [
                (c + dc) * rows + (r + dr) for dc, dr in offsets if 0 <= c + dc < cols and 0 <= r + dr < rows
            ]
    return neighbors


@dataclass
class GridManagerConfig(InstantiateConfig):
    """Sliding window configuration."""

    _target: Type = field(default_factory=lambda: GridManager)
    """Target class to instantiate."""
    grid_size: List[int] = field(default_factory=lambda: [1, 1])
    """[rows, cols] of the tile grid."""
    window_size: int = 1
    """Side of the square window, in tiles."""
    steps_per_window: int = 1000
    """Training steps of every window."""


class GridManager:
    """Keeps track of the current window and decides which tiles move at every slide."""

    config: GridManagerConfig

    def __init__(self, config: GridManagerConfig, start_window: int = 0) -> None:
        self.config = config
        rows, cols = (int(v) for v in config.grid_size)
        if rows * cols > 1 and (rows < config.window_size or cols < config.window_size):
            raise ValueError(f"grid {config.grid_size} smaller than a {config.window_size}x{config.window_size} window")
        self.num_tiles = rows * cols
        self.windows = snake_windows(config.grid_size, config.window_size)
        self.neighbors = tile_neighbors(config.grid_size)
        self.set_window(start_window)

    def set_window(self, index: int) -> None:
        """Moves the window to the given position of the schedule."""
        self.window_index = index
        self.active_tiles = list(self.windows[index])

    def step(self, train_count: int, trained_tiles: Sequence[int]):
        """Called after every training step; returns a :class:`WindowSlide` when the window moves.

        Args:
            train_count: number of training steps done so far.
            trained_tiles: tiles that already have a checkpoint or are in memory.
        """
        if train_count % self.config.steps_per_window != 0:
            return None
        previous = list(self.windows[self.window_index])
        trained = set(trained_tiles) | set(previous)
        self.set_window(self.window_index + 1)
        nxt = self.active_tiles
        to_load = [t for t in nxt if t not in previous and t in trained]
        slide = WindowSlide(
            next_tiles=list(nxt),
            # The whole finished window is saved: a resumed run finds the shared tiles up to date.
            to_save=list(previous),
            to_remove=[t for t in previous if t not in nxt],
            to_instantiate=sorted(set(nxt) - trained) + to_load,
            to_load=to_load,
        )
        CONSOLE.print(
            f"window {self.window_index}: tiles {slide.next_tiles} | save {slide.to_save} | "
            f"remove {slide.to_remove} | new {slide.to_instantiate} | reload {slide.to_load}"
        )
        return slide
