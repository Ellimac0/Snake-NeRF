#!/usr/bin/env python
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

"""Evaluation video of a run: a virtual pinhole camera orbits a point, follows a drone path or
sweeps an area.

    python -m nerfstudio.scripts.render_video --load-config outputs/.../config.yml \\
        --pattern rotation --tile 4 --channels rgb altitude --layout grid

Patterns (--pattern):
  rotation   orbit around --center (lat lon) or --tile, off-nadir angle from --off-nadir-start to
             --off-nadir-end (0 -> 70 by default), --turns turns in --duration seconds;
  waypoints  drone on --waypoints lat,lon lat,lon ... at --speed m/s and --altitude-m above the
             ground, tilted forward by the off-nadir angle (0 by default: looking down);
  snake      drone sweeping --snake-area lat1 lon1 lat2 lon2 back and forth.

Only the tiles in memory are rendered: --grid-in-memory N loads a block of N x N tiles around the
target (it follows the camera for waypoints / snake). Tiles without checkpoint (never trained) are
not loaded. One pass of the model gives all the channels (--channels), combined with --layout grid
(mosaic), cycle (one channel every --cycle-seconds) or wipe.

Outputs in <run>/nerfstudio_tifs/Eval/videos/<name>/: frames/<channel>/00000.png, state.json
(parameters, poses, scales), video_<channels>.mp4. Running the same command again resumes where it
stopped (frames already rendered are skipped). --compose-only assembles the video again (e.g. with
another --layout) without rendering.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import tyro
import yaml

from nerfstudio.engine.trainer import TrainerConfig, color_field_checkpoint_path, tile_checkpoint_path
from nerfstudio.scripts.eval import load_eval_pipeline, window_color_steps
from nerfstudio.utils import video_paths as vp, video_render as vr, virtual_cameras as vc
from nerfstudio.utils.rich_utils import CONSOLE

PREVIEW_FRAMES = 64
PREVIEW_WIDTH = 250
PREVIEW_FPS = 8.0

# Parameters that define the frames: the default output name derives from them (same command, same folder).
PATH_KEYS = (
    "pattern",
    "center",
    "tile",
    "waypoints",
    "snake_area",
    "speed",
    "altitude_m",
    "size",
    "fps",
    "duration",
    "off_nadir_start",
    "off_nadir_end",
    "azimuth_start",
    "turns",
    "ease",
    "grid_in_memory",
    "distance_m",
    "fov_deg",
    "view_extent_m",
    "up",
    "corner_radius_m",
    "snake_overlap",
    "color_field_step",
    "preview",
)


# --------------------------------------------------------------------------- tiles in memory


class TileStreamer:
    """Loads and releases tiles of the model from their checkpoints."""

    def __init__(self, model: Any, checkpoint_dir: Path):
        self.model = model
        self.checkpoint_dir = Path(checkpoint_dir)
        self.loaded: set = set()
        # Tiles created (randomly initialized) with the pipeline.
        model.remove_tiles(list(model.tile_fields.keys()))
        model.set_active_tiles([])

    def trained(self, tile: int) -> bool:
        """The tile has a checkpoint."""
        return tile_checkpoint_path(self.checkpoint_dir, tile).exists()

    def ensure(self, wanted: Sequence[int]) -> List[int]:
        """Keeps exactly the trained tiles of ``wanted`` in memory; returns them."""
        wanted_l = sorted({int(t) for t in wanted if self.trained(t)})
        if set(wanted_l) == self.loaded:
            return wanted_l
        self.model.remove_tiles(sorted(self.loaded - set(wanted_l)))
        add = [t for t in wanted_l if t not in self.loaded]
        self.model.set_active_tiles(wanted_l)
        if add:
            self.model.instantiate_tiles(add)
            for t in add:
                state = torch.load(tile_checkpoint_path(self.checkpoint_dir, t), map_location="cpu", weights_only=False)
                self.model.load_state_dict(state["model"], strict=False)
                self.model.tile_steps[t] = int(state["tile_step"])
                del state
        self.model.to(self.model.device)
        self.model.eval()
        self.loaded = set(wanted_l)
        return wanted_l


def occlusion_height(tiles: Dict[int, vc.Tile], block: Sequence[int], center: np.ndarray, range_: np.ndarray) -> float:
    """Height (m) above which a ray can enter the block through a side face: the highest roof of the
    tiles around the block, and at least the highest ground of the block."""
    pos, _, _ = vp.tile_grid(tiles)
    cols = [pos[a][0] for a in block]
    rows = [pos[a][1] for a in block]
    ring = [
        a
        for a, (c, r) in pos.items()
        if min(cols) - 1 <= c <= max(cols) + 1 and min(rows) - 1 <= r <= max(rows) + 1 and a not in set(block)
    ]
    ground = max(float(tiles[a].ground_z * range_[2] + center[2]) for a in block)
    roofs = [float(tiles[a].roof_z * range_[2] + center[2]) for a in ring]
    return max([ground] + roofs)


def color_field_steps(checkpoint_dir: Path) -> List[int]:
    """Steps of the color field checkpoints of a run."""
    steps = []
    for p in Path(checkpoint_dir).glob("color_field_step-*.ckpt"):
        try:
            steps.append(int(p.stem.split("-")[-1]))
        except ValueError:
            pass
    return sorted(steps)


def pick_color_field(
    steps: Sequence[int], windows: Sequence[Sequence[int]], window_steps: Sequence[int], tile: Optional[int], mode: str
) -> int:
    """Color field checkpoint used to render a tile.

    auto: the one of the end of the last window that contains the tile, i.e. the one trained with
    the final state of the tile (as ns-eval); final: the last one; an integer: that step.
    """
    if not steps:
        raise FileNotFoundError("no color_field_step-*.ckpt in the run")
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "final"):
        step = int(mode)
        if step not in steps:
            raise FileNotFoundError(
                f"color_field_step-{step:09d}.ckpt not found (available: {steps[0]} ... {steps[-1]})"
            )
        return step
    if mode == "final" or tile is None:
        return steps[-1]
    last = max((k for k, w in enumerate(windows) if int(tile) in {int(x) for x in w}), default=None)
    if last is None:
        return steps[-1]
    expected = window_steps[last]
    if expected not in steps:
        CONSOLE.print(
            f"[yellow]Color field of window {last} (step {expected}) not found: last checkpoint {steps[-1]}[/yellow]"
        )
        return steps[-1]
    return expected


# --------------------------------------------------------------------------- command


@dataclass
class RenderVideo:
    """Pinhole video of a Snake-NeRF run: orbit, drone path or area sweep."""

    load_config: Path
    """config.yml of the run."""
    pattern: Literal["rotation", "waypoints", "snake"] = "rotation"
    """Orbit around a point, drone along waypoints, sweep of an area."""
    center: Optional[Tuple[float, float]] = None
    """rotation: target, latitude longitude (WGS84)."""
    tile: Optional[int] = None
    """rotation: centre of this tile (instead of --center)."""
    waypoints: Tuple[str, ...] = ()
    """waypoints: 'lat,lon' waypoints, at least two."""
    snake_area: Optional[Tuple[float, float, float, float]] = None
    """snake: corners lat1 lon1 lat2 lon2 of the area."""
    speed: float = 20.0
    """waypoints / snake: ground speed (m/s)."""
    altitude_m: Optional[float] = None
    """waypoints / snake: camera height above the ground (m); default: just above the tiles."""
    channels: Tuple[str, ...] = ("rgb",)
    """One or more of rgb, altitude, depth, accumulation."""
    layout: Literal["grid", "cycle", "wipe"] = "grid"
    """Several channels: mosaic, one channel at a time, or a wipe from one to the next."""
    cycle_seconds: float = 3.0
    """cycle: duration of every channel (s)."""
    wipe_seconds: float = 4.0
    """wipe: duration of a wipe (s)."""
    size: Tuple[int, int] = (1000, 1000)
    """Width height of one view (px); with grid the video is columns x rows views."""
    fps: float = 30.0
    """Frames per second."""
    duration: float = 30.0
    """rotation: duration (s). waypoints / snake: length / speed."""
    off_nadir_start: Optional[float] = None
    """Off-nadir angle at the start (degrees, 0 = nadir); default 0."""
    off_nadir_end: Optional[float] = None
    """Off-nadir angle at the end; default 70 for rotation, 0 for waypoints / snake."""
    azimuth_start: float = 180.0
    """rotation: start azimuth of the camera seen from the target (degrees from north, clockwise); 180 = north up."""
    turns: float = 1.0
    """rotation: number of turns."""
    ease: bool = True
    """The off-nadir angle starts and stops smoothly."""
    grid_in_memory: int = 3
    """N: block of N x N tiles in memory around the target."""
    distance_m: Optional[float] = None
    """rotation: camera to target distance (m); default: camera above the tiles at the largest off-nadir angle."""
    fov_deg: Optional[float] = None
    """Horizontal field of view (degrees); default: rotation, --view-extent-m visible; drone, 60."""
    view_extent_m: Optional[float] = None
    """rotation: width seen at the target (m); default 1.2 x the tile."""
    up: Literal["travel", "north"] = "travel"
    """waypoints / snake: direction of travel or north at the top of the image."""
    corner_radius_m: float = 40.0
    """waypoints / snake: rounding of the corners (m)."""
    snake_overlap: float = 0.1
    """snake: overlap between two passes."""
    color_field_step: Optional[str] = None
    """Color field: auto (rotation: last window of the tile; waypoints / snake: last window of the tile
    under the target, frame by frame), final (the last one for every frame), or a step."""
    name: Optional[str] = None
    """Output folder name; default: pattern + fingerprint of the parameters (same command = resume)."""
    output_dir: Optional[Path] = None
    """Default: <run>/nerfstudio_tifs/Eval/videos."""
    preview: bool = False
    """Preview: 64 frames, 250 px wide, 8 frames per second."""
    background: Tuple[int, int, int] = (40, 40, 40)
    """Colour of the pixels that are not rendered."""
    labels: bool = True
    """Channel name in the frames (several channels)."""
    alt_range: Optional[Tuple[float, float]] = None
    """Scale of the altitude channel (m); default: 2-98 percentiles of the first frame."""
    encode: bool = True
    """Encodes the video with ffmpeg."""
    crf: int = 18
    """H.264 quality (lower is better)."""
    preset: str = "veryfast"
    """H.264 preset."""
    max_rays_per_call: int = 2**20
    """Rays per call to the model."""
    compose_only: bool = False
    """Assembles the video from the frames already rendered (requires --keep-frames), without the model."""
    keep_frames: bool = False
    """Keeps the frames after encoding (needed by --compose-only); otherwise they are deleted."""

    # ------------------------------------------------------------------ paths

    def _path_key(self) -> str:
        """Fingerprint of the parameters that define the frames."""
        d = {k: getattr(self, k) for k in PATH_KEYS}
        d["load_config"] = str(Path(self.load_config).resolve())
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]

    def _out_dir(self) -> Path:
        """Output folder of the video."""
        base = self.output_dir or (Path(self.load_config).parent / "nerfstudio_tifs" / "Eval" / "videos")
        name = self.name or f"{self.pattern}_{self._path_key()}" + ("_preview" if self.preview else "")
        return Path(base) / name

    def _size(self) -> Tuple[int, int]:
        """Size (width, height) of one view."""
        w, h = int(self.size[0]), int(self.size[1])
        if self.preview:
            return PREVIEW_WIDTH, max(2, int(round(PREVIEW_WIDTH * h / w)))
        return w, h

    def _fps(self) -> float:
        """Frames per second."""
        return PREVIEW_FPS if self.preview else float(self.fps)

    # ------------------------------------------------------------------ main

    def main(self) -> None:
        """Renders the missing frames, then composes and encodes the video."""
        channels = vr.resolve_channels(self.channels)
        out = self._out_dir()
        if self.compose_only:
            self._compose_and_encode(out, channels, json.loads((out / "state.json").read_text()))
            return
        out.mkdir(parents=True, exist_ok=True)
        state_path = out / "state.json"
        old = json.loads(state_path.read_text()) if state_path.exists() else None
        if old and old.get("path_key") != self._path_key():
            raise SystemExit(f"{out} holds another video (different parameters): choose another --name")
        done_video = out / video_name(channels, self.layout)
        if done_video.exists() and not all((out / "frames" / c).is_dir() for c in channels):
            CONSOLE.print(
                f"[bold green]Video already rendered: {done_video}[/bold green] (delete it to render it again)"
            )
            return

        setup = self._setup()
        poses, info = self._poses(setup)
        width, height = self._size()
        state = old or {}
        state.update(info)
        state.update(
            {
                "path_key": self._path_key(),
                "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in dataclasses.asdict(self).items()},
                "n_frames": len(poses),
                "fps": self._fps(),
                "width": width,
                "height": height,
                "poses": poses,
                "channels_rendered": sorted(set(state.get("channels_rendered", [])) | set(channels)),
            }
        )
        state.setdefault("ranges", {})
        state_path.write_text(json.dumps(state))
        duration = len(poses) / self._fps()
        CONSOLE.print(
            f"[bold]{len(poses)} frames {width}x{height} ({duration:.1f} s at {self._fps():g} fps), "
            f"channels {channels}, at most {len(poses) * width * height / 1e6:.0f} M rays[/bold] -> {out}"
        )
        self._render(setup, poses, info, channels, state, state_path, out, width, height)
        self._compose_and_encode(out, channels, state)

    # ------------------------------------------------------------------ setup

    def _setup(self) -> Dict[str, Any]:
        """Loads the run: pipeline, tile footprints, windows, color field checkpoints."""
        config = yaml.load(Path(self.load_config).read_text(), Loader=yaml.Loader)
        assert isinstance(config, TrainerConfig)
        checkpoint_dir = Path(self.load_config).parent / config.relative_model_dir
        pipeline = load_eval_pipeline(config)
        model = pipeline.model
        camera, _ = pipeline.datamanager.next_eval_image(0)
        center, range_ = vc.to_vec3(camera.utm_center), vc.to_vec3(camera.utm_range)
        tiles = vc.tiles_from_metadata(model.metadata, center, range_, model.geoid_offset)
        windows = [list(map(int, w)) for w in pipeline.gridmanager.windows]
        window_steps = window_color_steps(len(windows), int(pipeline.gridmanager.config.steps_per_window))
        return {
            "checkpoint_dir": checkpoint_dir,
            "model": model,
            "streamer": TileStreamer(model, checkpoint_dir),
            "template": vc.ray_template(camera),
            "center": center,
            "range": range_,
            "tiles": tiles,
            "zone": vc.utm_zone(model.metadata),
            "windows": windows,
            "window_steps": window_steps,
            "color_steps": color_field_steps(checkpoint_dir),
            "z_top": max(t.z_hi for t in tiles.values()) * range_[2] + center[2],
        }

    def _xy(self, setup: Dict[str, Any], lat: float, lon: float) -> Tuple[float, float]:
        """UTM coordinates of a latitude / longitude inside the tile grid."""
        number, letter = setup["zone"]
        x, y = vp.latlon_to_utm(lat, lon, number, letter)
        if vp.tile_at(setup["tiles"], x, y) is None:
            raise SystemExit(f"({lat}, {lon}) -> UTM ({x:.1f}, {y:.1f}) is outside the tile grid")
        return x, y

    def _ground(self, setup: Dict[str, Any], tile: int) -> float:
        """Ground altitude (z of the rays) of a tile."""
        return float(setup["tiles"][tile].ground_z * setup["range"][2] + setup["center"][2])

    def _pick(self, setup: Dict[str, Any], tile: Optional[int], mode: Optional[str]) -> int:
        """Color field checkpoint for a tile."""
        return pick_color_field(setup["color_steps"], setup["windows"], setup["window_steps"], tile, mode or "auto")

    # ------------------------------------------------------------------ paths

    def _poses(self, setup: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Camera poses of the video and their parameters."""
        if self.pattern == "rotation":
            return self._rotation_poses(setup)
        return self._drone_poses(setup)

    def _rotation_poses(self, setup: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Orbit around a tile or a point."""
        tiles = setup["tiles"]
        width, _ = self._size()
        n_frames = PREVIEW_FRAMES if self.preview else max(2, int(round(self.duration * self.fps)))
        if self.center is not None:
            x, y = self._xy(setup, *self.center)
            tile = vp.tile_at(tiles, x, y)
        elif self.tile is not None:
            tile = int(self.tile)
            if tile not in tiles:
                raise SystemExit(f"unknown tile {tile}")
            t = tiles[tile]
            x, y = (t.x0 + t.x1) / 2, (t.y0 + t.y1) / 2
        else:
            raise SystemExit("rotation: give --center lat lon or --tile")
        if not setup["streamer"].trained(tile):
            raise SystemExit(f"tile {tile} was never trained (no tile_{tile}.ckpt)")
        block = setup["streamer"].ensure(vp.block_tiles(tiles, x, y, self.grid_in_memory))
        step = self._pick(setup, tile, self.color_field_step)
        self._load_color_field(setup, step)
        z = vr.surface_z(
            setup["model"],
            x,
            y,
            setup["template"],
            setup["center"],
            setup["range"],
            setup["z_top"],
            setup["model"].geoid_offset,
        )
        if z is None:
            z = self._ground(setup, tile)
            CONSOLE.print("[yellow]No surface rendered at the target: ground altitude of the tile used[/yellow]")
        t = tiles[tile]
        tile_width = max(t.x1 - t.x0, t.y1 - t.y0)
        off0 = 0.0 if self.off_nadir_start is None else self.off_nadir_start
        off1 = 70.0 if self.off_nadir_end is None else self.off_nadir_end
        min_distance = vp.rotation_distance(z, setup["z_top"], max(abs(off0), abs(off1)), 2.0 * tile_width)
        distance = self.distance_m
        if distance is None:
            distance = min_distance
        elif distance < min_distance - 1e-6:
            CONSOLE.print(
                f"[yellow]Distance {distance:.0f} m: the camera would enter the tile volume, "
                f"set to {min_distance:.0f} m[/yellow]"
            )
            distance = min_distance
        if self.fov_deg is not None:
            fov = float(self.fov_deg)
        else:
            extent = self.view_extent_m or 1.2 * tile_width
            fov = math.degrees(2 * math.atan(extent / 2.0 / distance))
        poses = vp.rotation_path([x, y, z], distance, off0, off1, self.azimuth_start, self.turns, n_frames, self.ease)
        for p in poses:
            p["tiles"] = block
            p["color_field_step"] = step
        info = {
            "fx": vp.fx_from_fov(width, fov),
            "fov_deg": fov,
            "distance_m": distance,
            "target": [x, y, z],
            "tile": tile,
            "color_field_step": step,
            "fixed_block": block,
        }
        CONSOLE.print(
            f"Orbit around tile {tile} ({x:.1f}, {y:.1f}, z {z:.1f} m), distance {distance:.0f} m, "
            f"field of view {fov:.1f} deg, off-nadir {off0:g} -> {off1:g} deg, tiles in memory {block}"
        )
        return poses, info

    def _drone_poses(self, setup: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Drone path along waypoints or over an area."""
        width, _ = self._size()
        fov = float(self.fov_deg) if self.fov_deg is not None else 60.0
        if self.pattern == "waypoints":
            if len(self.waypoints) < 2:
                raise SystemExit("waypoints: give at least two --waypoints lat,lon")
            points = [self._xy(setup, *vp.parse_latlon(w)) for w in self.waypoints]
            sample = points
        else:
            if self.snake_area is None:
                raise SystemExit("snake: give --snake-area lat1 lon1 lat2 lon2")
            la1, lo1, la2, lo2 = self.snake_area
            (x1, y1), (x2, y2) = self._xy(setup, la1, lo1), self._xy(setup, la2, lo2)
            points = None
            sample = [(x1, y1), (x2, y2), (x1, y2), (x2, y1)]
        under = self._tiles_along(setup, sample)
        z_ground = float(np.median([self._ground(setup, a) for a in under])) if under else float(setup["center"][2])
        z_camera = z_ground + self.altitude_m if self.altitude_m is not None else setup["z_top"] + 50.0
        if z_camera < setup["z_top"] + 20.0:
            CONSOLE.print(
                f"[yellow]Altitude {z_camera - z_ground:.0f} m: the camera would be inside the tile volume, "
                f"set to {setup['z_top'] + 20.0 - z_ground:.0f} m above the ground[/yellow]"
            )
            z_camera = setup["z_top"] + 20.0
        if points is None:
            across = vp.ground_width(z_camera - z_ground, fov)
            points = vp.snake_waypoints(x1, y1, x2, y2, across * (1.0 - self.snake_overlap))
        off0 = 0.0 if self.off_nadir_start is None else self.off_nadir_start
        off1 = 0.0 if self.off_nadir_end is None else self.off_nadir_end
        poses, length = vp.drone_path(
            points,
            z_camera,
            z_ground,
            self.speed,
            self.fps,
            off0,
            off1,
            self.up,
            self.corner_radius_m,
            n_frames=PREVIEW_FRAMES if self.preview else None,
        )
        for p in poses:
            p["tiles"] = vp.block_tiles(setup["tiles"], p["target"][0], p["target"][1], self.grid_in_memory)
        steps = self._drone_color_fields(setup, poses)
        info = {
            "fx": vp.fx_from_fov(width, fov),
            "fov_deg": fov,
            "length_m": length,
            "z_camera": z_camera,
            "z_ground": z_ground,
            "waypoints_utm": [list(map(float, p)) for p in points],
            "color_field_steps": sorted(set(steps)),
        }
        CONSOLE.print(
            f"{self.pattern}: {length / 1000:.2f} km at {self.speed:g} m/s = {length / self.speed:.0f} s, "
            f"{z_camera - z_ground:.0f} m above the ground, field of view {fov:.0f} deg "
            f"(ground width {vp.ground_width(z_camera - z_ground, fov):.0f} m)"
        )
        return poses, info

    def _drone_color_fields(self, setup: Dict[str, Any], poses: List[Dict[str, Any]]) -> List[int]:
        """Color field of every frame: the one of the tile under the target (auto mode, default),
        as ns-eval for that tile. A single color field for the whole path would decode the tiles
        trained early with a color field that kept learning after them."""
        mode = self.color_field_step or "auto"
        memo: Dict[Optional[int], int] = {}
        out: List[int] = []
        last_tile = None
        for p in poses:
            tile = vp.tile_at(setup["tiles"], p["target"][0], p["target"][1])
            if tile is None or not setup["streamer"].trained(tile):
                tile = last_tile  # Outside the grid or untrained tile: keep the previous color field.
            if tile not in memo:
                memo[tile] = self._pick(setup, tile, mode)
            p["color_field_step"] = int(memo[tile])
            out.append(p["color_field_step"])
            last_tile = tile
        changes = sum(a != b for a, b in zip(out[:-1], out[1:]))
        CONSOLE.print(f"Color field: {len(set(out))} checkpoint(s) along the path, {changes} change(s) (mode {mode})")
        return out

    @staticmethod
    def _tiles_along(setup: Dict[str, Any], pts: Sequence[Sequence[float]]) -> List[int]:
        """Tiles under a polyline (sampled every 25 m)."""
        out = set()
        p = np.asarray(pts, dtype=float)
        for a, b in zip(p[:-1], p[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 25.0))
            for u in np.linspace(0, 1, n):
                t = vp.tile_at(setup["tiles"], *(a + u * (b - a)))
                if t is not None:
                    out.add(t)
        return sorted(out)

    # ------------------------------------------------------------------ rendering

    @staticmethod
    def _load_color_field(setup: Dict[str, Any], step: int) -> None:
        """Loads a color field checkpoint (no-op if already loaded)."""
        if setup.get("color_field_loaded") == step:
            return
        state = torch.load(
            color_field_checkpoint_path(setup["checkpoint_dir"], step), map_location="cpu", weights_only=False
        )
        setup["model"].load_state_dict(state["model"], strict=False)
        setup["model"].eval()
        setup["color_field_loaded"] = step
        CONSOLE.print(f"Color field: color_field_step-{step:09d}.ckpt")

    def _render(self, setup, poses, info, channels, state, state_path, out: Path, width: int, height: int) -> None:
        """Renders the frames that are not on disk yet."""
        from PIL import Image

        tiles, streamer, model = setup["tiles"], setup["streamer"], setup["model"]
        colour = vr.needs_colour(channels)
        for c in channels:
            (out / "frames" / c).mkdir(parents=True, exist_ok=True)
        todo = [
            i for i in range(len(poses)) if not all((out / "frames" / c / f"{i:05d}.png").exists() for c in channels)
        ]
        if not todo:
            CONSOLE.print("All the frames are already rendered")
            return
        CONSOLE.print(f"{len(todo)} frame(s) to render ({len(poses) - len(todo)} already done)")
        start, done, warned = time.time(), 0, False
        for i in todo:
            pose = poses[i]
            self._load_color_field(setup, int(pose["color_field_step"]))
            loaded = streamer.ensure(pose["tiles"])
            if not loaded:
                if not warned:
                    CONSOLE.print("[yellow]Untrained tiles under a part of the path: blank frames[/yellow]")
                    warned = True
                blank = np.empty((height, width, 3), dtype=np.uint8)
                blank[:] = np.asarray(self.background, dtype=np.uint8)
                for c in channels:
                    Image.fromarray(blank).save(out / "frames" / c / f"{i:05d}.png", compress_level=1)
                continue
            footprint = vp.block_footprint(tiles, loaded)
            z_bottom = min(tiles[a].z_lo for a in loaded)
            z_occlusion = occlusion_height(tiles, loaded, setup["center"], setup["range"])
            outputs, valid = vr.render_view(
                model,
                pose,
                width,
                height,
                info["fx"],
                setup["template"],
                setup["center"],
                setup["range"],
                footprint,
                z_bottom,
                colour,
                self.max_rays_per_call,
                z_occlusion,
            )
            missing = [c for c in channels if c not in state["ranges"] and vr.CHANNELS[c]["kind"] != "rgb"]
            if missing:
                state["ranges"].update(vr.auto_ranges(missing, outputs, valid))
                if self.alt_range is not None and "altitude" in missing:
                    state["ranges"]["altitude"] = [float(self.alt_range[0]), float(self.alt_range[1])]
                state_path.write_text(json.dumps(state))
            for c in channels:
                img = vr.colorize(c, outputs, valid, state["ranges"], self.background)
                Image.fromarray(img).save(out / "frames" / c / f"{i:05d}.png", compress_level=1)
            done += 1
            del outputs
            if done == 1 or done % max(1, len(todo) // 40) == 0 or done == len(todo):
                elapsed = time.time() - start
                remaining = elapsed / done * (len(todo) - done)
                CONSOLE.print(
                    f"Frame {i + 1}/{len(poses)}: {elapsed / done:.1f} s/frame, ~{remaining / 3600:.2f} h left, "
                    f"{valid.mean() * 100:.0f} % of the pixels rendered, tiles {loaded}"
                )

    # ------------------------------------------------------------------ video

    def _compose_and_encode(self, out: Path, channels: Sequence[str], state: Dict[str, Any]) -> None:
        """Composes the channels of every frame and encodes the video."""
        from PIL import Image

        n, fps = int(state["n_frames"]), float(state["fps"])
        missing = [c for c in channels if not (out / "frames" / c / f"{n - 1:05d}.png").exists()]
        if missing:
            raise SystemExit(
                f"Frames missing for {missing} (deleted after an encoding without --keep-frames, "
                f"or unfinished render): run again without --compose-only"
            )
        w, h = vr.output_size(self.layout, len(channels), int(state["width"]), int(state["height"]))
        video = out / video_name(channels, self.layout)
        suffix = video.stem[len("video_") :]

        def frame(i: int) -> np.ndarray:
            """Composed frame i."""
            images = {c: np.asarray(Image.open(out / "frames" / c / f"{i:05d}.png").convert("RGB")) for c in channels}
            return vr.compose(
                images,
                channels,
                self.layout,
                i / fps,
                self.cycle_seconds,
                self.wipe_seconds,
                self.labels,
                self.background,
            )

        exe = vr.find_ffmpeg() if self.encode else None
        if exe is None:
            composed = out / f"composed_{suffix}"
            composed.mkdir(exist_ok=True)
            for i in range(n):
                Image.fromarray(frame(i)).save(composed / f"{i:05d}.png", compress_level=1)
            reason = "ffmpeg not found" if self.encode else "--encode False"
            CONSOLE.print(
                f"[yellow]{reason}: composed frames in {composed}[/yellow]\n"
                + vr.ffmpeg_command(str(composed / "%05d.png"), fps, video, self.crf, self.preset)
            )
            return
        tmp = video.with_name(video.stem + ".part.mp4")
        encoder = vr.VideoEncoder(tmp, w, h, fps, self.crf, self.preset, exe)
        try:
            for i in range(n):
                encoder.write(frame(i))
        except BaseException:
            encoder.proc.kill()
            tmp.unlink(missing_ok=True)
            raise
        encoder.close()
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise SystemExit(f"Empty video: {tmp} (frames kept)")
        tmp.replace(video)
        CONSOLE.print(f"[bold green]Video: {video}[/bold green] ({w}x{h}, {n / fps:.1f} s)")
        if not self.keep_frames:
            removed = remove_frames(out, channels)
            CONSOLE.print(f"{removed} frames deleted; use --keep-frames to keep them (--compose-only)")


def video_name(channels: Sequence[str], layout: str) -> str:
    """File name of the video."""
    return "video_" + "_".join(channels) + (f"_{layout}" if len(channels) > 1 else "") + ".mp4"


def remove_frames(out: Path, channels: Sequence[str]) -> int:
    """Deletes frames/<channel>/ of the video channels (and frames/ when empty); returns the number of frames."""
    n = 0
    for c in channels:
        d = out / "frames" / c
        if d.is_dir():
            n += sum(1 for _ in d.glob("*.png"))
            shutil.rmtree(d)
    frames = out / "frames"
    if frames.is_dir() and not any(frames.iterdir()):
        frames.rmdir()
    return n


def entrypoint() -> None:
    """Entry point of ``ns-render-video``."""
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(RenderVideo).main()


if __name__ == "__main__":
    entrypoint()
