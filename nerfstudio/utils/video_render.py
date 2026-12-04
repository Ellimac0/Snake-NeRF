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

"""Frames of the evaluation videos: pinhole rays, colourized channels, layout (grid, cycle, wipe) and
ffmpeg encoding. Used by ``nerfstudio/scripts/render_video.py``.

One pass of the model gives every channel. The rays that do not leave the volume of the tiles in
memory through its bottom (what they see is outside the loaded block) are not rendered and take
the background colour, like the points rendered outside the footprint of the block. So are the rays
that enter the block through a side face below the highest roof of the surrounding tiles: those
absent tiles could have stopped them.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from nerfstudio.utils import virtual_cameras as vc

# Channel name -> model output and colourization.
CHANNELS: Dict[str, Dict[str, Any]] = {
    "rgb": {"key": "rgb", "kind": "rgb"},
    "altitude": {"key": "easts_norths_alts", "kind": "cmap", "band": 2, "cmap": "inferno", "range": None},
    "depth": {"key": "depth", "kind": "cmap", "cmap": "viridis", "range": None},
    "accumulation": {"key": "accumulation", "kind": "gray", "range": (0.0, 1.0)},
}
ALIASES = {"dsm": "altitude", "alt": "altitude", "easts_norths_alts": "altitude", "opacity": "accumulation"}


def resolve_channels(names: Sequence[str]) -> List[str]:
    """Canonical channel names, in order and without duplicates."""
    out = []
    for n in names:
        key = ALIASES.get(n.strip().lower(), n.strip().lower())
        if key not in CHANNELS:
            raise ValueError(f"unknown channel {n!r}; available: {', '.join(CHANNELS)}")
        if key not in out:
            out.append(key)
    if not out:
        raise ValueError("no channel requested")
    return out


def needs_colour(channels: Sequence[str]) -> bool:
    """False when no channel needs the colour field (density-only rendering)."""
    return "rgb" in channels


# --------------------------------------------------------------------------- rendering


def view_of(pose: Dict[str, Any], width: int, height: int, fx: float, footprint: Sequence[float]) -> Dict[str, Any]:
    """Pinhole view of a pose."""
    return {
        "width": int(width),
        "height": int(height),
        "fx": float(fx),
        "right": pose["right"],
        "up": pose["up"],
        "forward": pose["forward"],
        "camera_utm": pose["camera"],
        "footprint_utm": list(footprint),
    }


def side_entry_mask(
    o: torch.Tensor,
    d: torch.Tensor,
    center: np.ndarray,
    range_: np.ndarray,
    footprint: Sequence[float],
    z_occlusion: float,
) -> np.ndarray:
    """Rays that enter the footprint of the block above z_occlusion (m).

    Before entering the block, a ray crosses absent tiles: if a roof (or the ground) of those tiles
    can stop it, what it sees in the block is wrong. z_occlusion = highest roof around the block. A
    camera above the block enters through the top and is always kept.
    """
    org = o.double().numpy() * range_ + center
    dirs = d.double().numpy()
    x0, y0, x1, y1 = footprint
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.stack([(x0 - org[..., 0]) / dirs[..., 0], (x1 - org[..., 0]) / dirs[..., 0]], -1)
        ty = np.stack([(y0 - org[..., 1]) / dirs[..., 1], (y1 - org[..., 1]) / dirs[..., 1]], -1)
    inside_x = (org[..., 0] >= x0) & (org[..., 0] <= x1)
    inside_y = (org[..., 1] >= y0) & (org[..., 1] <= y1)
    tx_in = np.where(np.abs(dirs[..., 0]) < 1e-12, np.where(inside_x, -np.inf, np.inf), np.nanmin(tx, -1))
    tx_out = np.where(np.abs(dirs[..., 0]) < 1e-12, np.where(inside_x, np.inf, -np.inf), np.nanmax(tx, -1))
    ty_in = np.where(np.abs(dirs[..., 1]) < 1e-12, np.where(inside_y, -np.inf, np.inf), np.nanmin(ty, -1))
    ty_out = np.where(np.abs(dirs[..., 1]) < 1e-12, np.where(inside_y, np.inf, -np.inf), np.nanmax(ty, -1))
    t_in = np.maximum(np.maximum(tx_in, ty_in), 0.0)
    t_out = np.minimum(tx_out, ty_out)
    z_in = org[..., 2] + t_in * dirs[..., 2]
    return (t_in <= t_out) & (z_in >= z_occlusion - 1e-6)


@torch.no_grad()
def render_view(
    model: Any,
    pose: Dict[str, Any],
    width: int,
    height: int,
    fx: float,
    template: Dict[str, torch.Tensor],
    center: np.ndarray,
    range_: np.ndarray,
    footprint: Sequence[float],
    z_bottom: float,
    colour: bool = True,
    max_rays: int = 2**20,
    z_occlusion: Optional[float] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """(H, W, C) outputs of the model for a pose (NaN where not rendered) and mask of valid pixels.

    Rendered rays: those that leave the block through its bottom (normalized z_bottom) and enter it
    above z_occlusion (m, None: no test).
    """
    view = view_of(pose, width, height, fx, footprint)
    o, d, area = vc.pinhole_rays(view, center, range_)
    keep = vc.bottom_exit_mask(view, o, d, center, range_, z_bottom)
    if z_occlusion is not None:
        keep &= side_entry_mask(o, d, center, range_, footprint, z_occlusion)
    flat = np.nonzero(keep.reshape(-1))[0]
    o2, d2, a2 = o.reshape(-1, 3), d.reshape(-1, 3), area.reshape(-1, 1)
    full: Dict[str, np.ndarray] = {}
    for start in range(0, len(flat), max_rays):
        sel = torch.from_numpy(flat[start : start + max_rays])
        bundle = vc.make_bundle(o2[sel][:, None, :], d2[sel][:, None, :], a2[sel][:, None, :], template)
        with vc.geometry_only(model, enabled=not colour):
            out = model.get_outputs_for_camera_ray_bundle(bundle)
        for name, val in out.items():
            if not isinstance(val, torch.Tensor):
                continue
            arr = val.detach().cpu().numpy().reshape(len(sel), -1)
            if name not in full:
                dtype = np.float64 if arr.dtype == np.float64 else np.float32
                full[name] = np.full((height * width, arr.shape[1]), np.nan, dtype=dtype)
            full[name][sel.numpy()] = arr
    outputs = {k: v.reshape(height, width, -1) for k, v in full.items()}
    valid = keep.copy()
    if "accumulation" in outputs:
        valid &= np.nan_to_num(outputs["accumulation"][..., 0], nan=0.0) > 0
    else:
        valid &= False
    if vc.GEOMETRY_OUTPUT in outputs:
        p = outputs[vc.GEOMETRY_OUTPUT]
        x0, y0, x1, y1 = footprint
        with np.errstate(invalid="ignore"):
            valid &= (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1)
    return outputs, valid


@torch.no_grad()
def surface_z(
    model: Any,
    x: float,
    y: float,
    template: Dict[str, torch.Tensor],
    center: np.ndarray,
    range_: np.ndarray,
    z_top: float,
    geoid_offset: float,
    spacing: float = 1.0,
) -> Optional[float]:
    """Altitude (z of the rays) of the rendered surface at (x, y): median of 5 x 5 vertical
    density-only rays. None if nothing is rendered."""
    k = (np.arange(5) - 2) * spacing
    xx, yy = np.meshgrid(x + k, y + k)
    origins = np.stack(
        [
            (xx - center[0]) / range_[0],
            (yy - center[1]) / range_[1],
            np.full_like(xx, (z_top + 5.0 - center[2]) / range_[2]),
        ],
        -1,
    )
    dirs = np.zeros_like(origins)
    dirs[..., 2] = -1.0
    area = np.full(origins.shape[:2] + (1,), (spacing / range_[0]) ** 2)
    bundle = vc.make_bundle(
        torch.from_numpy(origins).float(), torch.from_numpy(dirs).float(), torch.from_numpy(area).float(), template
    )
    with vc.geometry_only(model):
        out = model.get_outputs_for_camera_ray_bundle(bundle)
    acc = out["accumulation"][..., 0].cpu().numpy()
    alt = out[vc.GEOMETRY_OUTPUT][..., 2].cpu().double().numpy()
    ok = acc > 0
    if not ok.any():
        return None
    return float(np.median(alt[ok]) + geoid_offset)


# --------------------------------------------------------------------------- colourization


def channel_values(name: str, outputs: Dict[str, np.ndarray]) -> np.ndarray:
    """(H, W, 3) or (H, W) values of a channel."""
    spec = CHANNELS[name]
    if spec["key"] not in outputs:
        raise KeyError(
            f"channel {name!r}: output {spec['key']!r} not rendered by the model "
            f"(available outputs: {', '.join(sorted(outputs))})"
        )
    arr = outputs[spec["key"]]
    if spec["kind"] == "rgb":
        return arr[..., :3]
    return arr[..., spec.get("band", 0)]


def auto_ranges(channels: Sequence[str], outputs: Dict[str, np.ndarray], valid: np.ndarray) -> Dict[str, List[float]]:
    """Fixed scale for the whole video: 2-98 percentiles of the first frame (channels without a
    fixed scale), otherwise the scale of the channel."""
    out = {}
    for name in channels:
        spec = CHANNELS[name]
        if spec["kind"] == "rgb":
            continue
        if spec.get("range") is not None:
            out[name] = list(spec["range"])
            continue
        v = channel_values(name, outputs)[valid]
        v = v[np.isfinite(v)]
        if v.size == 0:
            out[name] = [0.0, 1.0]
        else:
            lo, hi = np.percentile(v, [2, 98])
            out[name] = [float(lo), float(hi if hi > lo else lo + 1.0)]
    return out


def colorize(
    name: str,
    outputs: Dict[str, np.ndarray],
    valid: np.ndarray,
    ranges: Dict[str, Sequence[float]],
    background: Sequence[int] = (40, 40, 40),
) -> np.ndarray:
    """uint8 (H, W, 3) image of a channel; invalid pixels take the background colour."""
    spec = CHANNELS[name]
    vals = channel_values(name, outputs)
    if spec["kind"] == "rgb":
        img = np.clip(np.nan_to_num(vals, nan=0.0), 0.0, 1.0)
    else:
        lo, hi = ranges.get(name, (0.0, 1.0))
        t = np.clip((np.nan_to_num(vals, nan=lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        if spec["kind"] == "gray":
            img = np.repeat(t[..., None], 3, axis=-1)
        else:
            from matplotlib import colormaps

            img = colormaps[spec["cmap"]](t)[..., :3]
    img = (img * 255.0 + 0.5).astype(np.uint8)
    img[~valid] = np.asarray(background, dtype=np.uint8)
    return img


# --------------------------------------------------------------------------- layout


def grid_shape(n: int) -> Tuple[int, int]:
    """(columns, rows) of a mosaic of n views."""
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    return cols, rows


def output_size(layout: str, n: int, width: int, height: int) -> Tuple[int, int]:
    """Size of the video frames."""
    if layout == "grid" and n > 1:
        cols, rows = grid_shape(n)
        return cols * width, rows * height
    return width, height


def _font(size: int):
    """Default font at a given size."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_label(img: np.ndarray, text: str, right: bool = False) -> np.ndarray:
    """Writes a label in a top corner of an image."""
    from PIL import Image, ImageDraw

    h, w = img.shape[:2]
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = _font(max(12, h // 32))
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    pad = max(4, h // 120)
    x = w - tw - 3 * pad if right else pad
    draw.rectangle([x - pad, pad, x + tw + pad, 3 * pad + th], fill=(0, 0, 0))
    draw.text((x, pad - box[1] + pad), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)


def compose(
    images: Dict[str, np.ndarray],
    order: Sequence[str],
    layout: str,
    t: float,
    cycle_seconds: float = 3.0,
    wipe_seconds: float = 4.0,
    labels: bool = True,
    background: Sequence[int] = (40, 40, 40),
) -> np.ndarray:
    """Video frame at time t (s) from the image of every channel."""
    order = list(order)
    n = len(order)
    if n == 1:
        return images[order[0]]
    h, w = images[order[0]].shape[:2]
    if layout == "grid":
        cols, rows = grid_shape(n)
        canvas = np.empty((rows * h, cols * w, 3), dtype=np.uint8)
        canvas[:] = np.asarray(background, dtype=np.uint8)
        for i, c in enumerate(order):
            r, k = divmod(i, cols)
            canvas[r * h : (r + 1) * h, k * w : (k + 1) * w] = draw_label(images[c], c) if labels else images[c]
        return canvas
    if layout == "cycle":
        c = order[int(t // max(cycle_seconds, 1e-6)) % n]
        return draw_label(images[c], c) if labels else images[c]
    if layout == "wipe":
        period = max(wipe_seconds, 1e-6)
        k = int(t // period)
        phase = (t - k * period) / period
        a, b = order[k % n], order[(k + 1) % n]
        x = int(round(w * (0.5 + 0.5 * math.cos(math.pi * phase))))  # w -> 0: A is covered by B.
        frame = images[b].copy()
        frame[:, :x] = images[a][:, :x]
        if 0 < x < w:
            frame[:, max(0, x - 1) : min(w, x + 1)] = 255
        if labels:
            frame = draw_label(frame, a) if x > 0 else frame
            frame = draw_label(frame, b, right=True) if x < w else frame
        return frame
    raise ValueError(f"unknown layout {layout!r} (grid, cycle, wipe)")


# --------------------------------------------------------------------------- encoding


def find_ffmpeg() -> Optional[str]:
    """ffmpeg of imageio-ffmpeg, or the one in the PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


class VideoEncoder:
    """H.264 (yuv420p) through ffmpeg, RGB uint8 frames sent on its standard input."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        preset: str = "veryfast",
        exe: Optional[str] = None,
    ):
        exe = exe or find_ffmpeg()
        if exe is None:
            raise FileNotFoundError("ffmpeg not found (neither imageio-ffmpeg nor ffmpeg in the PATH)")
        self.size = (int(width), int(height))
        cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        """Sends one frame to ffmpeg."""
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            raise ValueError(f"frame {frame.shape[1]}x{frame.shape[0]} instead of {self.size[0]}x{self.size[1]}")
        self.proc.stdin.write(np.ascontiguousarray(frame[..., :3]).tobytes())

    def close(self) -> None:
        """Finishes the encoding."""
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed (code {self.proc.returncode})")


def ffmpeg_command(frames_glob: str, fps: float, out: Path, crf: int = 18, preset: str = "veryfast") -> str:
    """Command that encodes a folder of frames."""
    return (
        f"ffmpeg -y -framerate {fps:g} -i '{frames_glob}' -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' "
        f"-c:v libx264 -preset {preset} -crf {crf} -pix_fmt yuv420p '{out}'"
    )
