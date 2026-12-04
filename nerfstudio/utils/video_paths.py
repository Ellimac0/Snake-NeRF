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

"""Camera paths of the evaluation videos (``nerfstudio/scripts/render_video.py``).

Everything is in UTM metres: x = east, y = north, z = altitude in the datum of the rays (dataparser
altitude + geoid offset). A pose is a dict::

    camera  [x, y, z]      position
    forward [dx, dy, dz]   viewing axis (unit)
    right, up              image axes (unit): pixel u along right, v along -up
    target  [x, y, z]      point at the image centre

Three patterns:

* rotation: the camera orbits a point while looking at it, the off-nadir angle goes from a start
  angle to an end angle (0 = nadir). The top of the image points away from the camera, nadir
  included, so the first frames do not flip;
* waypoints: the camera follows a polyline at constant speed and altitude, tilted forward by the
  off-nadir angle (0 = looking down). Corners are rounded and the heading is smoothed so that the
  image does not spin at the waypoints;
* snake: back-and-forth sweep of a rectangle, same engine as waypoints.

No dependency on torch nor on the model: testable on its own.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import utm

Pose = Dict[str, List[float]]
Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------- helpers


def smoothstep(u: np.ndarray) -> np.ndarray:
    """0 -> 1 ramp with zero speed at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _unit(v: np.ndarray) -> np.ndarray:
    """Unit vector."""
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("null vector")
    return v / n


def frame_axes(forward: np.ndarray, up_hint: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (forward, right, up); up is the projection of up_hint on the image plane."""
    f = _unit(np.asarray(forward, dtype=float))
    right = np.cross(f, np.asarray(up_hint, dtype=float))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("up_hint is parallel to the viewing axis")
    right = _unit(right)
    up = np.cross(right, f)
    return f, right, up


def make_pose(camera: np.ndarray, forward: np.ndarray, up_hint: np.ndarray, target: np.ndarray) -> Pose:
    """Pose dict of a camera."""
    f, r, u = frame_axes(forward, up_hint)
    return {
        "camera": [float(v) for v in camera],
        "forward": f.tolist(),
        "right": r.tolist(),
        "up": u.tolist(),
        "target": [float(v) for v in target],
    }


def fx_from_fov(width: int, fov_deg: float) -> float:
    """Focal length (pixels) of a horizontal field of view."""
    return (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def ground_hit(camera: np.ndarray, forward: np.ndarray, z_ground: float) -> np.ndarray:
    """Intersection of the viewing axis with the plane z = z_ground (camera above it)."""
    camera, forward = np.asarray(camera, float), np.asarray(forward, float)
    if forward[2] >= -1e-6:
        return camera.copy()
    t = (z_ground - camera[2]) / forward[2]
    return camera + t * forward


# --------------------------------------------------------------------------- rotation


def rotation_path(
    target: Sequence[float],
    distance_m: float,
    off_start: float,
    off_end: float,
    azimuth_start: float,
    turns: float,
    n_frames: int,
    ease: bool = True,
) -> List[Pose]:
    """Orbit around target.

    Azimuth = position of the camera seen from the target, degrees from north, clockwise (180: the
    camera is south of the target, north is up in the image).
    """
    target = np.asarray(target, dtype=float)
    poses = []
    for i in range(n_frames):
        u = i / max(n_frames - 1, 1)
        w = smoothstep(u) if ease else u
        th = math.radians(off_start + (off_end - off_start) * w)
        ph = math.radians(azimuth_start + 360.0 * turns * u)
        to_cam = np.array([math.sin(th) * math.sin(ph), math.sin(th) * math.cos(ph), math.cos(th)])
        cam = target + distance_m * to_cam
        # Top of the image: away from the camera, defined by the azimuth even at nadir.
        hint = np.array([-math.sin(ph), -math.cos(ph), 0.0])
        pose = make_pose(cam, -to_cam, hint, target)
        pose.update(off_nadir_deg=math.degrees(th), azimuth_deg=(math.degrees(ph) % 360.0))
        poses.append(pose)
    return poses


def rotation_distance(
    target_z: float, z_top: float, off_max_deg: float, min_distance: float, margin: float = 30.0
) -> float:
    """Distance that keeps the camera above the tile volume for every off-nadir angle <= off_max."""
    off = math.radians(min(abs(off_max_deg), 85.0))
    need = (z_top + margin - target_z) / math.cos(off)
    return float(max(min_distance, need))


# --------------------------------------------------------------------------- polyline at constant speed


def _polyline_point(pts: np.ndarray, cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points at curvilinear abscissae s of a polyline."""
    s = np.clip(s, 0.0, cum[-1])
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(pts) - 2)
    seg = np.maximum(cum[idx + 1] - cum[idx], 1e-12)
    a = ((s - cum[idx]) / seg)[..., None]
    return pts[idx] * (1 - a) + pts[idx + 1] * a


def polyline_track(
    points_xy: Sequence[Sequence[float]],
    speed: float,
    fps: float,
    corner_radius: float = 40.0,
    heading_window_s: float = 2.0,
    n_frames: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Positions (n, 2) and unit headings (n, 2) along a polyline travelled at constant speed.

    Corners are rounded (moving average over +-corner_radius metres) and the heading is smoothed
    over heading_window_s seconds. Also returns the length (m). n_frames forces the number of
    frames (preview) while keeping the whole path.
    """
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) < 2:
        raise ValueError("at least two waypoints are needed")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("the waypoints coincide")
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    length = float(cum[-1])
    if speed <= 0:
        raise ValueError("the speed must be positive")
    n = n_frames or max(2, int(math.ceil(length / speed * fps)) + 1)
    s = np.linspace(0.0, length, n)

    def smooth_pos(sv: np.ndarray) -> np.ndarray:
        """Positions averaged over +-corner_radius (rounded corners)."""
        if corner_radius <= 0:
            return _polyline_point(pts, cum, sv)
        offs = np.linspace(-corner_radius, corner_radius, 33)
        acc = np.zeros(sv.shape + (2,))
        for o in offs:
            acc += _polyline_point(pts, cum, sv + o)
        return acc / len(offs)

    pos = smooth_pos(s)
    # The moving average is truncated at both ends: keep the true start and end points.
    pos[0], pos[-1] = pts[0], pts[-1]
    half = max(speed * heading_window_s / 2.0, 1.0)
    head = np.zeros_like(pos)
    for o in np.linspace(-half, half, 9):
        d = smooth_pos(s + o + 0.5) - smooth_pos(s + o - 0.5)
        nrm = np.linalg.norm(d, axis=1, keepdims=True)
        head += np.where(nrm > 1e-9, d / np.maximum(nrm, 1e-12), 0.0)
    nrm = np.linalg.norm(head, axis=1, keepdims=True)
    fallback = (pts[-1] - pts[0]) / max(np.linalg.norm(pts[-1] - pts[0]), 1e-9)
    head = np.where(nrm > 1e-9, head / np.maximum(nrm, 1e-12), fallback)
    return pos, head, length


def drone_path(
    points_xy: Sequence[Sequence[float]],
    z_camera: float,
    z_ground: float,
    speed: float,
    fps: float,
    off_start: float = 0.0,
    off_end: float = 0.0,
    up: str = "travel",
    corner_radius: float = 40.0,
    n_frames: Optional[int] = None,
) -> Tuple[List[Pose], float]:
    """Camera at constant altitude z_camera, tilted forward by the off-nadir angle (0 = down).

    up="travel": direction of travel at the top of the image; "north": north up (the camera then
    tilts towards north).
    """
    pos, head, length = polyline_track(points_xy, speed, fps, corner_radius, n_frames=n_frames)
    n = len(pos)
    poses = []
    for i in range(n):
        u = i / max(n - 1, 1)
        th = math.radians(off_start + (off_end - off_start) * smoothstep(u))
        h = np.array([head[i, 0], head[i, 1], 0.0]) if up == "travel" else np.array([0.0, 1.0, 0.0])
        fwd = math.cos(th) * -Z + math.sin(th) * h
        cam = np.array([pos[i, 0], pos[i, 1], z_camera])
        target = ground_hit(cam, fwd, z_ground)
        pose = make_pose(cam, fwd, h, target)
        pose.update(
            off_nadir_deg=math.degrees(th),
            azimuth_deg=(math.degrees(math.atan2(h[0], h[1])) % 360.0),
            distance_along_m=float(min(length, i * length / max(n - 1, 1))),
        )
        poses.append(pose)
    return poses, length


def snake_waypoints(xmin: float, ymin: float, xmax: float, ymax: float, spacing: float) -> List[Tuple[float, float]]:
    """East-west back-and-forth passes over a rectangle, spaced by spacing (m)."""
    if spacing <= 0:
        raise ValueError("the spacing must be positive")
    xmin, xmax = sorted((xmin, xmax))
    ymin, ymax = sorted((ymin, ymax))
    n = max(1, int(math.ceil((ymax - ymin) / spacing)))
    ys = np.linspace(ymin + spacing / 2, ymax - spacing / 2, n) if n > 1 else np.array([(ymin + ymax) / 2])
    pts: List[Tuple[float, float]] = []
    for k, y in enumerate(ys):
        a, b = (xmin, xmax) if k % 2 == 0 else (xmax, xmin)
        pts += [(a, float(y)), (b, float(y))]
    return pts


def ground_width(height_above_ground: float, fov_deg: float) -> float:
    """Ground width seen at nadir."""
    return 2.0 * height_above_ground * math.tan(math.radians(fov_deg) / 2.0)


# --------------------------------------------------------------------------- coordinates and tiles


def latlon_to_utm(
    lat: float, lon: float, zone_number: Optional[int] = None, zone_letter: Optional[str] = None
) -> Tuple[float, float]:
    """UTM (east, north), forced in the zone of the scene when it is given."""
    if zone_number is not None:
        e, n, _, _ = utm.from_latlon(
            lat, lon, force_zone_number=int(zone_number), force_zone_letter=zone_letter if zone_letter else None
        )
    else:
        e, n, _, _ = utm.from_latlon(lat, lon)
    return float(e), float(n)


def parse_latlon(text: str) -> Tuple[float, float]:
    """'30.3150,-81.6600' -> (30.3150, -81.6600)."""
    parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p]
    if len(parts) != 2:
        raise ValueError(f"expected 'lat,lon': {text!r}")
    lat, lon = float(parts[0]), float(parts[1])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"lat/lon out of range: {text!r}")
    return lat, lon


def tile_grid(tiles: Dict[int, object]) -> Tuple[Dict[int, Tuple[int, int]], List[float], List[float]]:
    """(tile -> (column, row), x edges, y edges) from the tile footprints (Tile.x0/y0/x1/y1)."""
    xs = sorted({round(t.x0, 3) for t in tiles.values()})
    ys = sorted({round(t.y0, 3) for t in tiles.values()})
    pos = {a: (xs.index(round(t.x0, 3)), ys.index(round(t.y0, 3))) for a, t in tiles.items()}
    return pos, xs, ys


def tile_at(tiles: Dict[int, object], x: float, y: float) -> Optional[int]:
    """Tile that contains (x, y), or None."""
    for a, t in tiles.items():
        if t.x0 <= x < t.x1 and t.y0 <= y < t.y1:
            return a
    return None


def block_tiles(tiles: Dict[int, object], x: float, y: float, n: int) -> List[int]:
    """The n x n tiles of the grid whose block centre is the closest to (x, y).

    Odd n: the block is centred on the tile that contains the point; even n: the point is in the
    central 2 x 2 tiles.
    """
    pos, xs, ys = tile_grid(tiles)
    ncol, nrow = len(xs), len(ys)
    by_pos = {v: k for k, v in pos.items()}
    sizes_x = [tiles[by_pos[(c, 0)]].x1 - tiles[by_pos[(c, 0)]].x0 for c in range(ncol) if (c, 0) in by_pos]
    sizes_y = [tiles[by_pos[(0, r)]].y1 - tiles[by_pos[(0, r)]].y0 for r in range(nrow) if (0, r) in by_pos]
    tw = float(np.median(sizes_x)) if sizes_x else 1.0
    th = float(np.median(sizes_y)) if sizes_y else 1.0
    n = int(max(1, n))

    def start(coord: float, origin: float, size: float, count: int) -> int:
        """First column / row of the block along an axis."""
        nn = min(n, count)
        # Centre of the block starting at k: origin + (k + nn / 2) * size.
        k = int(math.floor((coord - origin) / size - nn / 2.0 + 0.5))
        return int(np.clip(k, 0, count - nn))

    c0 = start(x, xs[0], tw, ncol)
    r0 = start(y, ys[0], th, nrow)
    out = []
    for c in range(c0, min(c0 + n, ncol)):
        for r in range(r0, min(r0 + n, nrow)):
            if (c, r) in by_pos:
                out.append(by_pos[(c, r)])
    return sorted(out)


def block_footprint(tiles: Dict[int, object], ids: Sequence[int]) -> List[float]:
    """UTM footprint [x0, y0, x1, y1] of a set of tiles."""
    return [
        min(tiles[a].x0 for a in ids),
        min(tiles[a].y0 for a in ids),
        max(tiles[a].x1 for a in ids),
        max(tiles[a].y1 for a in ids),
    ]
