# Using Snake-NeRF: train, evaluate, render videos

This file assumes that the environment is installed and verified (`pixi run verify` prints
`All checks passed.`) and that the DFC2019 data is in place. See [`INSTALL.md`](INSTALL.md) for
both (data layout in INSTALL.md §7).

---

## 1. Train

Run every command from the repository root, inside `tmux` or `screen` over ssh. Relative paths of
the configuration (`data/...`, `outputs/...`) are resolved from there.

### 1.1 Methods

All the methods train DFC2019 JAX_214 on full-size images with a 3 x 3 grid of tiles and a
2 x 2 sliding window (4 windows, boustrophedon order), from the bundle-adjusted RPCs of
`full_rpcs_ba`.

| method | steps per window | what changes |
| --- | --- | --- |
| `scalesat_dfc_jax214` | 3000 | reference settings: finest hash level 16384, occupancy grid 32³, distortion weight 1, per-tile plateau learning rate; time and memory profiling on |
| `scalesat_dfc_jax214_reco` | 2000 | finest hash level 2048, occupancy grid 128³, opacity threshold 1e-3, distortion weight 0.2, exponential decay of the tile learning rate |
| `scalesat_dfc_jax214_reco2` | 2000 | `reco` plus: 0.3 m marching step, a per-ray jitter shared by the tiles, the packed distortion loss whose ramp restarts with every new tile, rays that cross an outer side face of the grid discarded, per-tile plateau learning rate |

`scalesat_dfc_jax214_reco2` is the recommended one.

```bash
pixi run ns-train scalesat_dfc_jax214_reco2 --run-name reco2_v1
```

At setup, the dataparser computes the area of interest (ground seen by every image), cuts it into
the tile grid and bounds every tile in altitude by the altitude range of the jsons. The UTM
normalization of the scene is cached in `big_scene_utm.loc`, next to the jsons.

### 1.2 Run folder, relaunch, resume

The run folder is `outputs/<experiment_name>/<method_name>/<run-name>`, or a timestamp when
`--run-name` is not given. `ns-train` refuses to write into a folder that is not empty.

```bash
# New run from the configuration of a previous one: the YAML gives the defaults, the options override it.
pixi run ns-train scalesat_dfc_jax214_reco2 \
    --load-config outputs/unnamed/scalesat_dfc_jax214_reco2/reco2_v1/config.yml \
    --run-name reco2_v1_bis --pipeline.model.max-res 4096

# Resume a run where it stopped (e.g. after a 24 h GPU limit).
RUN=outputs/unnamed/scalesat_dfc_jax214_reco2/reco2_v1
STEP=$(ls $RUN/nerfstudio_models/color_field_step-*.ckpt | sed 's/.*step-0*\([0-9][0-9]*\)\.ckpt/\1/' | sort -n | tail -1)
pixi run ns-train scalesat_dfc_jax214_reco2 --load-config $RUN/config.yml --load-dir $RUN --load-step $STEP
```

Resume rules:

* `--load-dir` is the run folder itself (the one that contains `nerfstudio_models/`).
* `--load-step` must be the step of a `color_field_step-<step>.ckpt` written at a window slide
  (`k * steps_per_window - 1`). Use the latest one (the command above): the tile checkpoints on
  disk are those of the latest slide. Training restarts at the next window; the progress of the
  window that was running when the job stopped is lost.
* The run goes on in `--load-dir` (logs, checkpoints, images). `config.yml` and `params.json` of
  the first launch are kept; the resumption is appended to `params.json` (`resumes`) and to
  `run_info.json` (`history`), and its command to `run_command_resume_<timestamp>.txt`.
* The tile and color field optimizers, schedulers and the gradient scaler are restored.

With `--load-config` and without `--load-dir`, `--run-name` is mandatory. The `load_dir` /
`load_step` stored in the YAML are reset: a relaunch starts from scratch.

### 1.3 Options

Every option of a method is listed by `pixi run ns-train <method> --help`. Model options are
prefixed with `--pipeline.model.`.

**Evaluation during training.** The evaluation image is rendered two steps before every window
slide, over the tiles of the window.

| option | default | effect |
| --- | --- | --- |
| `--eval-image-render` | `True` | `False`: the evaluation image is not rendered during training; the training curves (`.npy` / `.png`) are still saved at every slide. Render it afterwards with `ns-eval` (§2). |
| `--pipeline.model.eval-ray-modes` | `rpc` | rays of the evaluation, one or more of `rpc nadir pinhole` (§2.2) |
| `--pipeline.model.eval-nadir-resolution-m` | `0.5` | nadir DSM grids, one per value (m), e.g. `10 5 1 0.5 0.3 0.1` |
| `--pipeline.model.eval-nadir-image-resolution-m` | (none) | nadir grids rendered with colours, e.g. `1 0.5` |
| `--pipeline.model.eval-nadir-supersample-m` | (none) | sub-ray spacing (m): every nadir pixel is the mean of `round(res / spacing)²` rays; none: one ray at the pixel centre |
| `--pipeline.model.eval-pinhole-off-nadir-deg` | `30 45` | off-nadir angles of the pinhole cameras |
| `--pipeline.model.eval-pinhole-azimuth-deg` | `0` | azimuth of the camera seen from the target, degrees from north, clockwise |
| `--pipeline.model.eval-pinhole-gsd-m` | (none) | ground pixel size at the target (m), one set of views per value |
| `--pipeline.model.eval-pinhole-width-px` | `1024` | pinhole image width when no pixel size is given |
| `--pipeline.model.eval-pinhole-distance-m` | `1500` | camera to target distance (m) |
| `--pipeline.model.eval-virtual-outputs` | (all) | outputs written by the pinhole views and the nadir image grids; `easts_norths_alts` is always written |
| `--pipeline.model.dsm-float64` | `True` | `easts_norths_alts` computed and written in float64 (in float32 a UTM northing is quantised to 0.5 m) |

**Logging and profiling.**

| option | default | effect |
| --- | --- | --- |
| `--profile-timing` | method dependent | time and memory of every training phase, written to `profile_<timestamp>.json` at every slide (otherwise nothing) |
| `--log-memory` | `True` | GPU memory and process RAM logged at every step |
| `--vis` | `wandb` | `wandb` or `tensorboard` |
| `--save-code-snapshot` | `True` | `False`: no `code_snapshot.tar.gz` |

Example, no rendering during training:

```bash
pixi run ns-train scalesat_dfc_jax214_reco2 --run-name reco2_noeval --eval-image-render False
```

Example, nadir DSMs at two resolutions and pinhole views at every evaluation:

```bash
pixi run ns-train scalesat_dfc_jax214_reco2 --run-name reco2_virtual \
    --pipeline.model.eval-ray-modes rpc nadir pinhole \
    --pipeline.model.eval-nadir-resolution-m 1 0.5 \
    --pipeline.model.eval-pinhole-off-nadir-deg 30 45 \
    --pipeline.model.eval-pinhole-gsd-m 0.5
```

### 1.4 Files written by a run

| file | content |
| --- | --- |
| `config.yml` | full configuration (YAML) |
| `params.json`, `params.txt` | every field of every configuration object, flattened (`pipeline.model.max_res = 2048`); parameters changed during the setup under `changed_during_setup`, resumptions under `resumes` |
| `run_command.txt`, `code_version.txt`, `code_snapshot.tar.gz` | command, working directory and relaunch command; library versions and git state; sources of the package |
| `run_info.json` | grid, UTM footprint and altitudes of every tile, window schedule, data paths |
| `logs/train_scalars.jsonl` | loss terms, PSNR, per-tile PSNR and ray fraction, every `steps_per_log` steps |
| `logs/eval_scalars.jsonl` | metrics of the evaluation images (also written by `ns-eval`) |
| `logs/windows.jsonl` | start, slides and end of the windows (step, tiles, time) |
| `psnr_train.*`, `gpu_memory.*`, `cpu_memory.*` | training curves (`.npy` and `.png`) |
| `profile_<timestamp>.json` | time and memory per phase (see `--profile-timing`) |
| `nerfstudio_models/` | `tile_<id>.ckpt` per tile (rewritten at the end of every window that contains it), `color_field_step-<step>.ckpt` at every slide and at the end |
| `nerfstudio_tifs/` | evaluation outputs (§2.2), with `eval_windows.json` (pixel window of every tile) |

Tile ids follow `tile_id = column * rows + row` (column 0 at the west, row 0 at the south).

---

## 2. Evaluate

### 2.1 Evaluate a finished run

```bash
pixi run ns-eval --load-config outputs/unnamed/scalesat_dfc_jax214_reco2/reco2_v1/config.yml
```

`ns-eval` replays the windows in the training order. Every window is rendered with the tile
checkpoints of the end of the run and with the color field saved at the end of that window. The
outputs go to `nerfstudio_tifs/Eval/`, the image metrics (PSNR) to `logs/eval_scalars.jsonl` of the
run (`"source": "ns-eval"`), in the same format as during training.

| option | default | effect |
| --- | --- | --- |
| `--eval-id` | that of the run | evaluation image: substring of the json name of the view, e.g. `JAX_214_006` |
| `--output-dir` | `Eval` | sub-folder of `nerfstudio_tifs/` |
| `--test-mode` | `val` | split of the evaluation image |
| `--eval-ray-modes` | that of the run | `rpc`, `nadir`, `pinhole`, one or more |
| `--nadir-resolution-m` | that of the run | nadir DSM grids (m) |
| `--nadir-image-resolution-m` | that of the run | nadir grids rendered with colours (m) |
| `--nadir-supersample-m` | that of the run | nadir sub-ray spacing (m) |
| `--pinhole-off-nadir-deg`, `--pinhole-azimuth-deg` | that of the run | pinhole angles |
| `--pinhole-gsd-m`, `--pinhole-width-px`, `--pinhole-distance-m` | that of the run | pinhole resolution and distance |

**Untrained tiles.** A tile without `tile_<id>.ckpt` was never trained (run stopped early). A
window that contains one is not rendered (a randomly initialised tile would also corrupt the rays
of its neighbours), nor a window whose color field checkpoint is missing. Both are printed in
yellow and listed in `Eval/eval_untrained_tiles.json`.

### 2.2 Evaluation rays

| mode | rays | written to |
| --- | --- | --- |
| `rpc` | RPC rays of the evaluation image (image resolution) | `output_*.tif` in the image geometry, PSNR against the image |
| `nadir` | vertical rays `(0, 0, -1)` on a regular UTM grid, one grid per resolution | `nadir_<res>m/output_easts_norths_alts.tif` (georeferenced UTM GeoTIFF, bands east, north, altitude); colour outputs too for `--nadir-image-resolution-m` |
| `pinhole` | perspective camera aimed at the tiles in memory | `pinhole/off<deg>_az<deg>[_gsd<m>m]/step<step>/` (`output_*.tif`, `rgb.png`, `view.json`) and `pinhole/views.jsonl` |

Examples:

```bash
# DSM only, at the LiDAR resolution and coarser
pixi run ns-eval --load-config outputs/.../config.yml --eval-ray-modes nadir --nadir-resolution-m 5 1 0.5

# image metrics + nadir DSM + nadir images at 1 m + pinhole views at 0.5 m
pixi run ns-eval --load-config outputs/.../config.yml --eval-ray-modes rpc nadir pinhole \
    --nadir-resolution-m 0.5 --nadir-image-resolution-m 1 \
    --pinhole-off-nadir-deg 30 45 --pinhole-azimuth-deg 0 180 --pinhole-gsd-m 0.5
```

Notes:

* The repository writes the surfaces (band 3 of `output_easts_norths_alts.tif` is the DSM); the
  comparison with the DFC2019 LiDAR (coregistration, MAE) is not part of it.
* The altitudes are in the datum of the json altitudes (geoid offset removed).
* Without `rpc` there is no reference image: no image metric and no `output_*.tif` in the image
  geometry.
* A nadir pixel is a point sample at its centre: a 10 m grid keeps one point every 10 m.
  `--nadir-supersample-m 0.5` makes every pixel the mean of its sub-rays (cost × (res / 0.5)²).
* Nadir DSM grids render the density only (no colour field); their altitude is the same as with
  a full render.
* The cost grows with the number of rays: a 500 m tile is 1 M rays at 0.5 m and 25 M at 0.1 m.
  The rendering is split into blocks of 4 M rays: memory stays bounded, time does not.
* Like the training rays, every tile segment is clipped below `ceil(alt_max + geoid offset)` and
  above `floor(alt_min + geoid offset)`: the part of a tile box above the highest roof is never
  trained, so it is never sampled.
* Pinhole views only cover the tiles in memory: pixels whose ray leaves the window through a side
  face are left empty, which removes a band of width roof height × tan(off-nadir) on the side
  opposite to the camera.

---

## 3. Videos

`ns-render-video` renders a pinhole video of a trained run: an orbit around a point that tilts
from nadir to oblique, a drone flight along waypoints, or a back-and-forth survey of a rectangle.

```bash
# orbit around tile 4, nadir -> 70 deg off-nadir, one turn, 30 s at 30 fps
pixi run ns-render-video --load-config outputs/.../config.yml \
    --pattern rotation --tile 4 --off-nadir-start 0 --off-nadir-end 70 \
    --channels rgb altitude --layout grid --size 1000 1000 --fps 30 --duration 30

# drone: three waypoints at 30 m/s, looking down
pixi run ns-render-video --load-config outputs/.../config.yml \
    --pattern waypoints --waypoints 30.3156,-81.6648 30.3164,-81.6636 30.3172,-81.6624 --speed 30 \
    --channels rgb --grid-in-memory 3

# survey of a rectangle (two corners, lat lon)
pixi run ns-render-video --load-config outputs/.../config.yml \
    --pattern snake --snake-area 30.3175 -81.6650 30.3153 -81.6622 --speed 40
```

| option | default | effect |
| --- | --- | --- |
| `--pattern` | `rotation` | `rotation`, `waypoints`, `snake` |
| `--center LAT LON` / `--tile` | | centre of the orbit (WGS84, converted to the UTM zone of the scene) or tile id |
| `--waypoints LAT,LON ...` | | drone path, at least two points |
| `--snake-area LAT1 LON1 LAT2 LON2` | | rectangle surveyed back and forth, passes spaced by the ground width of the view |
| `--speed` | `20` | ground speed (m/s) of `waypoints` / `snake`; duration = length / speed |
| `--altitude-m` | just above the tiles | camera height above the ground |
| `--channels` | `rgb` | one or more of `rgb`, `altitude`, `depth`, `accumulation` |
| `--layout` | `grid` | several channels: `grid` (mosaic), `cycle` (one channel every `--cycle-seconds`), `wipe` (curtain from one channel to the next every `--wipe-seconds`) |
| `--size W H`, `--fps`, `--duration` | `1000 1000`, `30`, `30` | view size, frame rate, orbit duration |
| `--off-nadir-start`, `--off-nadir-end` | `0`, `70` (orbit) / `0`, `0` (drone) | off-nadir angle at the start and at the end |
| `--azimuth-start`, `--turns` | `180`, `1` | orbit: azimuth of the camera seen from the target (180: north up at the start), number of turns |
| `--grid-in-memory N` | `3` | N x N tiles loaded around the target; follows the camera along a drone path |
| `--distance-m`, `--fov-deg`, `--view-extent-m` | auto | orbit: camera kept above the tile volume, the target tile fills the view at nadir; drone: 60 deg |
| `--color-field-step` | `auto` | color field: the one of the last window that contains the tile under the target (as `ns-eval`), `final`, or a step |
| `--preview` | off | 64 frames, 250 px wide, 8 fps, to check the path before the full render |
| `--keep-frames` | off | keeps `frames/` after encoding (needed by `--compose-only`) |
| `--compose-only` | off | assembles the video again from the kept frames (e.g. another `--layout`) without the model |

Output: `nerfstudio_tifs/Eval/videos/<pattern>_<hash>/` with `frames/<channel>/NNNNN.png`,
`state.json` (parameters, poses, colour scales) and `video_<channels>.mp4` (H.264, needs `ffmpeg`
or `imageio-ffmpeg`; without them the composed frames and the ffmpeg command are written). Running
the same command again resumes: frames already rendered are skipped. Once the video is written,
the frames are deleted (unless `--keep-frames`).

Notes:

* One forward pass gives every channel. Without `rgb`, the density-only path is used.
* Only the tiles in memory are rendered, and only the rays that see nothing outside them: a ray
  must leave the block through its bottom and enter it from above, or through a side face above
  the highest roof (`alt_max`) of the surrounding tiles. Other pixels get the background colour.
  At 70 deg off-nadir this empties a band on both sides of the view; a larger `--grid-in-memory`
  pushes it out, at the cost of more tiles per ray.
* Untrained tiles (no `tile_<id>.ckpt`) are not loaded; frames above them stay empty.
* Cost: frames × width × height rays, e.g. 900 M for 30 s at 1000 × 1000 and 30 fps. The time per
  frame and the remaining time are printed during the render.
* The altitude and depth colour scales are fixed for the whole video (2-98 percentiles of the
  first frame; `--alt-range` imposes one for the altitude).
