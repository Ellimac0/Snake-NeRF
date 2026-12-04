<h1 align="center">Tile and Slide: Snake-NeRF</h1>
 
<p align="center">
  <b>A New Framework for Scaling NeRF from Local to Global 3D Earth Observation</b><br>
  Camille Billouard, Dawa Derksen, Alexandre Constantin, Bruno Vallet<br>
  ICCV 2025 Workshops (3D-VAST)
</p>
 
<p align="center">
  <a href="https://openaccess.thecvf.com/content/ICCV2025W/3D-VAST/papers/Billouard_Tile_and_Slide__A_New_Framework_for_Scaling_NeRF_ICCVW_2025_paper.pdf"><img alt="ICCVW 2025" src="https://img.shields.io/badge/ICCV_Workshops-2025-1f6feb.svg"></a>
  <a href="https://arxiv.org/abs/2507.01631"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2507.01631-b31b1b.svg"></a>
  <a href="INSTALL.md"><img alt="Install" src="https://img.shields.io/badge/docs-INSTALL.md-2ea44f.svg"></a>
  <a href="USAGE.md"><img alt="Usage" src="https://img.shields.io/badge/docs-USAGE.md-2ea44f.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
</p>
 
<p align="center">
  <a href="https://openaccess.thecvf.com/content/ICCV2025W/3D-VAST/papers/Billouard_Tile_and_Slide__A_New_Framework_for_Scaling_NeRF_ICCVW_2025_paper.pdf"><b>Paper</b></a> ·
  <a href="https://arxiv.org/abs/2507.01631"><b>arXiv</b></a> ·
  <a href="INSTALL.md"><b>Installation</b></a> ·
  <a href="USAGE.md"><b>Usage</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>


---

This repository is the official implementation of **Snake-NeRF**, an out-of-core method that trains
a Neural Radiance Field on large satellite scenes on a single GPU. The area of interest is split
into non-overlapping 3D tiles, each with its own small NeRF. A 2 × 2 window of tiles slides over the
grid: only the tiles of the window and the image crops that see them are kept in memory, and the
time grows linearly with the area.

## How it works

```
  3 x 3 grid (tile id = column * rows + row)        Windows, in training order
                                                    (boustrophedon, "snake")
        +---+---+---+
  north | 2 | 5 | 8 |                               0: [0 1 3 4]  south-west
        +---+---+---+                               1: [1 2 4 5]  north-west
        | 1 | 4 | 7 |                               2: [4 5 7 8]  north-east
        +---+---+---+                               3: [3 4 6 7]  south-east
  south | 0 | 3 | 6 |
        +---+---+---+                               Two consecutive windows share two tiles:
         west    east                               only the other two are swapped on disk.
```

* **Tiles.** Every tile is a hash-grid NeRF (density only) bounded by an axis-aligned box: the
  footprint of the tile and the altitude range of the scene. A single color field, with one
  appearance embedding per image, is shared by all the tiles.
* **Sliding window.** The window trains for a fixed number of steps, then slides: the tiles that
  leave are written to disk, the tiles that enter are created or reloaded, and the image crops of
  the new window are loaded. Each tile gets its own optimizer and learning-rate schedule.
* **Segmented sampler.** A ray is intersected with the box of every tile of the window. Each tile
  samples and evaluates its own segment, the samples of all the segments are put back in order
  along the ray, and the ray is rendered once with the usual volume rendering. Rays that cross a
  tile which is not in memory are discarded, so a tile is never supervised by pixels that depend
  on an absent neighbour.
* **RPC cameras.** Rays are generated from the RPC models of the images by a CUDA kernel (inverse
  localization at two altitudes, UTM conversion), in a local normalized UTM frame.

```mermaid
flowchart LR
    A[Pixel batch<br/>from the crops of the window] --> B[RPC rays<br/>CUDA kernel]
    B --> C[Ray / tile box<br/>intersections]
    C --> D1[Tile 1: sample<br/>+ density]
    C --> D2[Tile 2: sample<br/>+ density]
    C --> D3[Tile 3, 4 ...]
    D1 --> E[Samples put back<br/>in ray order]
    D2 --> E
    D3 --> E
    E --> F[Shared color field]
    F --> G[One volume<br/>rendering per ray]
    G --> H[RGB + distortion loss]
```

## Quick start

Installation (pixi environment, CUDA kernels, data preparation) is described step by step in
**[INSTALL.md](INSTALL.md)**. Training, evaluation, virtual cameras and videos are described in
**[USAGE.md](USAGE.md)**.

```bash
pixi run --tls-root-certs system build                  # environment + tiny-cuda-nn + nerfacc kernels
pixi run python scripts/prepare_dfc.py                  # DFC2019 JAX_214 full-size inputs
pixi run verify                                         # environment and data checks

pixi run ns-train scalesat_dfc_jax214_reco2 --run-name reco2_v1
pixi run ns-eval --load-config outputs/unnamed/scalesat_dfc_jax214_reco2/reco2_v1/config.yml
pixi run ns-render-video --load-config outputs/unnamed/scalesat_dfc_jax214_reco2/reco2_v1/config.yml --tile 4
```

| method | description |
| --- | --- |
| `scalesat_dfc_jax214` | reference settings, 3000 steps per window |
| `scalesat_dfc_jax214_reco` | finer hash grid and occupancy grid, lighter distortion loss, 2000 steps per window |
| `scalesat_dfc_jax214_reco2` | `reco` with a 0.3 m marching step, a jitter shared by the tiles, a per-tile distortion ramp and a per-tile plateau learning rate (**recommended**) |

## Repository layout

```
nerfstudio/
├── configs/method_configs.py        the three methods (ns-train <method>)
├── data/
│   ├── dataparsers/satellite_dataparser.py   RPC cameras, area of interest, tile grid
│   └── datamanagers/tile_datamanager.py      image crops of the window, pixel batches
├── pipelines/
│   ├── grid_manager.py              window schedule (snake order) and slides
│   └── pipeline.py                  datamanager + model + grid manager
├── models/snake_nerf.py             tiles, segmented sampler, rendering, losses, evaluation
├── fields/                          tile density field, shared color field
├── model_components/                samplers, tile sample merging, renderers, losses
├── engine/                          trainer (slides, checkpoints, resume), optimizers, schedulers
├── scripts/                         ns-train, ns-eval, ns-render-video
└── utils/                           satellite geometry, virtual cameras, video paths, logs
_nerfacc/                            nerfacc 0.5.3 with the Snake-NeRF CUDA kernels
scripts/                             check_env.py (environment check), prepare_dfc.py (data)
```

## Citation

If you use this code, please cite:

```bibtex
@INPROCEEDINGS{11375190,
  author={Billouard, Camille and Derksen, Dawa and Constantin, Alexandre and Vallet, Bruno},
  booktitle={2025 IEEE/CVF International Conference on Computer Vision Workshops (ICCVW)}, 
  title={Tile and Slide : A New Framework for Scaling NeRF from Local to Global 3D Earth Observation}, 
  year={2025},
  volume={},
  number={},
  pages={3778-3788},
  keywords={Training;Earth;Image segmentation;Three-dimensional displays;Scalability;Image edge detection;Graphics processing units;Neural radiance field;Satellite images;Time complexity;Neural Radiance Field;NeRF;Earth-Observation;Saling;3D;Novel View Synthesis;Satellite imagery;Tiling},
  doi={10.1109/ICCVW69036.2025.00394}}

```

## Acknowledgements

This code is built on two open-source projects, reduced and modified for satellite imagery:

* **[nerfstudio](https://github.com/nerfstudio-project/nerfstudio)** (Apache 2.0): configuration
  system, trainer, fields and rendering components. Only the parts used by Snake-NeRF are kept.
* **[nerfacc](https://github.com/nerfstudio-project/nerfacc)** (MIT): occupancy grids and volume
  rendering, extended here with three CUDA kernels (RPC rays, merge of the tile samples, order of
  the tiles along a ray).

The experiments use the data of the **2019 IEEE GRSS Data Fusion Contest** (DFC2019, Track 3),
organized by the IEEE GRSS Image Analysis and Data Fusion Technical Committee, in the version
released with [Sat-NeRF](https://github.com/centreborelli/satnerf) (bundle-adjusted RPCs).

```bibtex
@inproceedings{nerfstudio,
  title     = {Nerfstudio: A Modular Framework for Neural Radiance Field Development},
  author    = {Tancik, Matthew and Weber, Ethan and Ng, Evonne and Li, Ruilong and Yi, Brent and
               Kerr, Justin and Wang, Terrance and Kristoffersen, Alexander and Austin, Jake and
               Salahi, Kamyar and Ahuja, Abhik and McAllister, David and Kanazawa, Angjoo},
  booktitle = {ACM SIGGRAPH 2023 Conference Proceedings},
  year      = {2023}
}

@article{li2023nerfacc,
  title   = {NerfAcc: Efficient Sampling Accelerates NeRFs},
  author  = {Li, Ruilong and Gao, Hang and Tancik, Matthew and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2305.04966},
  year    = {2023}
}

@article{lesaux2019dfc,
  title   = {2019 Data Fusion Contest [Technical Committees]},
  author  = {Le Saux, Bertrand and Yokoya, Naoto and H{\"a}nsch, Ronny and Brown, Myron and Hager, Greg},
  journal = {IEEE Geoscience and Remote Sensing Magazine},
  volume  = {7},
  number  = {1},
  pages   = {103--105},
  year    = {2019}
}
```
