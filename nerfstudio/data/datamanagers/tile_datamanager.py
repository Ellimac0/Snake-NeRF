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

"""Data manager of the sliding window: images of the window tiles, ray batches, evaluation image.

For the current window, every training image is cropped to the pixel window that sees each tile
of the window (windows given by the dataparser). All the crops are loaded once and cached; every
training step samples the same number of random pixels in each crop and generates their RPC rays.
When the window slides, the crops of the new window are loaded.
"""

from __future__ import annotations

import concurrent.futures
import gc
import math
import multiprocessing
import random
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Type, Union

import numpy as np
import rasterio
import torch
from rich.progress import track
from torch import Tensor

from nerfstudio.cameras.cameras import SatelliteCameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.dataparsers.satellite_dataparser import SatelliteDataParserConfig
from nerfstudio.utils import profiling
from nerfstudio.utils.rich_utils import CONSOLE

# Percentiles (2 %, 98 %) of every image, computed once per process on a decimated read: the same
# radiance gets the same 8-bit value in all the crops of an image.
_STRETCH_CACHE: Dict[str, Tuple[float, float]] = {}


def image_stretch_bounds(image_filename, decim: int = 16) -> Tuple[float, float]:
    """2 % and 98 % percentiles of the non-zero values of an image (read at 1 / decim)."""
    key = str(image_filename)
    if key not in _STRETCH_CACHE:
        with rasterio.open(image_filename) as src:
            sub = src.read([1, 2, 3], out_shape=(3, max(1, src.height // decim), max(1, src.width // decim)))
        values = sub[sub > 0]
        if values.size == 0:
            values = sub.ravel()
        p02, p98 = np.percentile(values, [2, 98])
        _STRETCH_CACHE[key] = (float(p02), float(max(p98, p02 + 1.0)))
    return _STRETCH_CACHE[key]


class TileImageDataset:
    """Crops of the images of a split, one per (image, tile window) pair.

    Args:
        dataparser_outputs: outputs of the dataparser for the split and the current window.
    """

    def __init__(self, dataparser_outputs: DataparserOutputs):
        self.dataparser_outputs = dataparser_outputs
        self.cameras: SatelliteCameras = dataparser_outputs.cameras
        self.metadata = dataparser_outputs.metadata
        self.scene_box = dataparser_outputs.scene_box

    def __len__(self) -> int:
        return len(self.dataparser_outputs.image_filenames)

    @property
    def image_filenames(self):
        """Image files, in the order of the cameras."""
        return self.dataparser_outputs.image_filenames

    def read_crop(self, image_idx: int, window_idx: int) -> np.ndarray:
        """(h, w, 3) uint8 crop of an image. Images with values above 255 (more than 8 bits) are
        linearly stretched between the 2 % and 98 % percentiles of the whole image."""
        col, row, width, height = self.metadata["image_windows"][image_idx]["windows"][window_idx]
        filename = self.image_filenames[image_idx]
        with rasterio.open(filename) as src:
            crop = src.read([1, 2, 3], window=rasterio.windows.Window(col, row, width, height), boundless=False)
        image = np.moveaxis(crop, 0, 2)
        if np.max(crop) > 255:
            p02, p98 = image_stretch_bounds(filename)
            image = np.clip((np.clip(image, p02, p98) - p02) / (p98 - p02) * 255, 0, 255)
        return image.astype(np.uint8)

    def __getitem__(self, item: Tuple[int, int]) -> Dict:
        """Crop of image ``item[0]`` for the tile window ``item[1]``, as a float32 tensor in [0, 1]."""
        image_idx, window_idx = item
        image = torch.from_numpy(self.read_crop(image_idx, window_idx).astype("float32") / 255.0)
        return {"image_idx": image_idx, "window_idx": window_idx, "image": image}


def divide_rays_per_image(num_rays_per_batch: int, num_images: int) -> List[int]:
    """Splits a batch of rays between images, every share even and the total preserved."""
    num_rays_per_image = num_rays_per_batch / num_images
    residual = num_rays_per_image % 2
    under = int(num_rays_per_image - residual)
    num_images_under = math.ceil(num_images * (1 - residual / 2))
    shares = num_images_under * [under] + (num_images - num_images_under) * [under + 2]
    shares[-1] += num_rays_per_batch - sum(shares)
    return shares


def sample_pixels(crops: Dict, num_rays_per_batch: int) -> Dict[str, Tensor]:
    """Samples random pixels, the same number in every cached crop.

    Returns:
        {"image": (N, 3) colours, "indices": (N, 4) image index, window index, row, col}.
    """
    num_crops = len(crops["image"])
    num_rays_per_batch -= num_rays_per_batch % 2
    all_indices, all_colors = [], []
    for i, num_rays in enumerate(divide_rays_per_image(num_rays_per_batch, num_crops)):
        image = crops["image"][i]
        height, width, _ = image.shape
        # Three random columns: the first one is overwritten by the window index.
        indices = (
            torch.rand((num_rays, 3), device=image.device) * torch.tensor([1, height, width], device=image.device)
        ).long()
        indices[:, 0] = crops["window_idx"][i]
        image_column = torch.full_like(indices[:, :1], int(crops["image_idx"][i]))
        indices = torch.cat((image_column, indices), -1)
        all_indices.append(indices)
        all_colors.append(image[indices[:, 2], indices[:, 3]])
    return {"image": torch.cat(all_colors, dim=0), "indices": torch.cat(all_indices, dim=0)}


@dataclass
class TileDataManagerConfig(InstantiateConfig):
    """Data manager configuration."""

    _target: Type = field(default_factory=lambda: TileDataManager)
    """Target class to instantiate."""
    dataparser: SatelliteDataParserConfig = field(default_factory=SatelliteDataParserConfig)
    """Dataparser configuration."""
    train_num_rays_per_batch: int = 4096
    """Rays per training batch, split evenly between the cached crops."""
    load_train_images: bool = True
    """False: the training crops are not loaded (evaluation, videos). The training cameras are still
    built, the number of images sizes the appearance embeddings."""
    profile_timing: bool = False
    """Measures the time and memory of the pixel sampling and of the ray generation."""


class TileDataManager:
    """Training crops and ray batches of the current window, and the evaluation image.

    Args:
        config: data manager configuration.
        device: device of the rays.
        test_mode: "val" or "test", split of the evaluation image.
        window_tiles: tiles of the first window.
    """

    config: TileDataManagerConfig

    def __init__(
        self,
        config: TileDataManagerConfig,
        device: Union[torch.device, str] = "cpu",
        test_mode: Literal["test", "val"] = "val",
        window_tiles: Sequence[int] = (0,),
    ):
        self.config = config
        self.device = device
        self.eval_split = "test" if test_mode == "test" else "val"
        self.window_tiles = list(window_tiles)
        self.dataparser = config.dataparser.setup()
        self.train_count = 0
        self.timings: Dict[str, Optional[profiling.ProfileResult]] = {"p_pixel_sampler": None, "p_ray_generator": None}
        self.load_window(self.window_tiles)

    @property
    def train_dataparser_outputs(self) -> DataparserOutputs:
        """Dataparser outputs of the training split for the current window."""
        return self.train_dataset.dataparser_outputs

    def load_window(self, window_tiles: Sequence[int]) -> None:
        """Builds the datasets of a window and caches its training crops."""
        self.window_tiles = list(window_tiles)
        self.release()
        self.train_dataset = TileImageDataset(
            self.dataparser.get_dataparser_outputs(split="train", window_tiles=self.window_tiles)
        )
        self.eval_dataset = TileImageDataset(
            self.dataparser.get_dataparser_outputs(split=self.eval_split, window_tiles=self.window_tiles)
        )
        self.train_cameras = self.train_dataset.cameras.to(self.device)
        self.eval_cameras = self.eval_dataset.cameras.to(self.device)
        self.cached_crops = self._load_crops() if self.config.load_train_images else None

    def release(self) -> None:
        """Frees the cached crops and the datasets of the previous window."""
        for name in ("cached_crops", "train_dataset", "eval_dataset", "train_cameras", "eval_cameras"):
            self.__dict__.pop(name, None)
        gc.collect()
        torch.cuda.empty_cache()

    def _load_crops(self) -> Dict:
        """Loads the crops of every training image for every window tile, in a random order.

        Returns:
            {"image": list of (h, w, 3) CPU tensors, "image_idx": (n,), "window_idx": (n,)}.
        """
        CONSOLE.print(f"Caching {len(self.train_dataset)} images x {len(self.window_tiles)} tile windows.")
        image_order = random.sample(range(len(self.train_dataset)), k=len(self.train_dataset))
        window_order = random.sample(range(len(self.window_tiles)), k=len(self.window_tiles))
        num_threads = max(1, min(16, multiprocessing.cpu_count() - 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(self.train_dataset.__getitem__, (image_idx, window_idx))
                for window_idx in window_order
                for image_idx in image_order
            ]
            crops = [f.result() for f in track(futures, description="Loading data batch", transient=True)]
        # The images stay on the CPU (different sizes); the pixels are sampled there.
        return {
            "image": [c["image"] for c in crops],
            "image_idx": torch.tensor([c["image_idx"] for c in crops]).to(self.device),
            "window_idx": torch.tensor([c["window_idx"] for c in crops]).to(self.device),
        }

    def next_train(self, step: int) -> Tuple[RayBundle, Dict]:
        """Rays and ground-truth colours of a random training batch."""
        if self.cached_crops is None:
            raise RuntimeError("the training images were not loaded (load_train_images=False)")
        self.train_count += 1
        profile = self.config.profile_timing
        with profiling.profile_block("step_pixel_sampler", enabled=profile) as p_pixel:
            batch = sample_pixels(self.cached_crops, self.config.train_num_rays_per_batch)
        with profiling.profile_block("step_ray_generator", enabled=profile) as p_rays:
            indices = batch["indices"]
            ray_bundle = self.train_cameras.generate_rays(
                camera_indices=indices[:, 0:1],
                coords=torch.stack([indices[:, 2], indices[:, 3]], dim=-1).to(torch.float32),
                window_indices=indices[:, 1],
            )
        self.timings = {"p_pixel_sampler": p_pixel.result, "p_ray_generator": p_rays.result}
        return ray_bundle, batch

    def next_eval_image(self, step: int) -> Tuple[SatelliteCameras, Dict]:
        """Camera of the evaluation image and its crop for the first window tile."""
        return self.eval_cameras[0:1], self.eval_dataset[(0, 0)]

    def get_train_rays_per_batch(self) -> int:
        """Rays per training batch."""
        return self.config.train_num_rays_per_batch
