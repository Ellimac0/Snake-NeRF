"""
Copyright (c) 2024 Camille Billouard, CNES.

Order of the tile segments of every ray (``get_sample_seg_order`` CUDA kernel).
"""

from typing import Tuple

import torch
from torch import Tensor

from . import cuda as _C


@torch.no_grad()
def get_sample_seg_order(
    ray_aoi: Tensor,
    raybundles_nears: Tensor,
    raybundles_fars: Tensor,
    aois_to_forward: Tensor,
    num_rays_batch,
    max_aoi_per_ray,
) -> Tuple[Tensor, int]:
    """Sorts the tiles crossed by every ray by entry distance.

    Args:
        ray_aoi: (num_rays, num_tiles) int, tile id where the ray crosses the tile, -1 otherwise.
        raybundles_nears: (num_rays, num_tiles) entry distances in every tile.
        raybundles_fars: (num_rays, num_tiles) exit distances in every tile.
        aois_to_forward: (num_tiles,) ids of the tiles, in the column order of the other inputs.
        num_rays_batch: number of rays.
        max_aoi_per_ray: number of output columns (number of tiles).

    Returns:
        (num_rays, max_aoi_per_ray) tile ids sorted by entry distance, padded with -1, and the
        number of rays that cross no tile.
    """
    sample_seg_order, nb_empty = _C.get_sample_seg_order(
        ray_aoi.contiguous(),
        aois_to_forward.contiguous(),
        raybundles_nears.to(torch.float64).contiguous(),
        raybundles_fars.to(torch.float64).contiguous(),
        num_rays_batch,
        max_aoi_per_ray,
    )
    return sample_seg_order, nb_empty
