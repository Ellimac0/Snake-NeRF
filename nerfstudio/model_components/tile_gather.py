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

"""Merging of the per-tile samples of a ray into one ordered list of samples.

Each tile samples and evaluates its own segment of a ray. Before volume rendering, the samples of
all the tiles crossed by a ray must be laid out contiguously and in increasing distance along the
ray. This module computes, for every ray, where the samples of each of its segments start in the
concatenated per-tile buffers, then calls the ``gather_all_aois_outputs`` CUDA kernel of the
bundled nerfacc, which copies the samples (and back-propagates through the copy).
"""

from typing import Dict, List

import nerfacc
import torch
from torch import Tensor

from nerfstudio.field_components.field_heads import FieldHeadNames


def tile_samples_record(packed_info: Tensor, ray_samples, field_outputs: Dict) -> Dict:
    """What the gather needs to know about the samples of one tile.

    Args:
        packed_info: (n_rays_of_tile, 2) start index and number of samples of each ray.
        ray_samples: samples of the tile (their frustum starts and ends are gathered).
        field_outputs: field outputs of the samples (density and, unless density only, rgb).
    """
    return {
        "packed_info": packed_info,
        "field_outputs": field_outputs,
        "starts": ray_samples.frustums.starts,
        "ends": ray_samples.frustums.ends,
    }


def _gather_offsets(
    segment_order: Tensor,
    window_tiles: Tensor,
    valid: Tensor,
    tile_starts: Tensor,
    tile_counts: Tensor,
    tile_sample_end: Tensor,
    tile_ray_end: Tensor,
    num_rays: int,
    num_tiles: int,
    device,
):
    """For every (ray, segment slot), offset of the segment in the concatenated buffers and length.

    Args:
        segment_order: (num_rays, num_tiles) tile ids sorted by entry distance, -1 when unused.
        window_tiles: (num_tiles,) tile ids, in the order of the columns of ``valid``.
        valid: (num_rays, num_tiles) 1 where the ray is processed by the tile.
        tile_starts: concatenated packed_info[:, 0] of all the tiles.
        tile_counts: concatenated packed_info[:, 1] of all the tiles.
        tile_sample_end: (num_tiles,) cumulative number of samples per tile.
        tile_ray_end: (num_tiles,) cumulative number of processed rays per tile.

    Returns:
        src_starts, src_counts: (num_rays, num_tiles) int32, zero for empty slots.
    """
    src_starts = torch.zeros((num_rays, num_tiles), device=device, dtype=torch.int32)
    src_counts = torch.zeros((num_rays, num_tiles), device=device, dtype=torch.int32)

    # Exclusive cumulative sums: where each tile starts in the concatenated buffers.
    sample_base = torch.zeros(num_tiles, device=device, dtype=torch.int64)
    ray_base = torch.zeros(num_tiles, device=device, dtype=torch.int64)
    if num_tiles > 1:
        sample_base[1:] = tile_sample_end[:-1]
        ray_base[1:] = tile_ray_end[:-1]

    # Rank of each ray among the rays processed by each tile.
    local_rank = torch.cumsum(valid.long(), dim=0) - 1

    for column in range(num_tiles):
        tile_id = window_tiles[column].item()
        mask = valid[:, column].bool()
        if not mask.any():
            continue
        rays = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        index = ray_base[column] + local_rank[rays, column]
        starts = sample_base[column] + tile_starts[index]

        # Slot of this tile in the ordered segment list of each ray.
        slots = (segment_order[rays] == tile_id).to(torch.int8).argmax(dim=1)
        src_starts[rays, slots] = starts.to(torch.int32)
        src_counts[rays, slots] = tile_counts[index].to(torch.int32)
    return src_starts, src_counts


def _concat(records: Dict[int, Dict], head) -> Tensor:
    """Concatenates one field output over all the tiles (in the order of the records)."""
    return torch.cat([records[tile]["field_outputs"][head] for tile in records], dim=0)


def gather_tile_samples(
    records: Dict[int, Dict],
    num_rays: int,
    segment_order: Tensor,
    packed_info: Tensor,
    valid_masks: Dict[int, Tensor],
    window_tiles: List[int],
    samples_per_tile: Tensor,
    rays_per_tile: Tensor,
    total_samples: int,
    device,
    density_only: bool = False,
) -> Dict[str, Tensor]:
    """Lays out the samples of all the tiles ray by ray, in increasing distance.

    Args:
        records: tile id -> :func:`tile_samples_record` (only tiles with at least one ray).
        num_rays: number of rays of the batch.
        segment_order: (num_rays, num_tiles) output of ``nerfacc.get_sample_seg_order``.
        packed_info: (num_rays, 2) layout of the merged samples (start, count per ray).
        valid_masks: tile id -> (num_rays,) rays processed by the tile, for every window tile.
        window_tiles: tiles of the window, in the order of ``valid_masks``.
        samples_per_tile, rays_per_tile: (num_tiles,) counts, zero for tiles without rays.
        total_samples: number of merged samples.
        density_only: skip the colours (geometry-only rendering).

    Returns:
        Dict with ``density``, ``starts``, ``ends``, ``ray_indices`` and, unless density only, ``rgb``.
    """
    valid = torch.cat([valid_masks[tile][..., None].long() for tile in valid_masks], dim=-1)
    starts = torch.cat([records[tile]["starts"] for tile in records], dim=0)
    ends = torch.cat([records[tile]["ends"] for tile in records], dim=0)
    tile_counts = torch.cat([records[tile]["packed_info"][:, 1] for tile in records], dim=0)
    tile_starts = torch.cat([records[tile]["packed_info"][:, 0] for tile in records], dim=0)
    window_tensor = torch.tensor(window_tiles, device=device)
    num_tiles = int(window_tensor.shape[0])

    # The offsets are computed once and shared by every gathered quantity.
    src_starts, src_counts = _gather_offsets(
        segment_order=segment_order,
        window_tiles=window_tensor,
        valid=valid,
        tile_starts=tile_starts,
        tile_counts=tile_counts,
        tile_sample_end=torch.cumsum(samples_per_tile, dim=0),
        tile_ray_end=torch.cumsum(rays_per_tile, dim=0),
        num_rays=num_rays,
        num_tiles=num_tiles,
        device=device,
    )
    dest_offsets = packed_info[:, 0].contiguous().to(torch.int64)

    def gather(values: Tensor):
        # Positional call: the pybind11 binding does not accept keyword arguments.
        """Merges one per-sample quantity of all the tiles."""
        return nerfacc.gather_all_aois_outputs_autograd(
            src_starts, src_counts, dest_offsets, starts, ends, total_samples, num_rays, num_tiles, values
        )

    density, merged_starts, merged_ends, ray_indices = gather(_concat(records, FieldHeadNames.DENSITY))
    merged = {"density": density, "starts": merged_starts, "ends": merged_ends, "ray_indices": ray_indices}
    if not density_only:
        merged["rgb"], _, _, _ = gather(_concat(records, FieldHeadNames.RGB))
    return merged
