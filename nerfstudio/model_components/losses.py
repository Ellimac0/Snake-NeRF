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

"""Losses of the satellite model.

The photometric loss is a plain MSE. The distortion loss of mip-NeRF 360 regularises the weights
along each ray; it is computed here on "packed" samples (a variable number of samples per ray,
stored one ray after the other) with two implementations:

* :func:`padded_distortion_loss` pads the rays into a dense (rays, samples) layout and rebuilds the
  sample intervals as [start_k, start_{k+1}] (only the last sample keeps its own end).
* :func:`packed_distortion_loss` uses the true [start_k, end_k] interval of every sample and runs in
  O(N) memory. Both give the same value on contiguous samples.
"""

import torch
from torch import Tensor, nn

MSELoss = nn.MSELoss


def padded_distortion_loss(weights: Tensor, starts: Tensor, ends: Tensor, n_samples_per_ray: Tensor) -> Tensor:
    """Distortion loss on padded rays (dense O(rays x samples^2) formulation).

    Args:
        weights, starts, ends: (N, 1) rendering weights and bounds of the samples, sorted by ray.
        n_samples_per_ray: (R,) number of samples of each ray.

    Returns:
        Mean of the loss over the R rays.
    """
    weights = weights.squeeze(-1)
    starts = starts.squeeze(-1)
    ends = ends.squeeze(-1)
    n_samples_per_ray = n_samples_per_ray.squeeze(-1)

    ray_start = (torch.cumsum(n_samples_per_ray, dim=0) - n_samples_per_ray).to(device=weights.device)
    total = (ray_start[-1] + n_samples_per_ray[-1]).item() if len(n_samples_per_ray) > 0 else 0
    assert len(weights) == len(starts) == len(ends) == total, "inconsistent number of samples"

    max_samples = n_samples_per_ray.max()
    num_rays = len(n_samples_per_ray)
    padded_w = torch.zeros(num_rays, max_samples, device=weights.device)
    padded_t = torch.zeros(num_rays, max_samples + 1, device=weights.device)

    # Weights: one row per ray, zero padded.
    columns = torch.arange(max_samples, device=weights.device)[None, :]
    mask = columns < n_samples_per_ray[:, None]
    padded_w[mask] = weights[(ray_start[:, None] + columns)[mask]]

    # Interval bounds: the starts of the samples followed by the end of the last sample.
    columns_t = torch.arange(max_samples + 1, device=weights.device)[None, :]
    mask_starts = columns_t < n_samples_per_ray[:, None]
    padded_t[mask_starts] = starts[(ray_start[:, None] + columns_t)[mask_starts]]
    padded_t[columns_t == n_samples_per_ray[:, None]] = ends[ray_start + n_samples_per_ray - 1]

    # Inter-interval term: sum_ij w_i w_j |m_i - m_j|, with m the interval midpoints.
    midpoints = (padded_t[..., 1:] + padded_t[..., :-1]) / 2
    distances = torch.abs(midpoints[..., :, None] - midpoints[..., None, :])
    loss_inter = torch.sum(padded_w[..., :, None] * padded_w[..., None, :] * distances, dim=(-1, -2))
    # Intra-interval term: sum_i w_i^2 (t_{i+1} - t_i) / 3.
    loss_intra = torch.sum(padded_w**2 * (padded_t[..., 1:] - padded_t[..., :-1]), dim=-1) / 3
    return torch.mean(loss_inter + loss_intra)


def packed_distortion_loss(weights: Tensor, starts: Tensor, ends: Tensor, n_samples_per_ray: Tensor) -> Tensor:
    """Distortion loss on packed samples, in O(N) memory and time.

    Uses sum_ij w_i w_j |m_i - m_j| = 2 sum_i w_i (m_i W_i - WM_i), where W_i and WM_i are the
    exclusive cumulative sums of w and w * m along the ray (midpoints m are increasing).

    Args:
        weights, starts, ends: (N,) or (N, 1), samples sorted by ray then by distance.
        n_samples_per_ray: (R,) number of samples of each ray (zero allowed).

    Returns:
        Mean of the loss over the R rays (rays without samples count as zero).
    """
    weights = weights.reshape(-1)
    starts = starts.reshape(-1)
    ends = ends.reshape(-1)
    counts = n_samples_per_ray.reshape(-1).to(device=weights.device, dtype=torch.long)

    num_rays = counts.numel()
    if num_rays == 0 or weights.numel() == 0:
        return weights.sum() * 0.0
    assert int(counts.sum()) == weights.numel(), "inconsistent number of samples"

    device_type = "cuda" if weights.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        # float64: the cumulative sums run over all the rays, a float32 difference of two of them
        # would lose the small weights.
        w, s, e = weights.double(), starts.double(), ends.double()
        ray_ids = torch.repeat_interleave(torch.arange(num_rays, device=w.device), counts)
        first_of_sample = (torch.cumsum(counts, dim=0) - counts)[ray_ids]

        mid = 0.5 * (s + e)
        excl_w = torch.cumsum(w, dim=0) - w
        excl_wm = torch.cumsum(w * mid, dim=0) - w * mid
        w_before = excl_w - excl_w[first_of_sample]
        wm_before = excl_wm - excl_wm[first_of_sample]

        inter = 2.0 * w * (mid * w_before - wm_before)
        intra = (w * w) * (e - s) / 3.0
        loss = (inter + intra).sum() / num_rays
    return loss.to(weights.dtype)
