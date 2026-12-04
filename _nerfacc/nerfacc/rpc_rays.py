"""
Copyright (c) 2024 Camille Billouard, CNES.

RPC rays normalized in a local UTM frame (``normalize_utm_rays_from_xyalt`` CUDA kernel).

For every pixel (col, row) of a camera, the kernel localizes the pixel at max_alt and at min_alt
with the inverse RPC model and converts both points to UTM. The ray origin is the max_alt point in
the normalized frame (UTM - utm_center) / utm_range; its direction is the unit vector towards the
min_alt point, in UTM metres. The RPC coefficients are given per camera
and loaded once per CUDA block in shared memory: the rays are sorted by camera and every camera
segment is padded to a multiple of the block size before the launch.
"""

from typing import Tuple

import torch
from torch import Tensor

from . import cuda as _C


def _as_f64_contig(t: Tensor) -> Tensor:
    """float64 contiguous tensor (no copy when it already is)."""
    if t.dtype != torch.float64:
        t = t.to(torch.float64)
    if not t.is_contiguous():
        t = t.contiguous()
    return t


def _flatten_f64_contig(t: Tensor) -> Tensor:
    """Flattened float64 contiguous tensor."""
    if t.dim() > 1:
        t = t.reshape(-1)
    return _as_f64_contig(t)


@torch.no_grad()
def normalize_utm_rays_from_xyalt(
    # RPC coefficients per camera: [n_cameras, 20].
    rpc_coefrow_num: Tensor,
    rpc_coefrow_den: Tensor,
    rpc_coefcol_num: Tensor,
    rpc_coefcol_den: Tensor,

    # Offsets and scales per camera: [n_cameras].
    row_offset: Tensor,
    col_offset: Tensor,
    lat_offset: Tensor,
    lon_offset: Tensor,
    alt_offset: Tensor,
    row_scale:  Tensor,
    col_scale:  Tensor,
    lat_scale:  Tensor,
    lon_scale:  Tensor,
    alt_scale:  Tensor,

    # UTM normalization of the scene: [3].
    utm_center: Tensor,
    utm_range:  Tensor,

    # Pixel of every ray: [n_rays] (n-d tensors are flattened).
    cols: Tensor,
    rows: Tensor,

    # Camera of every ray: [n_rays], int32 or int64.
    camera_ids: Tensor,

    min_alt: int = -100,
    max_alt: int = 9000,
) -> Tuple[Tensor, Tensor]:
    """Normalized UTM ray of every pixel (col, row).

    The RPC coefficients are indexed by camera (dimension 0); camera_ids[i] is the camera of ray i.
    min_alt / max_alt: altitudes (m) of the two localizations that define each ray.

    Returns:
        (origins, directions) in float32, shape [n_rays, 3] (or cols.shape + [3]).
    """
    return_shape = None
    if cols.dim() > 1:
        return_shape = (*cols.shape, 3)
        cols = cols.reshape(-1)
        rows = rows.reshape(-1)

    n_rays = cols.shape[0]

    rpc_rn = _as_f64_contig(rpc_coefrow_num.reshape(-1, 20))
    rpc_rd = _as_f64_contig(rpc_coefrow_den.reshape(-1, 20))
    rpc_cn = _as_f64_contig(rpc_coefcol_num.reshape(-1, 20))
    rpc_cd = _as_f64_contig(rpc_coefcol_den.reshape(-1, 20))

    row_o = _flatten_f64_contig(row_offset)
    col_o = _flatten_f64_contig(col_offset)
    lat_o = _flatten_f64_contig(lat_offset)
    lon_o = _flatten_f64_contig(lon_offset)
    alt_o = _flatten_f64_contig(alt_offset)
    row_s = _flatten_f64_contig(row_scale)
    col_s = _flatten_f64_contig(col_scale)
    lat_s = _flatten_f64_contig(lat_scale)
    lon_s = _flatten_f64_contig(lon_scale)
    alt_s = _flatten_f64_contig(alt_scale)

    utm_c = _as_f64_contig(utm_center)
    utm_r = _as_f64_contig(utm_range)

    cols_ = _as_f64_contig(cols)
    rows_ = _as_f64_contig(rows)

    cam_ids = camera_ids.reshape(-1)
    if cam_ids.dtype != torch.int32:
        cam_ids = cam_ids.to(torch.int32)
    if not cam_ids.is_contiguous():
        cam_ids = cam_ids.contiguous()

    # The kernel loads the RPC of the camera of thread 0 in shared memory and applies it to the
    # whole block. Sorting is not enough (a block could span two cameras): every camera segment is
    # padded to a multiple of THREADS by repeating its last ray, and the padding is removed after.
    THREADS = 128  # Must match THREADS in rpc_rays.cu.
    order     = cam_ids.argsort(stable=True)
    inv_order = order.argsort()
    cam_sorted = cam_ids[order]

    change = torch.ones_like(cam_sorted, dtype=torch.bool)
    change[1:] = cam_sorted[1:] != cam_sorted[:-1]
    starts = torch.nonzero(change).flatten()
    counts = torch.diff(torch.cat([starts, cam_sorted.new_tensor([n_rays])]))
    padded_len = counts + (-counts) % THREADS
    seg_end = torch.cumsum(padded_len, 0)
    seg_start = seg_end - padded_len
    total = int(seg_end[-1].item())
    pos = torch.arange(total, device=cam_ids.device)
    seg = torch.searchsorted(seg_end, pos, right=True)
    off = pos - seg_start[seg]
    src = starts[seg] + torch.minimum(off, counts[seg] - 1)
    keep = off < counts[seg]

    gather = order[src]
    cols_s    = cols_[gather].contiguous()
    rows_s    = rows_[gather].contiguous()
    cam_ids_s = cam_ids[gather].contiguous()

    origins, directions = _C.normalize_utm_rays_from_xyalt(
        rpc_rn, rpc_rd, rpc_cn, rpc_cd,
        row_o, col_o, lat_o, lon_o, alt_o,
        row_s, col_s, lat_s, lon_s, alt_s,
        utm_c, utm_r,
        cols_s, rows_s,
        cam_ids_s,
        min_alt, max_alt,
    )

    # Padding removed, original order restored.
    origins    = origins[keep][inv_order]
    directions = directions[keep][inv_order]

    if return_shape is not None:
        origins    = origins.reshape(return_shape)
        directions = directions.reshape(return_shape)

    return origins, directions
