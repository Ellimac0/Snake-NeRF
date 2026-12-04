"""
Copyright (c) 2022 Ruilong Li, UC Berkeley.
Modified by Camille Billouard, CNES, 2025.
"""

from typing import Callable


def _make_lazy_cuda_func(name: str) -> Callable:
    def call_cuda(*args, **kwargs):
        # pylint: disable=import-outside-toplevel
        from ._backend import _C

        return getattr(_C, name)(*args, **kwargs)

    return call_cuda


# data specs
RaySegmentsSpec = _make_lazy_cuda_func("RaySegmentsSpec")

# grid
ray_aabb_intersect = _make_lazy_cuda_func("ray_aabb_intersect")
traverse_grids = _make_lazy_cuda_func("traverse_grids")

# scan
inclusive_sum = _make_lazy_cuda_func("inclusive_sum")
exclusive_sum = _make_lazy_cuda_func("exclusive_sum")
inclusive_prod_forward = _make_lazy_cuda_func("inclusive_prod_forward")
inclusive_prod_backward = _make_lazy_cuda_func("inclusive_prod_backward")
exclusive_prod_forward = _make_lazy_cuda_func("exclusive_prod_forward")
exclusive_prod_backward = _make_lazy_cuda_func("exclusive_prod_backward")

# pdf
importance_sampling = _make_lazy_cuda_func("importance_sampling")
searchsorted = _make_lazy_cuda_func("searchsorted")

# camera
opencv_lens_undistortion = _make_lazy_cuda_func("opencv_lens_undistortion")
opencv_lens_undistortion_fisheye = _make_lazy_cuda_func(
    "opencv_lens_undistortion_fisheye"
)

# Snake-NeRF kernels: RPC rays, merge of the tile samples, order of the tile segments.
normalize_utm_rays_from_xyalt = _make_lazy_cuda_func("normalize_utm_rays_from_xyalt")
gather_all_aois_outputs = _make_lazy_cuda_func("gather_all_aois_outputs")
gather_all_aois_outputs_backward = _make_lazy_cuda_func("gather_all_aois_outputs_backward")
get_sample_seg_order = _make_lazy_cuda_func("get_sample_seg_order")

