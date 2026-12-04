"""
Copyright (c) 2024 Camille Billouard, CNES.

Autograd wrapper of the ``gather_all_aois_outputs`` CUDA kernel, which merges the samples of the
tiles crossed by every ray into one packed buffer (see nerfstudio/model_components/tile_gather.py).
Without it, the gradients would not flow back through the copies done by the kernel.
"""

import torch

from . import cuda as _C


class _GatherAllAoisOutputs(torch.autograd.Function):
    """Forward: copies the features, starts and ends of the tile samples into the merged buffers,
    following src_starts / src_counts / dest_offsets.

    Backward: sends the gradients of the merged buffers back to the source buffers.
    src_starts / src_counts / dest_offsets never receive a gradient.
    """

    @staticmethod
    def forward(
        ctx,
        src_starts,
        src_counts,
        dest_offsets,
        outputs_frustums_starts_flatten,
        outputs_frustums_ends_flatten,
        total_samples: int,
        num_rays_batch: int,
        nb_aois: int,
        outputs_flatten,  # (N, 1) or (N, 3) feature to merge
    ):
        """Merges the samples of the tile segments into the per-ray buffers."""
        ctx.save_for_backward(src_starts, src_counts, dest_offsets)
        ctx.num_rays_batch = num_rays_batch
        ctx.nb_aois = nb_aois
        ctx.nb_samples_source = outputs_flatten.shape[0]

        global_field_outputs, global_starts, global_ends, global_ray_indices = (
            _C.gather_all_aois_outputs(
                src_starts,
                src_counts,
                dest_offsets,
                outputs_frustums_starts_flatten,
                outputs_frustums_ends_flatten,
                total_samples,
                num_rays_batch,
                nb_aois,
                outputs_flatten,
            )
        )
        # Ray indices are not differentiable.
        ctx.mark_non_differentiable(global_ray_indices)
        return global_field_outputs, global_starts, global_ends, global_ray_indices

    @staticmethod
    def backward(
        ctx,
        grad_global_field_outputs,
        grad_global_starts,
        grad_global_ends,
        grad_global_ray_indices,  # Not differentiable.
    ):
        """Sends the gradients of the merged buffers back to the tile samples."""
        src_starts, src_counts, dest_offsets = ctx.saved_tensors

        # Gradients of outputs_flatten, outputs_frustums_starts_flatten and outputs_frustums_ends_flatten.
        grad_feat, grad_starts_src, grad_ends_src = (
            _C.gather_all_aois_outputs_backward(
                src_starts,
                src_counts,
                dest_offsets,
                grad_global_field_outputs.contiguous(),
                grad_global_starts.contiguous(),
                grad_global_ends.contiguous(),
                ctx.nb_samples_source,
                ctx.num_rays_batch,
                ctx.nb_aois,
            )
        )

        # One gradient per argument of forward(), in the same order.
        return (
            None,               # src_starts (int, no grad)
            None,               # src_counts (int, no grad)
            None,               # dest_offsets (int, no grad)
            grad_starts_src,    # outputs_frustums_starts_flatten
            grad_ends_src,      # outputs_frustums_ends_flatten
            None,               # total_samples (int, no grad)
            None,               # num_rays_batch (int, no grad)
            None,               # nb_aois (int, no grad)
            grad_feat,          # outputs_flatten
        )


def gather_all_aois_outputs_autograd(
    src_starts,
    src_counts,
    dest_offsets,
    outputs_frustums_starts_flatten,
    outputs_frustums_ends_flatten,
    total_samples,
    num_rays_batch,
    nb_aois,
    outputs_flatten,
):
    """Merges the samples of the tiles of every ray, with gradients.

    Args:
        src_starts: (num_rays, num_tiles) int32, start of the segment of each (ray, slot) in the
            concatenated source buffers.
        src_counts: (num_rays, num_tiles) int32, number of samples of each segment (0: empty).
        dest_offsets: (num_rays,) int64, first merged sample of every ray.
        outputs_frustums_starts_flatten, outputs_frustums_ends_flatten: (N, 1) sample bounds.
        total_samples: number of merged samples.
        num_rays_batch: number of rays.
        nb_aois: number of tiles.
        outputs_flatten: (N, 1) or (N, 3) feature (density or colour).

    Returns:
        Merged feature, starts, ends and ray indices.
    """
    return _GatherAllAoisOutputs.apply(
        src_starts,
        src_counts,
        dest_offsets,
        outputs_frustums_starts_flatten,
        outputs_frustums_ends_flatten,
        total_samples,
        num_rays_batch,
        nb_aois,
        outputs_flatten,
    )
