#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <ATen/cuda/CUDAContext.h>

#include "include/utils_cuda.cuh"
#include "include/utils_math.cuh"

#include <tuple>


namespace {
namespace device {

// ============================================================================
// Forward kernel, templated on FEAT_DIM (1 or 3): copies the samples of
// every (ray, tile) segment into the merged per-ray buffers.
//
// Two O(1) lookups per (ray, slot):
//   - src_starts[ray, slot]: start offset in the concatenated source buffer
//   - src_counts[ray, slot]: number of samples to copy
// An empty slot has src_counts == 0 and is skipped.
// ============================================================================

template <int FEAT_DIM>
__global__ void gather_forward_kernel(
    const int32_t* __restrict__ src_starts,         // [num_rays_batch, nb_aois]
    const int32_t* __restrict__ src_counts,         // [num_rays_batch, nb_aois]
    const int64_t* __restrict__ dest_offsets,  // [num_rays_batch], global_packed_info[:, 0]

    const float*   __restrict__ outputs_feat_flatten,    // [N_total_src, FEAT_DIM]
    const float*   __restrict__ outputs_starts_flatten,  // [N_total_src, 1]
    const float*   __restrict__ outputs_ends_flatten,    // [N_total_src, 1]

    float*   __restrict__ global_field_outputs_feat,     // [total_samples, FEAT_DIM]
    float*   __restrict__ global_starts,                 // [total_samples, 1]
    float*   __restrict__ global_ends,                   // [total_samples, 1]
    int64_t* __restrict__ global_ray_indices,            // [total_samples]

    const int32_t num_rays_batch,
    const int32_t nb_aois
) {
    const int32_t global_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_ray >= num_rays_batch) return;

    int32_t dest_offset = static_cast<int32_t>(dest_offsets[global_ray]);

    #pragma unroll 1
    for (int32_t slot = 0; slot < nb_aois; ++slot) {
        const int32_t row_idx = global_ray * nb_aois + slot;
        const int32_t cnt = src_counts[row_idx];
        if (cnt == 0) continue;

        const int32_t src_start = src_starts[row_idx];

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t src_idx = src_start + k;
            const int32_t dst_idx = dest_offset + k;

            #pragma unroll
            for (int d = 0; d < FEAT_DIM; ++d) {
                global_field_outputs_feat[dst_idx * FEAT_DIM + d] =
                    outputs_feat_flatten[src_idx * FEAT_DIM + d];
            }

            global_starts[dst_idx]      = outputs_starts_flatten[src_idx];
            global_ends[dst_idx]        = outputs_ends_flatten[src_idx];
            global_ray_indices[dst_idx] = global_ray;
        }

        dest_offset += cnt;
    }
}


// ============================================================================
// Backward kernel, same structure.
// No atomicAdd: every source sample belongs to a single tile, hence to
// exactly one (ray, slot).
// ============================================================================

template <int FEAT_DIM>
__global__ void gather_backward_kernel(
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int64_t* __restrict__ dest_offsets,

    const float*   __restrict__ grad_global_field_outputs_feat,
    const float*   __restrict__ grad_global_starts,
    const float*   __restrict__ grad_global_ends,

    float*   __restrict__ grad_outputs_feat_flatten,
    float*   __restrict__ grad_outputs_starts_flatten,
    float*   __restrict__ grad_outputs_ends_flatten,

    const int32_t num_rays_batch,
    const int32_t nb_aois
) {
    const int32_t global_ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_ray >= num_rays_batch) return;

    int32_t dest_offset = static_cast<int32_t>(dest_offsets[global_ray]);

    #pragma unroll 1
    for (int32_t slot = 0; slot < nb_aois; ++slot) {
        const int32_t row_idx = global_ray * nb_aois + slot;
        const int32_t cnt = src_counts[row_idx];
        if (cnt == 0) continue;

        const int32_t src_start = src_starts[row_idx];

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t src_idx = src_start + k;
            const int32_t dst_idx = dest_offset + k;

            #pragma unroll
            for (int d = 0; d < FEAT_DIM; ++d) {
                grad_outputs_feat_flatten[src_idx * FEAT_DIM + d] =
                    grad_global_field_outputs_feat[dst_idx * FEAT_DIM + d];
            }

            grad_outputs_starts_flatten[src_idx] = grad_global_starts[dst_idx];
            grad_outputs_ends_flatten[src_idx]   = grad_global_ends[dst_idx];
        }

        dest_offset += cnt;
    }
}

} // namespace device
} // namespace


// ============================================================================
// Launch configuration helper
// ============================================================================
static inline std::tuple<dim3, dim3> compute_launch(int num_rays_batch) {
    constexpr int32_t threads_per_block = 256;
    const int32_t blocks_x = (num_rays_batch + threads_per_block - 1) / threads_per_block;
    return { dim3(blocks_x), dim3(threads_per_block) };
}


// ============================================================================
// Forward entry point. FEAT_DIM is deduced from the shape of outputs_flatten.
// Called through nerfacc.gather_all_aois_outputs_autograd(
//       src_starts, src_counts, dest_offsets,
//       outputs_starts_flatten, outputs_ends_flatten,
//       total_samples, num_rays_batch, nb_aois,
//       outputs_flatten,  # [N, 1] or [N, 3]
//   )
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gather_all_aois_outputs(
    const torch::Tensor& src_starts,                       // [num_rays_batch, nb_aois] int32
    const torch::Tensor& src_counts,                       // [num_rays_batch, nb_aois] int32
    const torch::Tensor& dest_offsets,                     // [num_rays_batch]          int64

    const torch::Tensor& outputs_frustums_starts_flatten,  // [N_src, 1] float
    const torch::Tensor& outputs_frustums_ends_flatten,    // [N_src, 1] float

    long total_samples,
    int  num_rays_batch,
    int  nb_aois,

    const torch::Tensor& outputs_flatten  // [N_src, 1] or [N_src, 3] float
) {
    DEVICE_GUARD(outputs_flatten);
    CHECK_INPUT(outputs_flatten);
    CHECK_INPUT(src_starts);
    CHECK_INPUT(src_counts);
    CHECK_INPUT(dest_offsets);

    TORCH_CHECK(src_starts.dtype() == torch::kInt32, "src_starts must be int32");
    TORCH_CHECK(src_counts.dtype() == torch::kInt32, "src_counts must be int32");
    TORCH_CHECK(dest_offsets.dtype() == torch::kInt64, "dest_offsets must be int64");

    // Feature dimension (1 or 3).
    const int feat_dim = (outputs_flatten.dim() >= 2) ? outputs_flatten.size(-1) : 1;
    TORCH_CHECK(feat_dim == 1 || feat_dim == 3,
                "outputs_flatten must have last dim 1 or 3, got ", feat_dim);

    auto opts_f = outputs_flatten.options();
    auto opts_i = dest_offsets.options();

    torch::Tensor global_field_outputs = torch::empty({total_samples, feat_dim}, opts_f);
    torch::Tensor global_starts        = torch::empty({total_samples, 1},        opts_f);
    torch::Tensor global_ends          = torch::empty({total_samples, 1},        opts_f);
    torch::Tensor global_ray_indices   = torch::empty({total_samples},           opts_i);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto [blocks, threads] = compute_launch(num_rays_batch);

    if (feat_dim == 3) {
        device::gather_forward_kernel<3><<<blocks, threads, 0, stream>>>(
            src_starts.data_ptr<int32_t>(),
            src_counts.data_ptr<int32_t>(),
            dest_offsets.data_ptr<int64_t>(),
            outputs_flatten.data_ptr<float>(),
            outputs_frustums_starts_flatten.data_ptr<float>(),
            outputs_frustums_ends_flatten.data_ptr<float>(),
            global_field_outputs.data_ptr<float>(),
            global_starts.data_ptr<float>(),
            global_ends.data_ptr<float>(),
            global_ray_indices.data_ptr<int64_t>(),
            num_rays_batch,
            nb_aois
        );
    } else {
        device::gather_forward_kernel<1><<<blocks, threads, 0, stream>>>(
            src_starts.data_ptr<int32_t>(),
            src_counts.data_ptr<int32_t>(),
            dest_offsets.data_ptr<int64_t>(),
            outputs_flatten.data_ptr<float>(),
            outputs_frustums_starts_flatten.data_ptr<float>(),
            outputs_frustums_ends_flatten.data_ptr<float>(),
            global_field_outputs.data_ptr<float>(),
            global_starts.data_ptr<float>(),
            global_ends.data_ptr<float>(),
            global_ray_indices.data_ptr<int64_t>(),
            num_rays_batch,
            nb_aois
        );
    }
    AT_CUDA_CHECK(cudaGetLastError());

    return {global_field_outputs, global_starts, global_ends, global_ray_indices};
}


// ============================================================================
// Backward entry point
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
gather_all_aois_outputs_backward(
    const torch::Tensor& src_starts,
    const torch::Tensor& src_counts,
    const torch::Tensor& dest_offsets,

    const torch::Tensor& grad_global_field_outputs,        // [total_samples, FEAT_DIM]
    const torch::Tensor& grad_global_starts,
    const torch::Tensor& grad_global_ends,

    long nb_samples_source,  // size of the source buffer to allocate
    int  num_rays_batch,
    int  nb_aois
) {
    DEVICE_GUARD(grad_global_field_outputs);
    CHECK_INPUT(grad_global_field_outputs);

    const int feat_dim = (grad_global_field_outputs.dim() >= 2)
        ? grad_global_field_outputs.size(-1) : 1;
    TORCH_CHECK(feat_dim == 1 || feat_dim == 3,
                "grad_global_field_outputs must have last dim 1 or 3, got ", feat_dim);

    auto opts_f = grad_global_field_outputs.options();

    torch::Tensor grad_outputs_flatten        = torch::zeros({nb_samples_source, feat_dim}, opts_f);
    torch::Tensor grad_outputs_starts_flatten = torch::zeros({nb_samples_source, 1},        opts_f);
    torch::Tensor grad_outputs_ends_flatten   = torch::zeros({nb_samples_source, 1},        opts_f);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto [blocks, threads] = compute_launch(num_rays_batch);

    if (feat_dim == 3) {
        device::gather_backward_kernel<3><<<blocks, threads, 0, stream>>>(
            src_starts.data_ptr<int32_t>(),
            src_counts.data_ptr<int32_t>(),
            dest_offsets.data_ptr<int64_t>(),
            grad_global_field_outputs.data_ptr<float>(),
            grad_global_starts.data_ptr<float>(),
            grad_global_ends.data_ptr<float>(),
            grad_outputs_flatten.data_ptr<float>(),
            grad_outputs_starts_flatten.data_ptr<float>(),
            grad_outputs_ends_flatten.data_ptr<float>(),
            num_rays_batch,
            nb_aois
        );
    } else {
        device::gather_backward_kernel<1><<<blocks, threads, 0, stream>>>(
            src_starts.data_ptr<int32_t>(),
            src_counts.data_ptr<int32_t>(),
            dest_offsets.data_ptr<int64_t>(),
            grad_global_field_outputs.data_ptr<float>(),
            grad_global_starts.data_ptr<float>(),
            grad_global_ends.data_ptr<float>(),
            grad_outputs_flatten.data_ptr<float>(),
            grad_outputs_starts_flatten.data_ptr<float>(),
            grad_outputs_ends_flatten.data_ptr<float>(),
            num_rays_batch,
            nb_aois
        );
    }
    AT_CUDA_CHECK(cudaGetLastError());

    return {grad_outputs_flatten, grad_outputs_starts_flatten, grad_outputs_ends_flatten};
}
