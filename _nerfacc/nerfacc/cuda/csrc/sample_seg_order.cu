// =====================================================================
// sample_seg_order.cu: order of the tile segments of every ray.
//
// For every ray, the tiles it crosses (ray_aoi >= 0) are sorted by the
// entry distance of the ray in the tile (near). Output row r lists the
// tile ids in that order, padded with -1. nb_empty counts the rays that
// cross no tile.
// =====================================================================
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <ATen/NumericUtils.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/util/MaybeOwned.h>

#include <curand.h>
#include <curand_kernel.h> 
#include <curand_philox4x32_x.h>

#include "include/utils_cuda.cuh"
#include "include/utils_math.cuh"
#include <math.h>

#include <vector>


#include <thrust/sort.h>
#include <thrust/execution_policy.h>

// Define a structure to hold the segment data
struct Segment {
    int aoi_idx;
    double near_val;
};



namespace {
namespace device {

__global__ void get_sample_seg_order_kernel(
    const int* ray_aoi,
    const int* aois_to_forward,
    const double* raybundles_nears,
    const double* raybundles_fars,
    const int num_rays_batch,
    const int max_aoi_per_ray,
    const int num_aois,
    int* sample_seg_order,
    int* nb_empty)
{
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (ray_idx < num_rays_batch) {
        Segment* res = new Segment[max_aoi_per_ray];
        int res_count = 0;

        for (int j = 0; j < max_aoi_per_ray; ++j) {
            int aoi_idx = ray_aoi[ray_idx * max_aoi_per_ray + j];
            if (aoi_idx > -1) {
                int aoi_idx_tensor_from_dict = -1;
                for (int k = 0; k < num_aois; ++k) {
                    if (aois_to_forward[k] == aoi_idx) {
                        aoi_idx_tensor_from_dict = k;
                        break;
                    }
                }
                if (aoi_idx_tensor_from_dict == -1) {
                    // Tile not in aois_to_forward: ignored
                    continue;
                }

                double curr_near = raybundles_nears[ray_idx * num_aois + aoi_idx_tensor_from_dict];
                res[res_count++] = {aoi_idx, curr_near};
            }
        }

        if (res_count > 0) {
            // Insertion sort based on near values
            for (int i = 1; i < res_count; ++i) {
                Segment key = res[i];
                int j = i - 1;
                while (j >= 0 && res[j].near_val > key.near_val) {
                    res[j + 1] = res[j];
                    j = j - 1;
                }
                res[j + 1] = key;
            }

            // Copy the sorted aoi_idx values to the output tensor
            for (int i = 0; i < res_count; ++i) {
                sample_seg_order[ray_idx * max_aoi_per_ray + i] = res[i].aoi_idx;
            }
            // Fill the rest with -1 (no tile)
            for (int i = res_count; i < max_aoi_per_ray; ++i) {
                sample_seg_order[ray_idx * max_aoi_per_ray + i] = -1;
            }
        } else {
            atomicAdd(nb_empty, 1);
            // The ray crosses no tile: the whole row is -1
            for (int i = 0; i < max_aoi_per_ray; ++i) {
                sample_seg_order[ray_idx * max_aoi_per_ray + i] = -1;
            }
        }

        delete[] res;
    }
}

}
}
std::tuple<torch::Tensor, int> get_sample_seg_order(
    const torch::Tensor ray_aoi,
    const torch::Tensor aois_to_forward,
    const torch::Tensor raybundles_nears,
    const torch::Tensor raybundles_fars,
    int num_rays_batch,
    int max_aoi_per_ray)
{

    int num_aois = aois_to_forward.size(0);

    // Allocate output tensors
    auto sample_seg_order = torch::empty({num_rays_batch, max_aoi_per_ray}, aois_to_forward.options());
    int* nb_empty_ptr;
    cudaMalloc(&nb_empty_ptr, sizeof(int));
    cudaMemset(nb_empty_ptr, 0, sizeof(int));

    int threadsPerBlock = 256;
    int blocksPerGrid = (num_rays_batch + threadsPerBlock - 1) / threadsPerBlock;

    // Launch the kernel
    device::get_sample_seg_order_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        ray_aoi.data_ptr<int>(),
        aois_to_forward.data_ptr<int>(),
        raybundles_nears.data_ptr<double>(),
        raybundles_fars.data_ptr<double>(),
        num_rays_batch,
        max_aoi_per_ray,
        num_aois,
        sample_seg_order.data_ptr<int>(),
        nb_empty_ptr);

    // Check for any errors during kernel launch
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }

    // Copy nb_empty back to host
    int nb_empty;
    cudaMemcpy(&nb_empty, nb_empty_ptr, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(nb_empty_ptr);

    return std::make_tuple(sample_seg_order, nb_empty);
}