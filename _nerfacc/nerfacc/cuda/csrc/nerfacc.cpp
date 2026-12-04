// This file contains only Python bindings
#include "include/data_spec.hpp"

#include <torch/extension.h>


// scan
torch::Tensor inclusive_sum(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs,
    bool normalize,
    bool backward);
torch::Tensor exclusive_sum(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs,
    bool normalize,
    bool backward);
torch::Tensor inclusive_prod_forward(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs);
torch::Tensor inclusive_prod_backward(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs,
    torch::Tensor outputs,
    torch::Tensor grad_outputs);
torch::Tensor exclusive_prod_forward(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs);
torch::Tensor exclusive_prod_backward(
    torch::Tensor chunk_starts,
    torch::Tensor chunk_cnts,
    torch::Tensor inputs,
    torch::Tensor outputs,
    torch::Tensor grad_outputs);

// grid
std::vector<torch::Tensor> ray_aabb_intersect(
    const torch::Tensor rays_o,
    const torch::Tensor rays_d,
    const torch::Tensor aabbs,
    const float near_plane,
    const float far_plane,
    const float miss_value);
std::tuple<RaySegmentsSpec, RaySegmentsSpec, torch::Tensor> traverse_grids(
    const torch::Tensor rays_o,
    const torch::Tensor rays_d,
    const torch::Tensor rays_mask,
    const torch::Tensor binaries,
    const torch::Tensor aabbs,
    const torch::Tensor t_sorted,
    const torch::Tensor t_indices,
    const torch::Tensor hits,
    const torch::Tensor near_planes,
    const torch::Tensor far_planes,
    const float step_size,
    const float cone_angle,
    const bool compute_intervals,
    const bool compute_samples,
    const bool compute_terminate_planes,
    const int32_t traverse_steps_limit,
    const bool over_allocate);

// pdf
std::vector<RaySegmentsSpec> importance_sampling(
    RaySegmentsSpec ray_segments,
    torch::Tensor cdfs,
    torch::Tensor n_intervels_per_ray,
    bool stratified);
std::vector<RaySegmentsSpec> importance_sampling(
    RaySegmentsSpec ray_segments,
    torch::Tensor cdfs,
    int64_t n_intervels_per_ray,
    bool stratified);
std::vector<torch::Tensor> searchsorted(
    RaySegmentsSpec query,
    RaySegmentsSpec key);

// cameras
torch::Tensor opencv_lens_undistortion(
    const torch::Tensor& uv,
    const torch::Tensor& params,
    const float eps,
    const int max_iterations);
torch::Tensor opencv_lens_undistortion_fisheye(
    const torch::Tensor& uv,
    const torch::Tensor& params,
    const float criteria_eps,
    const int criteria_iters);


// =====================================================================
// RPC rays (rpc_rays.cu): per-camera RPC coefficients, float32 outputs.
// =====================================================================
std::vector<torch::Tensor> normalize_utm_rays_from_xyalt(
    const torch::Tensor& rpc_coefrow_num,  // [n_cameras, 20]
    const torch::Tensor& rpc_coefrow_den,  // [n_cameras, 20]
    const torch::Tensor& rpc_coefcol_num,  // [n_cameras, 20]
    const torch::Tensor& rpc_coefcol_den,  // [n_cameras, 20]

    const torch::Tensor& row_offset,  // [n_cameras]
    const torch::Tensor& col_offset,
    const torch::Tensor& lat_offset,
    const torch::Tensor& lon_offset,
    const torch::Tensor& alt_offset,

    const torch::Tensor& row_scale,
    const torch::Tensor& col_scale,
    const torch::Tensor& lat_scale,
    const torch::Tensor& lon_scale,
    const torch::Tensor& alt_scale,

    const torch::Tensor& utm_center,  // [3]
    const torch::Tensor& utm_range,   // [3]

    const torch::Tensor& cols,
    const torch::Tensor& rows,

    const torch::Tensor& camera_ids,


    const int min_alt,
    const int max_alt
);

// Merge of the tile samples (mask_seg_rays.cu): forward
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gather_all_aois_outputs(
    const torch::Tensor& src_starts,
    const torch::Tensor& src_counts,
    const torch::Tensor& dest_offsets,
    const torch::Tensor& outputs_frustums_starts_flatten,
    const torch::Tensor& outputs_frustums_ends_flatten,
    long total_samples,
    int  num_rays_batch,
    int  nb_aois,
    const torch::Tensor& outputs_flatten
);

// Merge of the tile samples (mask_seg_rays.cu): backward
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
gather_all_aois_outputs_backward(
    const torch::Tensor& src_starts,
    const torch::Tensor& src_counts,
    const torch::Tensor& dest_offsets,
    const torch::Tensor& grad_global_field_outputs,
    const torch::Tensor& grad_global_starts,
    const torch::Tensor& grad_global_ends,
    long nb_samples_source,
    int  num_rays_batch,
    int  nb_aois
);


std::tuple<torch::Tensor, int> get_sample_seg_order(
    const torch::Tensor ray_aoi,
    const torch::Tensor aois_to_forward,
    const torch::Tensor raybundles_nears,
    const torch::Tensor raybundles_fars,
    int num_rays_batch,
    int max_aoi_per_ray
);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#define _REG_FUNC(funname) m.def(#funname, &funname)
    _REG_FUNC(inclusive_sum);
    _REG_FUNC(exclusive_sum);
    _REG_FUNC(inclusive_prod_forward);
    _REG_FUNC(inclusive_prod_backward);
    _REG_FUNC(exclusive_prod_forward);
    _REG_FUNC(exclusive_prod_backward);

    _REG_FUNC(ray_aabb_intersect);
    _REG_FUNC(traverse_grids);
    _REG_FUNC(searchsorted);

    _REG_FUNC(opencv_lens_undistortion);
    _REG_FUNC(opencv_lens_undistortion_fisheye);

    _REG_FUNC(normalize_utm_rays_from_xyalt);
    _REG_FUNC(gather_all_aois_outputs);
    _REG_FUNC(gather_all_aois_outputs_backward);

    _REG_FUNC(get_sample_seg_order);

#undef _REG_FUNC

    m.def("importance_sampling",
          py::overload_cast<RaySegmentsSpec, torch::Tensor, torch::Tensor, bool>(&importance_sampling));
    m.def("importance_sampling",
          py::overload_cast<RaySegmentsSpec, torch::Tensor, int64_t, bool>(&importance_sampling));

    py::class_<RaySegmentsSpec>(m, "RaySegmentsSpec")
        .def(py::init<>())
        .def_readwrite("vals", &RaySegmentsSpec::vals)
        .def_readwrite("is_left", &RaySegmentsSpec::is_left)
        .def_readwrite("is_right", &RaySegmentsSpec::is_right)
        .def_readwrite("is_valid", &RaySegmentsSpec::is_valid)
        .def_readwrite("chunk_starts", &RaySegmentsSpec::chunk_starts)
        .def_readwrite("chunk_cnts", &RaySegmentsSpec::chunk_cnts)
        .def_readwrite("ray_indices", &RaySegmentsSpec::ray_indices);
}
