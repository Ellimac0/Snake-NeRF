// =====================================================================
// rpc_rays.cu: RPC rays normalized in a local UTM frame.
//
// For every pixel (col, row) of a camera, the pixel is localized at
// max_alt and at min_alt with the inverse RPC model (Newton-Raphson),
// both points are converted to UTM (WGS84) and the kernel returns:
//   origin    = (UTM point at max_alt - utm_center) / utm_range,
//   direction = unit vector from the max_alt point to the min_alt point,
//               in UTM metres.
//
// All the rays of a camera share the same RPC coefficients: thread 0 of
// every block loads them once in shared memory. The Python wrapper
// (nerfacc/rpc_rays.py) sorts the rays by camera and pads every camera
// segment to a multiple of THREADS, so that a block never spans two
// cameras.
// =====================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/MaybeOwned.h>
#include <math.h>

#include "include/utils_cuda.cuh"
#include "include/utils_math.cuh"

// ------------------- UTM constants (WGS84) ---------------------------
static constexpr double PI = 3.14159265358979323846;
static constexpr double RADIANS_COEF = 0.017453292519943295; // PI/180
static constexpr double K0 = 0.9996;
static constexpr double E = 0.00669438;
static constexpr double E2 = E * E;
static constexpr double E3 = E2 * E;
static constexpr double E_P2 = (E / (1.0 - E));

static constexpr double M1 = (1.0 - E / 4.0 - 3.0 * E2 / 64.0 - 5.0 * E3 / 256.0);
static constexpr double M2 = (3.0 * E / 8.0 + 3.0 * E2 / 32.0 + 45.0 * E3 / 1024.0);
static constexpr double M3 = (15.0 * E2 / 256.0 + 45.0 * E3 / 1024.0);
static constexpr double M4 = (35.0 * E3 / 3072.0);

// Block size: 128 threads, a good trade-off between registers and
// occupancy for float64-heavy kernels.
static constexpr int THREADS = 128;

// Shared memory of a block: 4 x 20 RPC coefficients + 10 offsets and
// scales = 90 doubles (720 bytes).
static constexpr int SMEM_RPC_DOUBLES = 80;   // 4 * 20 coefficients
static constexpr int SMEM_SCALE_DOUBLES = 10; // lon/lat/alt/col/row off+scl

namespace {
namespace device {

// =====================================================================
// Latitude / longitude -> UTM (WGS84).
// =====================================================================
__device__ __forceinline__ void latlon_to_utm(
    const double latitude,
    const double longitude,
    double& easting,
    double& northing)
{
    int zone_number;
    if ((latitude >= 56.0) && (latitude < 64.0) &&
        (longitude >= 3.0) && (longitude < 12.0)) {
        zone_number = 32;
    } else if ((latitude >= 72.0) && (latitude <= 84.0) && (longitude >= 0.0)) {
        if      (longitude < 9.0)  zone_number = 31;
        else if (longitude < 21.0) zone_number = 33;
        else if (longitude < 33.0) zone_number = 35;
        else if (longitude < 42.0) zone_number = 37;
        else                       zone_number = int((longitude + 180.0) / 6.0) + 1;
    } else {
        zone_number = int((longitude + 180.0) / 6.0) + 1;
    }

    const double lat_rad = latitude * RADIANS_COEF;
    double lat_sin, lat_cos;
    sincos(lat_rad, &lat_sin, &lat_cos);

    const double lat_tan  = lat_sin / lat_cos;
    const double lat_tan2 = lat_tan * lat_tan;
    const double lat_tan4 = lat_tan2 * lat_tan2;

    const double lon_rad = longitude * RADIANS_COEF;
    const double central_lon_rad =
        (((double)zone_number - 1.0) * 6.0 - 180.0 + 3.0) * RADIANS_COEF;

    const double temp_den = sqrt(1.0 - E * (lat_sin * lat_sin));
    const double n = 6378137.0 / temp_den;
    const double c = E_P2 * (lat_cos * lat_cos);

    const double mod_angle = fmod(((lon_rad - central_lon_rad) + PI),
                                  (2.0 * PI)) - PI;
    const double a  = lat_cos * mod_angle;
    const double a2 = a * a;
    const double a3 = a2 * a;
    const double a4 = a3 * a;
    const double a5 = a4 * a;
    const double a6 = a5 * a;

    easting = K0 * n *
              (a + a3 / 6.0 * (1.0 - lat_tan2 + c)
                 + a5 / 120.0 * (5.0 - 18.0 * lat_tan2 + lat_tan4
                                 + 72.0 * c - 58.0 * E_P2))
              + 500000.0;

    const double m = 6378137.0 *
                     (M1 * lat_rad
                      - M2 * sin(2.0 * lat_rad)
                      + M3 * sin(4.0 * lat_rad)
                      - M4 * sin(6.0 * lat_rad));

    northing = K0 *
               (m + n * lat_tan *
                    (a2 / 2.0
                     + a4 / 24.0 * (5.0 - lat_tan2 + 9.0 * c + 4.0 * (c * c))
                     + a6 / 720.0 * (61.0 - 58.0 * lat_tan2 + lat_tan4
                                     + 600.0 * c - 330.0 * E_P2)));

    if (latitude < 0.0) northing += 10000000.0;
}

// =====================================================================
// Vector of the 20 monomials of the RPC polynomial.
// Accepts generic pointers (shared memory or registers).
// =====================================================================
__device__ __forceinline__ void build_monomials(
    const double x, const double y, const double z,
    double m[20])
{
    const double x2 = x * x;
    const double y2 = y * y;
    const double z2 = z * z;
    m[0]  = 1.0;
    m[1]  = x;
    m[2]  = y;
    m[3]  = z;
    m[4]  = x * y;
    m[5]  = x * z;
    m[6]  = y * z;
    m[7]  = x2;
    m[8]  = y2;
    m[9]  = z2;
    m[10] = x * y * z;
    m[11] = x2 * x;
    m[12] = x * y2;
    m[13] = x * z2;
    m[14] = x2 * y;
    m[15] = y2 * y;
    m[16] = y * z2;
    m[17] = x2 * z;
    m[18] = y2 * z;
    m[19] = z2 * z;
}

// 20-element dot product (c may point to shared memory or registers).
__device__ __forceinline__ double poly20(const double m[20], const double* __restrict__ c)
{
    double s = 0.0;
    #pragma unroll
    for (int i = 0; i < 20; ++i) s = fma(m[i], c[i], s);
    return s;
}

// =====================================================================
// RPC forward model: normalized (lon, lat, alt) -> (col, row) in pixels.
// The coefficient pointers point into the shared memory of the block.
// =====================================================================
__device__ __forceinline__ void rfm_forward(
    const double lon_norm, const double lat_norm, const double alt_norm,
    const double* __restrict__ cnum_row,
    const double* __restrict__ cden_row,
    const double* __restrict__ cnum_col,
    const double* __restrict__ cden_col,
    const double col_offset, const double col_scale,
    const double row_offset, const double row_scale,
    double& col_pix, double& row_pix,
    double& num_col_out, double& den_col_out,
    double& num_row_out, double& den_row_out)
{
    double mono[20];
    build_monomials(lon_norm, lat_norm, alt_norm, mono);

    const double num_col = poly20(mono, cnum_col);
    const double den_col = poly20(mono, cden_col);
    const double num_row = poly20(mono, cnum_row);
    const double den_row = poly20(mono, cden_row);

    col_pix = (num_col / den_col) * col_scale + col_offset;
    row_pix = (num_row / den_row) * row_scale + row_offset;

    num_col_out = num_col;
    den_col_out = den_col;
    num_row_out = num_row;
    den_row_out = den_row;
}

// =====================================================================
// Partial derivatives of the RPC polynomial (broadcast reads when all
// the threads of a warp read the same coefficient).
// =====================================================================
__device__ __forceinline__ double dpoly_dlon(
    const double lon, const double lat, const double alt,
    const double* __restrict__ c)
{
    return  c[1]
          + c[4]  * lat
          + c[5]  * alt
          + c[7]  * 2.0 * lon
          + c[10] * lat * alt
          + c[11] * 3.0 * lon * lon
          + c[12] * lat * lat
          + c[13] * alt * alt
          + c[14] * 2.0 * lon * lat
          + c[17] * 2.0 * lon * alt;
}

__device__ __forceinline__ double dpoly_dlat(
    const double lon, const double lat, const double alt,
    const double* __restrict__ c)
{
    return  c[2]
          + c[4]  * lon
          + c[6]  * alt
          + c[8]  * 2.0 * lat
          + c[10] * lon * alt
          + c[12] * 2.0 * lon * lat
          + c[14] * lon * lon
          + c[15] * 3.0 * lat * lat
          + c[16] * alt * alt
          + c[18] * 2.0 * lat * alt;
}

// =====================================================================
// Newton-Raphson inverse model: (col, row, alt) -> (lon, lat).
// The coefficient pointers point into the shared memory of the block.
// =====================================================================
__device__ __forceinline__ void rfm_inverse_newton(
    const double col_pix, const double row_pix, const double alt,
    const double* __restrict__ cnum_row,
    const double* __restrict__ cden_row,
    const double* __restrict__ cnum_col,
    const double* __restrict__ cden_col,
    const double lon_offset, const double lat_offset, const double alt_offset,
    const double lon_scale,  const double lat_scale,  const double alt_scale,
    const double col_offset, const double row_offset,
    const double col_scale,  const double row_scale,
    double& lon_out, double& lat_out)
{
    constexpr double EPS = 1e-6;
    constexpr int MAX_ITER = 30;
    

    const double alt_norm = (alt - alt_offset) / alt_scale;

    double lon = lon_out;
    double lat = lat_out;

    for (int iter = 0; iter < MAX_ITER; ++iter) {
        const double lon_n = (lon - lon_offset) / lon_scale;
        const double lat_n = (lat - lat_offset) / lat_scale;

        double col_est, row_est, num_col, den_col, num_row, den_row;
        rfm_forward(lon_n, lat_n, alt_norm,
                    cnum_row, cden_row, cnum_col, cden_col,
                    col_offset, col_scale, row_offset, row_scale,
                    col_est, row_est,
                    num_col, den_col, num_row, den_row);

        const double dcol = col_pix - col_est;
        const double drow = row_pix - row_est;

        if (fabs(dcol) < EPS && fabs(drow) < EPS) break;

        const double inv_den_col2 = 1.0 / (den_col * den_col);
        const double inv_den_row2 = 1.0 / (den_row * den_row);

        const double dnum_col_dlon = dpoly_dlon(lon_n, lat_n, alt_norm, cnum_col);
        const double dden_col_dlon = dpoly_dlon(lon_n, lat_n, alt_norm, cden_col);
        const double dnum_col_dlat = dpoly_dlat(lon_n, lat_n, alt_norm, cnum_col);
        const double dden_col_dlat = dpoly_dlat(lon_n, lat_n, alt_norm, cden_col);
        const double dnum_row_dlon = dpoly_dlon(lon_n, lat_n, alt_norm, cnum_row);
        const double dden_row_dlon = dpoly_dlon(lon_n, lat_n, alt_norm, cden_row);
        const double dnum_row_dlat = dpoly_dlat(lon_n, lat_n, alt_norm, cnum_row);
        const double dden_row_dlat = dpoly_dlat(lon_n, lat_n, alt_norm, cden_row);

        const double dcol_dlon = col_scale / lon_scale *
                                 (dnum_col_dlon * den_col - dden_col_dlon * num_col) * inv_den_col2;
        const double dcol_dlat = col_scale / lat_scale *
                                 (dnum_col_dlat * den_col - dden_col_dlat * num_col) * inv_den_col2;
        const double drow_dlon = row_scale / lon_scale *
                                 (dnum_row_dlon * den_row - dden_row_dlon * num_row) * inv_den_row2;
        const double drow_dlat = row_scale / lat_scale *
                                 (dnum_row_dlat * den_row - dden_row_dlat * num_row) * inv_den_row2;

        const double det = dcol_dlon * drow_dlat - drow_dlon * dcol_dlat;
        if (det == 0.0) break;

        const double inv_det   = 1.0 / det;
        const double delta_lon = ( drow_dlat * dcol - dcol_dlat * drow) * inv_det;
        const double delta_lat = (-drow_dlon * dcol + dcol_dlon * drow) * inv_det;

        lon += delta_lon;
        lat += delta_lat;
    }

    lon_out = lon;
    lat_out = lat;
}

// =====================================================================
// Fused kernel, RPC coefficients in shared memory.
//
// All the rays of a block belong to the same camera (guaranteed by the
// Python wrapper). Thread 0 loads the coefficients of that camera into
// shared memory; the other threads wait at __syncthreads() and read them
// from there.
//
// Shared memory layout:
//   smem[0..19]   = cnum_row  (20 doubles)
//   smem[20..39]  = cden_row  (20 doubles)
//   smem[40..59]  = cnum_col  (20 doubles)
//   smem[60..79]  = cden_col  (20 doubles)
//   smem[80..89]  = [lon_off, lat_off, alt_off, col_off, row_off,
//                    lon_scl, lat_scl, alt_scl, col_scl, row_scl]
// =====================================================================
__global__ void rpc_rays_fused_kernel(
    const int32_t n_rays,
    // RPC coefficients indexed by camera (n_cameras * 20 doubles each).
    const double* __restrict__ rpc_coefrow_num,  // [n_cameras * 20]
    const double* __restrict__ rpc_coefrow_den,
    const double* __restrict__ rpc_coefcol_num,
    const double* __restrict__ rpc_coefcol_den,
    // Offsets and scales indexed by camera (n_cameras doubles each).
    const double* __restrict__ row_offset,
    const double* __restrict__ col_offset,
    const double* __restrict__ lat_offset,
    const double* __restrict__ lon_offset,
    const double* __restrict__ alt_offset,
    const double* __restrict__ row_scale,
    const double* __restrict__ col_scale,
    const double* __restrict__ lat_scale,
    const double* __restrict__ lon_scale,
    const double* __restrict__ alt_scale,
    // Pixels (n_rays doubles each).
    const double* __restrict__ cols,
    const double* __restrict__ rows,
    // Camera of every ray (n_rays int32).
    const int32_t* __restrict__ camera_ids,
    // UTM normalization of the scene (3 doubles each).
    const double* __restrict__ utm_center,
    const double* __restrict__ utm_range,
    const double min_alt,
    const double max_alt,
    // Outputs (float32, n_rays * 3).
    float* __restrict__ rays_o_normalised,
    float* __restrict__ rays_d_normalised)
{
    // Shared memory: 80 RPC coefficients + 10 scalars = 90 doubles = 720 bytes.
    __shared__ double smem[90];

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // ---- 0. Cooperative load of the RPC into shared memory -----------------
    // Thread 0 reads the camera of the first valid ray of the block and loads
    // its 90 doubles from global memory. The rays of a block share the same
    // camera (see normalize_utm_rays_from_xyalt in nerfacc/rpc_rays.py).
    if (threadIdx.x == 0) {
        // Representative ray of the block: the first valid one.
        const int rep = min(tid, n_rays - 1);  // clamp for partial blocks
        const int32_t cam = __ldg(camera_ids + rep);

        // RPC coefficients (4 * 20 doubles).
        const double* nr = rpc_coefrow_num + cam * 20;
        const double* dr = rpc_coefrow_den + cam * 20;
        const double* nc = rpc_coefcol_num + cam * 20;
        const double* dc = rpc_coefcol_den + cam * 20;
        #pragma unroll
        for (int i = 0; i < 20; ++i) smem[     i] = __ldg(nr + i);
        #pragma unroll
        for (int i = 0; i < 20; ++i) smem[20 + i] = __ldg(dr + i);
        #pragma unroll
        for (int i = 0; i < 20; ++i) smem[40 + i] = __ldg(nc + i);
        #pragma unroll
        for (int i = 0; i < 20; ++i) smem[60 + i] = __ldg(dc + i);

        // Offsets and scales (indexed by camera).
        smem[80] = __ldg(lon_offset + cam);
        smem[81] = __ldg(lat_offset + cam);
        smem[82] = __ldg(alt_offset + cam);
        smem[83] = __ldg(col_offset + cam);
        smem[84] = __ldg(row_offset + cam);
        smem[85] = __ldg(lon_scale  + cam);
        smem[86] = __ldg(lat_scale  + cam);
        smem[87] = __ldg(alt_scale  + cam);
        smem[88] = __ldg(col_scale  + cam);
        smem[89] = __ldg(row_scale  + cam);
    }

    // Every thread waits until the shared memory is ready.
    __syncthreads();

    // Out-of-range ray: return AFTER __syncthreads() to avoid a deadlock in
    // partial blocks.
    if (tid >= n_rays) return;

    // ---- 1. Scalars read from shared memory --------------------------------
    const double* s_cnum_row = smem;
    const double* s_cden_row = smem + 20;
    const double* s_cnum_col = smem + 40;
    const double* s_cden_col = smem + 60;

    const double lon_off = smem[80];
    const double lat_off = smem[81];
    const double alt_off = smem[82];
    const double col_off = smem[83];
    const double row_off = smem[84];
    const double lon_scl = smem[85];
    const double lat_scl = smem[86];
    const double alt_scl = smem[87];
    const double col_scl = smem[88];
    const double row_scl = smem[89];

    // ---- 2. Pixel of the ray ------------------------------------------------
    const double col_pix = __ldg(cols + tid);
    const double row_pix = __ldg(rows + tid);

    // utm_center / utm_range: 3 doubles, read once per thread.
    const double cx = __ldg(utm_center + 0);
    const double cy = __ldg(utm_center + 1);
    const double cz = __ldg(utm_center + 2);
    const double rx = __ldg(utm_range  + 0);
    const double ry = __ldg(utm_range  + 1);
    const double rz = __ldg(utm_range  + 2);

    // ---- 3. Inverse localization at max_alt (near point) -------------------
    double lon_near = lon_off;
    double lat_near = lat_off;
    rfm_inverse_newton(col_pix, row_pix, max_alt,
                       s_cnum_row, s_cden_row, s_cnum_col, s_cden_col,
                       lon_off, lat_off, alt_off,
                       lon_scl, lat_scl, alt_scl,
                       col_off, row_off,
                       col_scl, row_scl,
                       lon_near, lat_near);
    double xn, yn;
    latlon_to_utm(lat_near, lon_near, xn, yn);
    const double zn = max_alt;

    // ---- 4. Inverse localization at min_alt (far point) --------------------
    // Initialized with the near solution: converges in 1-2 iterations.
    double lon_far = lon_near;
    double lat_far = lat_near;
    rfm_inverse_newton(col_pix, row_pix, min_alt,
                       s_cnum_row, s_cden_row, s_cnum_col, s_cden_col,
                       lon_off, lat_off, alt_off,
                       lon_scl, lat_scl, alt_scl,
                       col_off, row_off,
                       col_scl, row_scl,
                       lon_far, lat_far);
    double xf, yf;
    latlon_to_utm(lat_far, lon_far, xf, yf);
    const double zf = min_alt;

    // ---- 5. UTM normalization and unit direction ---------------------------
    const double dx = xf - xn;
    const double dy = yf - yn;
    const double dz = zf - zn;
    const double inv_norm = rsqrt(dx * dx + dy * dy + dz * dz);

    rays_o_normalised[tid * 3 + 0] = (float)((xn - cx) / rx);
    rays_o_normalised[tid * 3 + 1] = (float)((yn - cy) / ry);
    rays_o_normalised[tid * 3 + 2] = (float)((zn - cz) / rz);

    rays_d_normalised[tid * 3 + 0] = (float)(dx * inv_norm);
    rays_d_normalised[tid * 3 + 1] = (float)(dy * inv_norm);
    rays_d_normalised[tid * 3 + 2] = (float)(dz * inv_norm);
}

}  // namespace device
}  // namespace



// =====================================================================
std::vector<torch::Tensor> normalize_utm_rays_from_xyalt(
    const torch::Tensor& rpc_coefrow_num,   // [n_cameras, 20] float64
    const torch::Tensor& rpc_coefrow_den,
    const torch::Tensor& rpc_coefcol_num,
    const torch::Tensor& rpc_coefcol_den,
    const torch::Tensor& row_offset,        // [n_cameras] float64
    const torch::Tensor& col_offset,
    const torch::Tensor& lat_offset,
    const torch::Tensor& lon_offset,
    const torch::Tensor& alt_offset,
    const torch::Tensor& row_scale,
    const torch::Tensor& col_scale,
    const torch::Tensor& lat_scale,
    const torch::Tensor& lon_scale,
    const torch::Tensor& alt_scale,
    const torch::Tensor& utm_center,        // [3] float64
    const torch::Tensor& utm_range,         // [3] float64
    const torch::Tensor& cols,              // [n_rays] float64
    const torch::Tensor& rows,              // [n_rays] float64
    const torch::Tensor& camera_ids,        // [n_rays] int32
    const int min_alt,
    const int max_alt)
{
    DEVICE_GUARD(rpc_coefrow_num);
    CHECK_INPUT(rpc_coefrow_num);
    CHECK_INPUT(cols);

    const int32_t n_rays = cols.size(0);
    if (n_rays == 0) {
        auto opts32 = rpc_coefrow_num.options().dtype(torch::kFloat32);
        return {torch::empty({0, 3}, opts32), torch::empty({0, 3}, opts32)};
    }

    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

    // 128 threads per block; 720 bytes of shared memory per block.
    constexpr int THREADS_PER_BLOCK = THREADS;
    const int blocks = (n_rays + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    auto opts32 = rpc_coefrow_num.options().dtype(torch::kFloat32);
    torch::Tensor rays_o = torch::empty({n_rays, 3}, opts32);
    torch::Tensor rays_d = torch::empty({n_rays, 3}, opts32);

    device::rpc_rays_fused_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
        n_rays,
        rpc_coefrow_num.data_ptr<double>(),
        rpc_coefrow_den.data_ptr<double>(),
        rpc_coefcol_num.data_ptr<double>(),
        rpc_coefcol_den.data_ptr<double>(),
        row_offset.data_ptr<double>(),
        col_offset.data_ptr<double>(),
        lat_offset.data_ptr<double>(),
        lon_offset.data_ptr<double>(),
        alt_offset.data_ptr<double>(),
        row_scale.data_ptr<double>(),
        col_scale.data_ptr<double>(),
        lat_scale.data_ptr<double>(),
        lon_scale.data_ptr<double>(),
        alt_scale.data_ptr<double>(),
        cols.data_ptr<double>(),
        rows.data_ptr<double>(),
        camera_ids.data_ptr<int32_t>(),
        utm_center.data_ptr<double>(),
        utm_range.data_ptr<double>(),
        (double)min_alt,
        (double)max_alt,
        rays_o.data_ptr<float>(),
        rays_d.data_ptr<float>()
    );

    AT_CUDA_CHECK(cudaGetLastError());

    return {rays_o, rays_d};
}
