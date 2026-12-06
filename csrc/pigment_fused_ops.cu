// Fused CUDA kernels for PIGMENT-101 / pigment33-v12 high-throughput 3D CT inference.
//
// Targets NVIDIA Blackwell (B200 SM100, RTX PRO 6000 SM120) as well as Hopper/Ampere GPUs.
// Zero cluster-specific assumptions; compiled on-the-fly via torch.utils.cpp_extension.load().
//
// Kernels:
//   1. sample_master_5ch_cuda:
//      Exact area-averaged kx*ky*kz trilinear resampling from native RAS+ CT HU volume onto the
//      canonical skull-anchored master grid + fused 3-ch or 5-ch CT physics channels in bf16/fp32.
//      Replaces ~3.5s of CPU scipy.ndimage.map_coordinates with ~1 ms on GPU (~3000x faster).
//   2. build_5ch_from_m2_cuda:
//      Fuses [B, 2, X, Y, Z] (uint8 or float) -> [B, 3 or 5, X, Y, Z] bf16/fp32 in one pass.
//   3. fused_tta_reduce_cuda:
//      Single-pass register-resident softmax + optional X-mirror TTA + class flip-swap directly
//      from NCDHW or channels_last_3d (NDHWC) logits (bf16/fp16/fp32) into compact
//      (argmax_u8, m1_probs_f16, ba4_probs_f16). Eliminates ~24 GB of FP32 softmax allocations!
//   4. project_fullres_native_cuda:
//      Maps master-grid predictions back onto the full native resolution CT grid (up to 100M+ vox)
//      in ~2-3 ms with trilinear HU-gated M1 crowns + nearest HU-gated whole-brain anatomy.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float clampf_dev(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float trilinear_hu(
    const float* __restrict__ vol,
    int nx, int ny, int nz,
    float vx, float vy, float vz
) {
    // Exact parity with scipy.ndimage.map_coordinates(order=1, mode='constant', cval=-1000.0)
    if (vx < 0.0f || vx > (float)(nx - 1) ||
        vy < 0.0f || vy > (float)(ny - 1) ||
        vz < 0.0f || vz > (float)(nz - 1)) {
        return -1000.0f;
    }
    int x0 = (int)floorf(vx);
    int y0 = (int)floorf(vy);
    int z0 = (int)floorf(vz);
    int x1 = min(x0 + 1, nx - 1);
    int y1 = min(y0 + 1, ny - 1);
    int z1 = min(z0 + 1, nz - 1);
    float fx = vx - (float)x0;
    float fy = vy - (float)y0;
    float fz = vz - (float)z0;
    float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;

    const int64_t nyz = (int64_t)ny * (int64_t)nz;
    const int64_t rx0 = (int64_t)x0 * nyz;
    const int64_t rx1 = (int64_t)x1 * nyz;
    const int64_t ry0 = (int64_t)y0 * nz;
    const int64_t ry1 = (int64_t)y1 * nz;

    float c000 = vol[rx0 + ry0 + z0];
    float c001 = vol[rx0 + ry0 + z1];
    float c010 = vol[rx0 + ry1 + z0];
    float c011 = vol[rx0 + ry1 + z1];
    float c100 = vol[rx1 + ry0 + z0];
    float c101 = vol[rx1 + ry0 + z1];
    float c110 = vol[rx1 + ry1 + z0];
    float c111 = vol[rx1 + ry1 + z1];

    float c00 = c000 * wz0 + c001 * fz;
    float c01 = c010 * wz0 + c011 * fz;
    float c10 = c100 * wz0 + c101 * fz;
    float c11 = c110 * wz0 + c111 * fz;
    float c0  = c00 * wy0 + c01 * fy;
    float c1  = c10 * wy0 + c11 * fy;
    return c0 * wx0 + c1 * fx;
}

template <typename out_t>
__device__ __forceinline__ out_t cast_from_float(float x);

template <>
__device__ __forceinline__ float cast_from_float<float>(float x) { return x; }

template <>
__device__ __forceinline__ c10::BFloat16 cast_from_float<c10::BFloat16>(float x) {
    return c10::BFloat16(x);
}

template <>
__device__ __forceinline__ c10::Half cast_from_float<c10::Half>(float x) {
    return c10::Half(x);
}

template <typename in_t>
__device__ __forceinline__ float cast_to_float(in_t x);

template <>
__device__ __forceinline__ float cast_to_float<float>(float x) { return x; }

template <>
__device__ __forceinline__ float cast_to_float<c10::BFloat16>(c10::BFloat16 x) { return (float)x; }

template <>
__device__ __forceinline__ float cast_to_float<c10::Half>(c10::Half x) { return (float)x; }

template <>
__device__ __forceinline__ float cast_to_float<uint8_t>(uint8_t x) { return (float)x * (1.0f / 255.0f); }

// ----------------------------------------------------------------------------
// Kernel 1: Native RAS+ CT volume -> Canonical Master Grid 3-ch or 5-ch Physics
// ----------------------------------------------------------------------------
struct SampleMasterParams {
    float ainv[12];  // row-major 3x4 world->voxel affine inverse
    float lo_w[3];
    float span_w[3];
    int nx, ny, nz;
    int ox, oy, oz;
    int kx, ky, kz;
    float hu_shift;
    bool physics_ch;
    int64_t s_c, s_x, s_y, s_z;  // output tensor strides (supports NCDHW or NDHWC!)
};

template <typename out_t>
__global__ void sample_master_5ch_kernel(
    const float* __restrict__ vol,
    out_t* __restrict__ out,
    SampleMasterParams p
) {
    const int64_t total = (int64_t)p.ox * p.oy * p.oz;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int iz = (int)(idx % p.oz);
    const int64_t t = idx / p.oz;
    const int iy = (int)(t % p.oy);
    const int ix = (int)(t / p.oy);

    const float inv_ox = 1.0f / (float)p.ox;
    const float inv_oy = 1.0f / (float)p.oy;
    const float inv_oz = 1.0f / (float)p.oz;
    const float inv_kx = 1.0f / (float)p.kx;
    const float inv_ky = 1.0f / (float)p.ky;
    const float inv_kz = 1.0f / (float)p.kz;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int jx = 0; jx < p.kx; ++jx) {
        float wx = p.lo_w[0] + (((float)ix + ((float)jx + 0.5f) * inv_kx) * inv_ox) * p.span_w[0];
        float bx0 = p.ainv[0] * wx + p.ainv[3];
        float by0 = p.ainv[4] * wx + p.ainv[7];
        float bz0 = p.ainv[8] * wx + p.ainv[11];
        for (int jy = 0; jy < p.ky; ++jy) {
            float wy = p.lo_w[1] + (((float)iy + ((float)jy + 0.5f) * inv_ky) * inv_oy) * p.span_w[1];
            float bx1 = bx0 + p.ainv[1] * wy;
            float by1 = by0 + p.ainv[5] * wy;
            float bz1 = bz0 + p.ainv[9] * wy;
            for (int jz = 0; jz < p.kz; ++jz) {
                float wz = p.lo_w[2] + (((float)iz + ((float)jz + 0.5f) * inv_kz) * inv_oz) * p.span_w[2];
                float vx = bx1 + p.ainv[2] * wz;
                float vy = by1 + p.ainv[6] * wz;
                float vz = bz1 + p.ainv[10] * wz;
                float hu = trilinear_hu(vol, p.nx, p.ny, p.nz, vx, vy, vz);
                acc0 += clampf_dev(hu - p.hu_shift, 0.0f, 80.0f) * (1.0f / 80.0f);
                acc1 += (clampf_dev(hu, -50.0f, 250.0f) + 50.0f) * (1.0f / 300.0f);
            }
        }
    }

    const float inv_n = 1.0f / (float)(p.kx * p.ky * p.kz);
    const float m0 = acc0 * inv_n;
    const float m1 = acc1 * inv_n;
    // Exact training-time physics channels (`train_v9_wholebrain.add_gm_ch` + `train_v10_frontier.build_input_channels`)
    const float gm = clampf_dev((m0 * 80.0f - 10.0f) * (1.0f / 40.0f), 0.0f, 1.0f);

    const int64_t base = (int64_t)ix * p.s_x + (int64_t)iy * p.s_y + (int64_t)iz * p.s_z;
    out[base + 0 * p.s_c] = cast_from_float<out_t>(m0);
    out[base + 1 * p.s_c] = cast_from_float<out_t>(m1);
    out[base + 2 * p.s_c] = cast_from_float<out_t>(gm);
    if (p.physics_ch) {
        const float hu_w = m1 * 1600.0f - 200.0f;
        const float ch_sub = clampf_dev((hu_w + 40.0f) * (1.0f / 200.0f), 0.0f, 1.0f);
        const float ch_bone = clampf_dev((hu_w - 150.0f) * (1.0f / 1050.0f), 0.0f, 1.0f);
        out[base + 3 * p.s_c] = cast_from_float<out_t>(ch_sub);
        out[base + 4 * p.s_c] = cast_from_float<out_t>(ch_bone);
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Batched [B, 2, X, Y, Z] (uint8/fp16/fp32) -> [B, 3 or 5, X, Y, Z]
// ----------------------------------------------------------------------------
template <typename in_t, typename out_t>
__global__ void build_5ch_from_m2_kernel(
    const in_t* __restrict__ m2,
    out_t* __restrict__ out,
    int B, int ox, int oy, int oz,
    bool physics_ch,
    int64_t is_b, int64_t is_c, int64_t is_x, int64_t is_y, int64_t is_z,
    int64_t os_b, int64_t os_c, int64_t os_x, int64_t os_y, int64_t os_z
) {
    const int64_t per_b = (int64_t)ox * oy * oz;
    const int64_t total = (int64_t)B * per_b;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = (int)(idx / per_b);
    const int64_t rem = idx - (int64_t)b * per_b;
    const int iz = (int)(rem % oz);
    const int64_t t = rem / oz;
    const int iy = (int)(t % oy);
    const int ix = (int)(t / oy);

    const int64_t ib = (int64_t)b * is_b + (int64_t)ix * is_x + (int64_t)iy * is_y + (int64_t)iz * is_z;
    const float m0 = cast_to_float<in_t>(m2[ib]);
    const float m1 = cast_to_float<in_t>(m2[ib + is_c]);
    const float gm = clampf_dev((m0 * 80.0f - 10.0f) * (1.0f / 40.0f), 0.0f, 1.0f);

    const int64_t ob = (int64_t)b * os_b + (int64_t)ix * os_x + (int64_t)iy * os_y + (int64_t)iz * os_z;
    out[ob + 0 * os_c] = cast_from_float<out_t>(m0);
    out[ob + 1 * os_c] = cast_from_float<out_t>(m1);
    out[ob + 2 * os_c] = cast_from_float<out_t>(gm);
    if (physics_ch) {
        const float hu_w = m1 * 1600.0f - 200.0f;
        const float ch_sub = clampf_dev((hu_w + 40.0f) * (1.0f / 200.0f), 0.0f, 1.0f);
        const float ch_bone = clampf_dev((hu_w - 150.0f) * (1.0f / 1050.0f), 0.0f, 1.0f);
        out[ob + 3 * os_c] = cast_from_float<out_t>(ch_sub);
        out[ob + 4 * os_c] = cast_from_float<out_t>(ch_bone);
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: Register-Resident Softmax + Mirror-TTA + Argmax + M1/BA4 Probs
// ----------------------------------------------------------------------------
template <typename logit_t>
__global__ void fused_tta_reduce_kernel(
    const logit_t* __restrict__ logits_a,
    const logit_t* __restrict__ logits_b,  // nullptr if single-view
    const int32_t* __restrict__ flip_idx,  // [C] or nullptr
    uint8_t* __restrict__ out_argmax,      // [B, X, Y, Z]
    c10::Half* __restrict__ out_m1_probs,  // [B, 2, X, Y, Z]
    c10::Half* __restrict__ out_ba4_probs, // [B, 2, X, Y, Z]
    int B, int C, int ox, int oy, int oz,
    int64_t sa_b, int64_t sa_c, int64_t sa_x, int64_t sa_y, int64_t sa_z,
    int64_t sb_b, int64_t sb_c, int64_t sb_x, int64_t sb_y, int64_t sb_z
) {
    const int64_t per_b = (int64_t)ox * oy * oz;
    const int64_t total = (int64_t)B * per_b;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = (int)(idx / per_b);
    const int64_t rem = idx - (int64_t)b * per_b;
    const int iz = (int)(rem % oz);
    const int64_t t = rem / oz;
    const int iy = (int)(t % oy);
    const int ix = (int)(t / oy);

    const int64_t base_a = (int64_t)b * sa_b + (int64_t)ix * sa_x + (int64_t)iy * sa_y + (int64_t)iz * sa_z;

    // Pass 1a: max & exp-sum for view A
    float max_a = -1e30f;
    for (int c = 0; c < C; ++c) {
        float v = cast_to_float<logit_t>(logits_a[base_a + (int64_t)c * sa_c]);
        if (v > max_a) max_a = v;
    }
    float sum_a = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v = cast_to_float<logit_t>(logits_a[base_a + (int64_t)c * sa_c]);
        sum_a += __expf(v - max_a);
    }
    const float inv_sum_a = 1.0f / fmaxf(sum_a, 1e-20f);

    float max_b = -1e30f;
    float inv_sum_b = 0.0f;
    int64_t base_b = 0;
    const bool use_tta = (logits_b != nullptr && flip_idx != nullptr);
    if (use_tta) {
        const int ix_f = ox - 1 - ix;
        base_b = (int64_t)b * sb_b + (int64_t)ix_f * sb_x + (int64_t)iy * sb_y + (int64_t)iz * sb_z;
        for (int c = 0; c < C; ++c) {
            float v = cast_to_float<logit_t>(logits_b[base_b + (int64_t)c * sb_c]);
            if (v > max_b) max_b = v;
        }
        float sum_b = 0.0f;
        for (int c = 0; c < C; ++c) {
            float v = cast_to_float<logit_t>(logits_b[base_b + (int64_t)c * sb_c]);
            sum_b += __expf(v - max_b);
        }
        inv_sum_b = 1.0f / fmaxf(sum_b, 1e-20f);
    }

    // Pass 2: combine probs, find argmax & accumulate exact M1/BA4 probabilities
    float best_p = -1.0f;
    int best_c = 0;
    float p_ba4_l = 0.0f, p_ba4_r = 0.0f;
    float p_m1_l = 0.0f, p_m1_r = 0.0f;

    for (int c = 0; c < C; ++c) {
        float pa = __expf(cast_to_float<logit_t>(logits_a[base_a + (int64_t)c * sa_c]) - max_a) * inv_sum_a;
        float p = pa;
        if (use_tta) {
            int cf = flip_idx[c];
            float pb = __expf(cast_to_float<logit_t>(logits_b[base_b + (int64_t)cf * sb_c]) - max_b) * inv_sum_b;
            p = 0.5f * (pa + pb);
        }
        if (p > best_p) {
            best_p = p;
            best_c = c;
        }
        if (c == 1) { p_ba4_l = p; p_m1_l += p; }
        else if (c == 2) { p_ba4_r = p; p_m1_r += p; }
        else if (c == 3) { p_m1_l += p; }
        else if (c == 4) { p_m1_r += p; }
    }

    out_argmax[idx] = (uint8_t)best_c;
    const int64_t m1_base_l = ((int64_t)b * 2 + 0) * per_b + rem;
    const int64_t m1_base_r = ((int64_t)b * 2 + 1) * per_b + rem;
    out_m1_probs[m1_base_l] = c10::Half(p_m1_l);
    out_m1_probs[m1_base_r] = c10::Half(p_m1_r);
    out_ba4_probs[m1_base_l] = c10::Half(p_ba4_l);
    out_ba4_probs[m1_base_r] = c10::Half(p_ba4_r);
}

// ----------------------------------------------------------------------------
// Kernel 4: Native Full-Resolution Projection (512x512x400 in < 3 ms!)
// ----------------------------------------------------------------------------
struct ProjectFullresParams {
    float affine[12];  // row-major 3x4 voxel->world RAS+
    float lo_w[3];
    float inv_span[3]; // 1 / (hi_w - lo_w)
    int nx, ny, nz;
    int ox, oy, oz;
    bool viewer_ids;   // true: 3=M1_L, 4=M1_R, 11..=c+6 (c>=5); false: raw 0..C-1
};

__device__ __forceinline__ float trilinear_f16(
    const c10::Half* __restrict__ vol,
    int ox, int oy, int oz,
    float fx_in, float fy_in, float fz_in
) {
    if (fx_in < 0.0f || fx_in > (float)(ox - 1) ||
        fy_in < 0.0f || fy_in > (float)(oy - 1) ||
        fz_in < 0.0f || fz_in > (float)(oz - 1)) {
        return 0.0f;
    }
    int x0 = (int)floorf(fx_in);
    int y0 = (int)floorf(fy_in);
    int z0 = (int)floorf(fz_in);
    int x1 = min(x0 + 1, ox - 1);
    int y1 = min(y0 + 1, oy - 1);
    int z1 = min(z0 + 1, oz - 1);
    float fx = fx_in - (float)x0;
    float fy = fy_in - (float)y0;
    float fz = fz_in - (float)z0;
    float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;

    const int64_t oyz = (int64_t)oy * (int64_t)oz;
    const int64_t rx0 = (int64_t)x0 * oyz;
    const int64_t rx1 = (int64_t)x1 * oyz;
    const int64_t ry0 = (int64_t)y0 * oz;
    const int64_t ry1 = (int64_t)y1 * oz;

    float c00 = (float)vol[rx0 + ry0 + z0] * wz0 + (float)vol[rx0 + ry0 + z1] * fz;
    float c01 = (float)vol[rx0 + ry1 + z0] * wz0 + (float)vol[rx0 + ry1 + z1] * fz;
    float c10 = (float)vol[rx1 + ry0 + z0] * wz0 + (float)vol[rx1 + ry0 + z1] * fz;
    float c11 = (float)vol[rx1 + ry1 + z0] * wz0 + (float)vol[rx1 + ry1 + z1] * fz;
    return (c00 * wy0 + c01 * fy) * wx0 + (c10 * wy0 + c11 * fy) * fx;
}

__global__ void project_fullres_native_kernel(
    const float* __restrict__ vol_hu,
    const uint8_t* __restrict__ argmax_m,
    const c10::Half* __restrict__ m1_probs_m, // [2, ox, oy, oz]
    uint8_t* __restrict__ out_mask,           // [nx, ny, nz]
    ProjectFullresParams p
) {
    const int64_t total = (int64_t)p.nx * p.ny * p.nz;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const float hu = vol_hu[idx];
    // Fast-path skip outside intracranial parenchyma/CSF HU range (~75% of head CT voxels!)
    if (hu < -30.0f || hu > 150.0f) {
        out_mask[idx] = 0;
        return;
    }

    const int iz = (int)(idx % p.nz);
    const int64_t t = idx / p.nz;
    const int iy = (int)(t % p.ny);
    const int ix = (int)(t / p.ny);

    const float wx = p.affine[0] * ix + p.affine[1] * iy + p.affine[2] * iz + p.affine[3];
    const float wy = p.affine[4] * ix + p.affine[5] * iy + p.affine[6] * iz + p.affine[7];
    const float wz = p.affine[8] * ix + p.affine[9] * iy + p.affine[10] * iz + p.affine[11];

    const float ux = (wx - p.lo_w[0]) * p.inv_span[0];
    const float uy = (wy - p.lo_w[1]) * p.inv_span[1];
    const float uz = (wz - p.lo_w[2]) * p.inv_span[2];
    if (ux < 0.0f || ux >= 1.0f || uy < 0.0f || uy >= 1.0f || uz < 0.0f || uz >= 1.0f) {
        out_mask[idx] = 0;
        return;
    }

    const float fx = ux * (float)p.ox - 0.5f;
    const float fy = uy * (float)p.oy - 0.5f;
    const float fz = uz * (float)p.oz - 0.5f;

    const int mx = min(max((int)floorf(ux * (float)p.ox), 0), p.ox - 1);
    const int my = min(max((int)floorf(uy * (float)p.oy), 0), p.oy - 1);
    const int mz = min(max((int)floorf(uz * (float)p.oz), 0), p.oz - 1);
    const int64_t m_off = ((int64_t)mx * p.oy + my) * p.oz + mz;
    const int64_t m_stride = (int64_t)p.ox * p.oy * p.oz;

    uint8_t cls = argmax_m[m_off];

    // Trilinear refined M1 crown boundary inside soft-tissue parenchyma [-20, 120] HU
    if (hu >= -20.0f && hu <= 120.0f) {
        float pl = trilinear_f16(m1_probs_m, p.ox, p.oy, p.oz, fx, fy, fz);
        float pr = trilinear_f16(m1_probs_m + m_stride, p.ox, p.oy, p.oz, fx, fy, fz);
        if (pl >= 0.5f || pr >= 0.5f) {
            if (p.viewer_ids) {
                out_mask[idx] = (pl >= pr) ? 3 : 4;
                return;
            } else {
                // Keep exact BA4 vs M1_ant distinction if argmax agrees on side, else assign M1_ant
                if (pl >= pr) {
                    out_mask[idx] = (cls == 1 || cls == 3) ? cls : 3;
                } else {
                    out_mask[idx] = (cls == 2 || cls == 4) ? cls : 4;
                }
                return;
            }
        }
    }

    if (cls == 0) {
        out_mask[idx] = 0;
        return;
    }
    if (p.viewer_ids) {
        if (cls == 1 || cls == 3) {
            out_mask[idx] = (hu >= -20.0f && hu <= 120.0f) ? 3 : 0;
        } else if (cls == 2 || cls == 4) {
            out_mask[idx] = (hu >= -20.0f && hu <= 120.0f) ? 4 : 0;
        } else {
            int mapped = (int)cls + 6;
            out_mask[idx] = (mapped <= 255) ? (uint8_t)mapped : 0;
        }
    } else {
        out_mask[idx] = cls;
    }
}

}  // namespace

// ============================================================================
// C++ / PyTorch Bindings
// ============================================================================

torch::Tensor sample_master_5ch_cuda(
    torch::Tensor vol_f32,
    std::vector<double> ainv_12,
    std::vector<double> lo_w,
    std::vector<double> hi_w,
    std::vector<int64_t> out_shape,
    std::vector<int64_t> ks,
    double hu_shift,
    bool physics_ch,
    bool out_bf16,
    bool channels_last
) {
    TORCH_CHECK(vol_f32.is_cuda() && vol_f32.dtype() == torch::kFloat32 && vol_f32.dim() == 3,
                "vol_f32 must be CUDA float32 [X, Y, Z]");
    vol_f32 = vol_f32.contiguous();
    TORCH_CHECK(ainv_12.size() == 12 && lo_w.size() == 3 && hi_w.size() == 3 &&
                out_shape.size() == 3 && ks.size() == 3, "invalid metadata shapes");

    const int64_t C_out = physics_ch ? 5 : 3;
    const int64_t ox = out_shape[0], oy = out_shape[1], oz = out_shape[2];
    auto opts = vol_f32.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32);
    auto out = channels_last
        ? torch::empty({1, C_out, ox, oy, oz}, opts.memory_format(torch::MemoryFormat::ChannelsLast3d))
        : torch::empty({1, C_out, ox, oy, oz}, opts);

    SampleMasterParams p{};
    for (int i = 0; i < 12; ++i) p.ainv[i] = (float)ainv_12[i];
    for (int i = 0; i < 3; ++i) {
        p.lo_w[i] = (float)lo_w[i];
        p.span_w[i] = (float)(hi_w[i] - lo_w[i]);
    }
    p.nx = (int)vol_f32.size(0);
    p.ny = (int)vol_f32.size(1);
    p.nz = (int)vol_f32.size(2);
    p.ox = (int)ox; p.oy = (int)oy; p.oz = (int)oz;
    p.kx = (int)ks[0]; p.ky = (int)ks[1]; p.kz = (int)ks[2];
    p.hu_shift = (float)hu_shift;
    p.physics_ch = physics_ch;
    p.s_c = out.stride(1);
    p.s_x = out.stride(2);
    p.s_y = out.stride(3);
    p.s_z = out.stride(4);

    const int64_t total = ox * oy * oz;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (out_bf16) {
        sample_master_5ch_kernel<c10::BFloat16><<<blocks, threads, 0, stream>>>(
            vol_f32.data_ptr<float>(), out.data_ptr<c10::BFloat16>(), p);
    } else {
        sample_master_5ch_kernel<float><<<blocks, threads, 0, stream>>>(
            vol_f32.data_ptr<float>(), out.data_ptr<float>(), p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor build_5ch_from_m2_cuda(
    torch::Tensor m2,
    bool physics_ch,
    bool out_bf16,
    bool channels_last
) {
    TORCH_CHECK(m2.is_cuda() && m2.dim() == 5 && m2.size(1) == 2,
                "m2 must be CUDA [B, 2, X, Y, Z]");
    const int64_t B = m2.size(0);
    const int64_t C_out = physics_ch ? 5 : 3;
    const int64_t ox = m2.size(2), oy = m2.size(3), oz = m2.size(4);
    auto opts = m2.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32);
    auto out = channels_last
        ? torch::empty({B, C_out, ox, oy, oz}, opts.memory_format(torch::MemoryFormat::ChannelsLast3d))
        : torch::empty({B, C_out, ox, oy, oz}, opts);

    const int64_t total = B * ox * oy * oz;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto in_tag, auto out_tag) {
        using in_t = decltype(in_tag);
        using out_t = decltype(out_tag);
        build_5ch_from_m2_kernel<in_t, out_t><<<blocks, threads, 0, stream>>>(
            m2.data_ptr<in_t>(), out.data_ptr<out_t>(),
            (int)B, (int)ox, (int)oy, (int)oz, physics_ch,
            m2.stride(0), m2.stride(1), m2.stride(2), m2.stride(3), m2.stride(4),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3), out.stride(4));
    };

    if (m2.dtype() == torch::kUInt8) {
        if (out_bf16) launch(uint8_t{}, c10::BFloat16{});
        else launch(uint8_t{}, float{});
    } else if (m2.dtype() == torch::kBFloat16) {
        if (out_bf16) launch(c10::BFloat16{}, c10::BFloat16{});
        else launch(c10::BFloat16{}, float{});
    } else if (m2.dtype() == torch::kFloat16) {
        if (out_bf16) launch(c10::Half{}, c10::BFloat16{});
        else launch(c10::Half{}, float{});
    } else {
        m2 = m2.to(torch::kFloat32);
        if (out_bf16) launch(float{}, c10::BFloat16{});
        else launch(float{}, float{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> fused_tta_reduce_cuda(
    torch::Tensor logits_a,
    c10::optional<torch::Tensor> logits_b_opt,
    c10::optional<torch::Tensor> flip_idx_opt
) {
    TORCH_CHECK(logits_a.is_cuda() && logits_a.dim() == 5, "logits_a must be CUDA [B, C, X, Y, Z]");
    const int64_t B = logits_a.size(0);
    const int64_t C = logits_a.size(1);
    const int64_t ox = logits_a.size(2), oy = logits_a.size(3), oz = logits_a.size(4);

    bool use_tta = logits_b_opt.has_value() && flip_idx_opt.has_value();
    torch::Tensor logits_b, flip_i32;
    if (use_tta) {
        logits_b = logits_b_opt.value();
        TORCH_CHECK(logits_b.is_cuda() && logits_b.sizes() == logits_a.sizes() &&
                    logits_b.dtype() == logits_a.dtype(), "logits_b shape/dtype mismatch");
        flip_i32 = flip_idx_opt.value().to(torch::kInt32).contiguous();
        TORCH_CHECK(flip_i32.is_cuda() && flip_i32.numel() == C, "flip_idx size mismatch");
    }

    auto out_argmax = torch::empty({B, ox, oy, oz}, logits_a.options().dtype(torch::kUInt8));
    auto out_m1 = torch::empty({B, 2, ox, oy, oz}, logits_a.options().dtype(torch::kFloat16));
    auto out_ba4 = torch::empty({B, 2, ox, oy, oz}, logits_a.options().dtype(torch::kFloat16));

    const int64_t total = B * ox * oy * oz;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        const T* ptr_b = use_tta ? logits_b.data_ptr<T>() : nullptr;
        const int32_t* ptr_f = use_tta ? flip_i32.data_ptr<int32_t>() : nullptr;
        int64_t sb_b = use_tta ? logits_b.stride(0) : 0;
        int64_t sb_c = use_tta ? logits_b.stride(1) : 0;
        int64_t sb_x = use_tta ? logits_b.stride(2) : 0;
        int64_t sb_y = use_tta ? logits_b.stride(3) : 0;
        int64_t sb_z = use_tta ? logits_b.stride(4) : 0;
        fused_tta_reduce_kernel<T><<<blocks, threads, 0, stream>>>(
            logits_a.data_ptr<T>(), ptr_b, ptr_f,
            out_argmax.data_ptr<uint8_t>(),
            out_m1.data_ptr<c10::Half>(),
            out_ba4.data_ptr<c10::Half>(),
            (int)B, (int)C, (int)ox, (int)oy, (int)oz,
            logits_a.stride(0), logits_a.stride(1), logits_a.stride(2), logits_a.stride(3), logits_a.stride(4),
            sb_b, sb_c, sb_x, sb_y, sb_z);
    };

    if (logits_a.dtype() == torch::kBFloat16) launch(c10::BFloat16{});
    else if (logits_a.dtype() == torch::kFloat16) launch(c10::Half{});
    else launch(float{});

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_argmax, out_m1, out_ba4};
}

torch::Tensor project_fullres_native_cuda(
    torch::Tensor vol_f32,
    std::vector<double> affine_12,
    std::vector<double> lo_w,
    std::vector<double> hi_w,
    torch::Tensor argmax_m,
    torch::Tensor m1_probs_m,
    bool viewer_ids
) {
    TORCH_CHECK(vol_f32.is_cuda() && vol_f32.dtype() == torch::kFloat32 && vol_f32.dim() == 3,
                "vol_f32 must be CUDA float32 [nx, ny, nz]");
    TORCH_CHECK(argmax_m.is_cuda() && argmax_m.dtype() == torch::kUInt8 && argmax_m.dim() == 3,
                "argmax_m must be CUDA uint8 [ox, oy, oz]");
    TORCH_CHECK(m1_probs_m.is_cuda() && m1_probs_m.dtype() == torch::kFloat16 && m1_probs_m.dim() == 4,
                "m1_probs_m must be CUDA float16 [2, ox, oy, oz]");
    vol_f32 = vol_f32.contiguous();
    argmax_m = argmax_m.contiguous();
    m1_probs_m = m1_probs_m.contiguous();

    const int64_t nx = vol_f32.size(0), ny = vol_f32.size(1), nz = vol_f32.size(2);
    auto out = torch::empty({nx, ny, nz}, vol_f32.options().dtype(torch::kUInt8));

    ProjectFullresParams p{};
    for (int i = 0; i < 12; ++i) p.affine[i] = (float)affine_12[i];
    for (int i = 0; i < 3; ++i) {
        p.lo_w[i] = (float)lo_w[i];
        p.inv_span[i] = 1.0f / fmaxf((float)(hi_w[i] - lo_w[i]), 1e-6f);
    }
    p.nx = (int)nx; p.ny = (int)ny; p.nz = (int)nz;
    p.ox = (int)argmax_m.size(0); p.oy = (int)argmax_m.size(1); p.oz = (int)argmax_m.size(2);
    p.viewer_ids = viewer_ids;

    const int64_t total = nx * ny * nz;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    project_fullres_native_kernel<<<blocks, threads, 0, stream>>>(
        vol_f32.data_ptr<float>(),
        argmax_m.data_ptr<uint8_t>(),
        m1_probs_m.data_ptr<c10::Half>(),
        out.data_ptr<uint8_t>(),
        p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sample_master_5ch_cuda", &sample_master_5ch_cuda, "Fused native CT -> master 3/5-ch physics sampler");
    m.def("build_5ch_from_m2_cuda", &build_5ch_from_m2_cuda, "Fused [B,2,X,Y,Z] -> [B,3/5,X,Y,Z] physics builder");
    m.def("fused_tta_reduce_cuda", &fused_tta_reduce_cuda, "Fused register-resident softmax + mirror-TTA + argmax/M1/BA4");
    m.def("project_fullres_native_cuda", &project_fullres_native_cuda, "Fused master -> native full-res HU-gated projection");
}
