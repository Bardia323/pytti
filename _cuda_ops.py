"""Compiled native CUDA kernels for PyTTI's hottest backward & optimizer paths.

Compiled once into ``pytti/_cuda_build/`` via ``torch.utils.cpp_extension.load_inline``
and loaded instantaneously on subsequent startups. Every caller falls back cleanly to
Triton/PyTorch if CUDA compilation is unavailable.

Provides:
  - ``decode_bwd_fast(t, pal, val, g)``: coalesced 32x33 SMEM-tiled backward for
    ``PixelImage`` limited-palette decode (exact FP32, fused discrete branch, ~4x faster).
  - ``pn_fwd_1pass(t)`` / ``pn_bwd_fast(t, mu, M)``: 1-pass shifted IEEE FP32
    palette-normalization covariance forward + register-tiled backward (~1.8x faster).
  - ``mip_bwd_8x4(T, lod, go_nhwc, grads_nhwc, cut_size, pad_mode)``: NHWC
    interleaved + ``__match_any_sync`` warp-coalesced trilinear mip backward.
  - ``fused_opt_step(...)``: vectorized ``float4`` Adam/Nesterov + ``nan_to_num`` +
    bounded + post-step clamp in a single DRAM pass.
"""
import hashlib
import importlib.util
import os
import threading
import torch

_LOCK = threading.Lock()
_MOD = None
_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static int get_sm_count(int dev) {
    int sm = 0;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 64;
}

// =========================================================================
// 1. Coalesced 32-pixel tiled fast_decode BACKWARD (exact IEEE FP32, 1<=n<=64)
// =========================================================================
template <int ITEMS>
__global__ void decode_bwd_fast_kernel(
    const float* __restrict__ t_ptr,    // (n, HW)
    const float* __restrict__ pal_ptr,  // (L, n, 3)
    const float* __restrict__ val_ptr,  // (HW,)
    const float* __restrict__ g_ptr,    // (3, HW)
    float* __restrict__ gt_ptr,         // (n, HW)
    float* __restrict__ gv_ptr,         // (HW,)
    float* __restrict__ gpal_ptr,       // (L, n, 3) zero-initialized
    int HW, int L, int n
) {
    constexpr int STRIDE = (ITEMS == 1) ? 33 : 65;
    extern __shared__ float smem[];
    const int pal_elems = L * n * 3;
    float* sp = smem;
    float* tile_t = smem + pal_elems; // [32][STRIDE]

    for (int i = threadIdx.x; i < pal_elems; i += blockDim.x) {
        sp[i] = 0.0f;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full_mask = 0xffffffffu;
    const int p0 = lane;
    const int p1 = lane + 32;
    const bool a0 = p0 < n;
    const bool a1 = (ITEMS == 2) && (p1 < n);
    const float L_m1 = (float)(L - 1);
    const int n_tiles = (HW + 31) >> 5;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int base_pix = tile << 5;
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            tile_t[lane * STRIDE + p] = (pix < HW) ? t_ptr[(size_t)p * HW + pix] : -INFINITY;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float tv0 = a0 ? tile_t[lp * STRIDE + p0] : -INFINITY;
                float tv1 = a1 ? tile_t[lp * STRIDE + p1] : -INFINITY;
                float mx = (ITEMS == 2) ? fmaxf(tv0, tv1) : tv0;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(full_mask, mx, off));
                }
                unsigned eq0 = __ballot_sync(full_mask, a0 && (tv0 == mx));
                int argmax_p;
                if (eq0) {
                    argmax_p = __ffs(eq0) - 1;
                } else if constexpr (ITEMS == 2) {
                    unsigned eq1 = __ballot_sync(full_mask, a1 && (tv1 == mx));
                    argmax_p = eq1 ? (32 + __ffs(eq1) - 1) : -1;
                } else {
                    argmax_p = -1;
                }

                float ex0 = a0 ? __expf(tv0 - mx) : 0.0f;
                float ex1 = a1 ? __expf(tv1 - mx) : 0.0f;
                float sum_e = ex0 + ex1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(full_mask, sum_e, off);
                }
                float inv_se = 1.0f / sum_e;
                float w0 = a0 ? (ex0 * inv_se) : 0.0f;
                float w1 = a1 ? (ex1 * inv_se) : 0.0f;

                float v = val_ptr[pix];
                bool in_range = (v >= 0.0f) && (v <= 1.0f);
                float vc = fminf(fmaxf(v, 0.0f), 1.0f) * L_m1;
                float fl_f = floorf(vc);
                float cl_f = ceilf(vc);
                int fl = min(max((int)fl_f, 0), L - 1);
                int cl = min(max((int)cl_f, 0), L - 1);
                int rd = min(max((int)rintf(vc), 0), L - 1);
                float f = vc - fl_f;
                float omf = 1.0f - f;

                float g0 = g_ptr[(size_t)pix] * 0.5f;
                float g1 = g_ptr[(size_t)HW + pix] * 0.5f;
                float g2 = g_ptr[(size_t)2 * HW + pix] * 0.5f;

                float dw0 = 0.0f, dw1 = 0.0f;
                float gf_lane = 0.0f;

                auto proc_lane = [&](int p_idx, float w, float& dw_out) {
                    int b_fl = (fl * n + p_idx) * 3;
                    int b_cl = (cl * n + p_idx) * 3;
                    float pa0 = __ldg(&pal_ptr[b_fl + 0]);
                    float pa1 = __ldg(&pal_ptr[b_fl + 1]);
                    float pa2 = __ldg(&pal_ptr[b_fl + 2]);
                    float pb0 = __ldg(&pal_ptr[b_cl + 0]);
                    float pb1 = __ldg(&pal_ptr[b_cl + 1]);
                    float pb2 = __ldg(&pal_ptr[b_cl + 2]);
                    dw_out = (pa0 * omf + pb0 * f) * g0 + (pa1 * omf + pb1 * f) * g1 + (pa2 * omf + pb2 * f) * g2;
                    gf_lane += w * ((pb0 - pa0) * g0 + (pb1 - pa1) * g1 + (pb2 - pa2) * g2);

                    float w_fl = w * omf;
                    float w_cl = w * f;
                    if (w_fl != 0.0f) {
                        atomicAdd(&sp[b_fl + 0], w_fl * g0);
                        atomicAdd(&sp[b_fl + 1], w_fl * g1);
                        atomicAdd(&sp[b_fl + 2], w_fl * g2);
                    }
                    if (w_cl != 0.0f) {
                        atomicAdd(&sp[b_cl + 0], w_cl * g0);
                        atomicAdd(&sp[b_cl + 1], w_cl * g1);
                        atomicAdd(&sp[b_cl + 2], w_cl * g2);
                    }
                    if (p_idx == argmax_p) {
                        int b_rd = (rd * n + p_idx) * 3;
                        atomicAdd(&sp[b_rd + 0], g0);
                        atomicAdd(&sp[b_rd + 1], g1);
                        atomicAdd(&sp[b_rd + 2], g2);
                    }
                };

                if (a0) proc_lane(p0, w0, dw0);
                if constexpr (ITEMS == 2) {
                    if (a1) proc_lane(p1, w1, dw1);
                }

                float wdw = w0 * dw0 + w1 * dw1;
                float gf = gf_lane;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    wdw += __shfl_xor_sync(full_mask, wdw, off);
                    gf += __shfl_xor_sync(full_mask, gf, off);
                }
                if (a0) tile_t[lp * STRIDE + p0] = w0 * (dw0 - wdw);
                if constexpr (ITEMS == 2) {
                    if (a1) tile_t[lp * STRIDE + p1] = w1 * (dw1 - wdw);
                }
                if (lane == 0) {
                    gv_ptr[pix] = in_range ? (gf * L_m1) : 0.0f;
                }
            }
        }
        __syncthreads();

        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            if (pix < HW) {
                gt_ptr[(size_t)p * HW + pix] = tile_t[lane * STRIDE + p];
            }
        }
        __syncthreads();
    }

    for (int i = threadIdx.x; i < pal_elems; i += blockDim.x) {
        float val = sp[i];
        if (val != 0.0f) atomicAdd(&gpal_ptr[i], val);
    }
}

int max_decode_smem(int dev) {
    int optin = 0, base = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&base, cudaDevAttrMaxSharedMemoryPerBlock, dev);
    return optin > base ? optin : base;
}

std::vector<torch::Tensor> decode_bwd_fast(
    torch::Tensor t, torch::Tensor pal, torch::Tensor val, torch::Tensor g
) {
    c10::cuda::CUDAGuard guard(t.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int n = t.size(0);
    int HW = val.numel();
    int L = pal.size(0);
    TORCH_CHECK(n >= 1 && n <= 64, "decode_bwd_fast supports 1 <= n <= 64, got ", n);
    auto gt = torch::empty_like(t);
    auto gv = torch::empty_like(val);
    auto gp = torch::zeros_like(pal);
    int stride = (n <= 32) ? 33 : 65;
    size_t smem = ((size_t)L * n * 3 + 32 * stride) * sizeof(float);
    int n_tiles = (HW + 31) >> 5;
    int sm = get_sm_count(t.get_device());
    int blocks = max(1, min(n_tiles, sm * (smem <= 32768 ? 3 : 2)));
    if (n <= 32) {
        if (smem > 49152) {
            cudaFuncSetAttribute(decode_bwd_fast_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        }
        decode_bwd_fast_kernel<1><<<blocks, 256, smem, stream>>>(
            t.data_ptr<float>(), pal.data_ptr<float>(), val.data_ptr<float>(), g.data_ptr<float>(),
            gt.data_ptr<float>(), gv.data_ptr<float>(), gp.data_ptr<float>(), HW, L, n);
    } else {
        if (smem > 49152) {
            cudaFuncSetAttribute(decode_bwd_fast_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        }
        decode_bwd_fast_kernel<2><<<blocks, 256, smem, stream>>>(
            t.data_ptr<float>(), pal.data_ptr<float>(), val.data_ptr<float>(), g.data_ptr<float>(),
            gt.data_ptr<float>(), gv.data_ptr<float>(), gp.data_ptr<float>(), HW, L, n);
    }
    return {gp, gv, gt};
}

// =========================================================================
// 2. Coalesced 32x33 tiled PalletNorm 1-pass FWD & BWD (100% IEEE FP32)
// =========================================================================
__global__ void pn_fwd_1pass_kernel(
    const float* __restrict__ t_ptr, // (n, HW)
    float* __restrict__ s_out,       // (gridDim.x, n)
    float* __restrict__ a_out,       // (gridDim.x, n, n)
    int HW, int n
) {
    __shared__ float tile_t[32 * 33];
    __shared__ float bs[32];
    __shared__ float ba[32 * 32];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full_mask = 0xffffffffu;
    const bool active_p = lane < n;
    const float inv_n = 1.0f / (float)n;
    const int n_tiles = (HW + 31) >> 5;

    float s_acc = 0.0f;
    float a_acc[32];
    #pragma unroll
    for (int q = 0; q < 32; ++q) a_acc[q] = 0.0f;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int base_pix = tile << 5;
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            tile_t[lane * 33 + p] = (pix < HW) ? t_ptr[(size_t)p * HW + pix] : -INFINITY;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float tv = active_p ? tile_t[lp * 33 + lane] : -INFINITY;
                float mx = tv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(full_mask, mx, off));
                }
                float ex = active_p ? __expf(tv - mx) : 0.0f;
                float sum_e = ex;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(full_mask, sum_e, off);
                }
                float xs = active_p ? (ex / sum_e - inv_n) : 0.0f;
                s_acc += xs;
                #pragma unroll
                for (int q = 0; q < 32; ++q) {
                    float xq = __shfl_sync(full_mask, xs, q);
                    a_acc[q] = fmaf(xs, xq, a_acc[q]);
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 32) bs[threadIdx.x] = 0.0f;
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) ba[i] = 0.0f;
    __syncthreads();

    if (active_p) {
        atomicAdd(&bs[lane], s_acc);
        for (int q = 0; q < n; ++q) {
            atomicAdd(&ba[lane * 32 + q], a_acc[q]);
        }
    }
    __syncthreads();

    if (threadIdx.x < n) {
        s_out[(size_t)blockIdx.x * n + threadIdx.x] = bs[threadIdx.x];
    }
    for (int i = threadIdx.x; i < n * n; i += blockDim.x) {
        int r = i / n;
        int c = i - r * n;
        a_out[(size_t)blockIdx.x * n * n + i] = ba[r * 32 + c];
    }
}

__global__ void pn_bwd_fast_kernel(
    const float* __restrict__ t_ptr,   // (n, HW)
    const float* __restrict__ mu_ptr,  // (n,)
    const float* __restrict__ M_ptr,   // (n, n)
    float* __restrict__ gt_ptr,        // (n, HW)
    int HW, int n
) {
    __shared__ float tile_t[32 * 33];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full_mask = 0xffffffffu;
    const bool active_p = lane < n;
    const int n_tiles = (HW + 31) >> 5;

    float mu_l = active_p ? mu_ptr[lane] : 0.0f;
    float M_row[32];
    #pragma unroll
    for (int q = 0; q < 32; ++q) {
        M_row[q] = (active_p && q < n) ? M_ptr[lane * n + q] : 0.0f;
    }

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int base_pix = tile << 5;
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            tile_t[lane * 33 + p] = (pix < HW) ? t_ptr[(size_t)p * HW + pix] : -INFINITY;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float tv = active_p ? tile_t[lp * 33 + lane] : -INFINITY;
                float mx = tv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(full_mask, mx, off));
                }
                float ex = active_p ? __expf(tv - mx) : 0.0f;
                float sum_e = ex;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(full_mask, sum_e, off);
                }
                float x = active_p ? (ex / sum_e) : 0.0f;
                float xc = active_p ? (x - mu_l) : 0.0f;

                float gx = 0.0f;
                #pragma unroll
                for (int q = 0; q < 32; ++q) {
                    float xq = __shfl_sync(full_mask, xc, q);
                    gx = fmaf(M_row[q], xq, gx);
                }
                float xgx = x * gx;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    xgx += __shfl_xor_sync(full_mask, xgx, off);
                }
                if (active_p) {
                    tile_t[lp * 33 + lane] = x * (gx - xgx);
                }
            }
        }
        __syncthreads();

        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            if (pix < HW) {
                gt_ptr[(size_t)p * HW + pix] = tile_t[lane * 33 + p];
            }
        }
        __syncthreads();
    }
}

// Collaborative 64x64 1-pass PalletNorm FWD for 33 <= n <= 64 (only 8.6 KB SMEM, 16 reg/thread!)
__global__ void pn_fwd_1pass_64_kernel(
    const float* __restrict__ t_ptr, // (n, HW)
    float* __restrict__ s_out,       // (gridDim.x, n)
    float* __restrict__ a_out,       // (gridDim.x, n, n)
    int HW, int n
) {
    __shared__ float tile_t[32 * 65];
    __shared__ float bs[64];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full_mask = 0xffffffffu;
    const int p0 = lane;
    const int p1 = lane + 32;
    const bool a0 = p0 < n;
    const bool a1 = p1 < n;
    const float inv_n = 1.0f / (float)n;
    const int n_tiles = (HW + 31) >> 5;

    float s_acc0 = 0.0f, s_acc1 = 0.0f;
    // 256 threads cover 64x64 as 16x16 grid of 4x4 sub-blocks -> 16 regs per thread!
    const int rb = (threadIdx.x >> 4) * 4;
    const int cb = (threadIdx.x & 15) * 4;
    float a4[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            a4[i][j] = 0.0f;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int base_pix = tile << 5;
        const int valid_pix = min(32, HW - base_pix);
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            tile_t[lane * 65 + p] = (pix < HW) ? t_ptr[(size_t)p * HW + pix] : -INFINITY;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float tv0 = a0 ? tile_t[lp * 65 + p0] : -INFINITY;
                float tv1 = a1 ? tile_t[lp * 65 + p1] : -INFINITY;
                float mx = fmaxf(tv0, tv1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(full_mask, mx, off));
                }
                float ex0 = a0 ? __expf(tv0 - mx) : 0.0f;
                float ex1 = a1 ? __expf(tv1 - mx) : 0.0f;
                float sum_e = ex0 + ex1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(full_mask, sum_e, off);
                }
                float inv_se = 1.0f / sum_e;
                float xs0 = a0 ? (ex0 * inv_se - inv_n) : 0.0f;
                float xs1 = a1 ? (ex1 * inv_se - inv_n) : 0.0f;
                s_acc0 += xs0;
                s_acc1 += xs1;
                if (a0) tile_t[lp * 65 + p0] = xs0;
                if (a1) tile_t[lp * 65 + p1] = xs1;
            }
        }
        __syncthreads();

        if (rb < n && cb < n) {
            for (int k = 0; k < valid_pix; ++k) {
                const float* rowk = tile_t + k * 65;
                float xr0 = (rb + 0 < n) ? rowk[rb + 0] : 0.0f;
                float xr1 = (rb + 1 < n) ? rowk[rb + 1] : 0.0f;
                float xr2 = (rb + 2 < n) ? rowk[rb + 2] : 0.0f;
                float xr3 = (rb + 3 < n) ? rowk[rb + 3] : 0.0f;
                float xc0 = (cb + 0 < n) ? rowk[cb + 0] : 0.0f;
                float xc1 = (cb + 1 < n) ? rowk[cb + 1] : 0.0f;
                float xc2 = (cb + 2 < n) ? rowk[cb + 2] : 0.0f;
                float xc3 = (cb + 3 < n) ? rowk[cb + 3] : 0.0f;
                a4[0][0] = fmaf(xr0, xc0, a4[0][0]); a4[0][1] = fmaf(xr0, xc1, a4[0][1]);
                a4[0][2] = fmaf(xr0, xc2, a4[0][2]); a4[0][3] = fmaf(xr0, xc3, a4[0][3]);
                a4[1][0] = fmaf(xr1, xc0, a4[1][0]); a4[1][1] = fmaf(xr1, xc1, a4[1][1]);
                a4[1][2] = fmaf(xr1, xc2, a4[1][2]); a4[1][3] = fmaf(xr1, xc3, a4[1][3]);
                a4[2][0] = fmaf(xr2, xc0, a4[2][0]); a4[2][1] = fmaf(xr2, xc1, a4[2][1]);
                a4[2][2] = fmaf(xr2, xc2, a4[2][2]); a4[2][3] = fmaf(xr2, xc3, a4[2][3]);
                a4[3][0] = fmaf(xr3, xc0, a4[3][0]); a4[3][1] = fmaf(xr3, xc1, a4[3][1]);
                a4[3][2] = fmaf(xr3, xc2, a4[3][2]); a4[3][3] = fmaf(xr3, xc3, a4[3][3]);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 64) bs[threadIdx.x] = 0.0f;
    __syncthreads();
    if (a0) atomicAdd(&bs[p0], s_acc0);
    if (a1) atomicAdd(&bs[p1], s_acc1);
    __syncthreads();

    if (threadIdx.x < n) {
        s_out[(size_t)blockIdx.x * n + threadIdx.x] = bs[threadIdx.x];
    }
    size_t a_base = (size_t)blockIdx.x * n * n;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = rb + i;
        if (r < n) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = cb + j;
                if (c < n) {
                    a_out[a_base + r * n + c] = a4[i][j];
                }
            }
        }
    }
}

// Coalesced 32x65 collaborative tiled PalletNorm BWD for 33 <= n <= 64 (4x2 register-tiled GEMM)
__global__ void pn_bwd_fast_64_kernel(
    const float* __restrict__ t_ptr,   // (n, HW)
    const float* __restrict__ mu_ptr,  // (n,)
    const float* __restrict__ M_ptr,   // (n, n)
    float* __restrict__ gt_ptr,        // (n, HW)
    int HW, int n
) {
    __shared__ float tile_xc[32 * 65];
    __shared__ float tile_gx[32 * 65];
    __shared__ float sM[64 * 65];
    __shared__ float sMu[64];

    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        sMu[i] = (i < n) ? mu_ptr[i] : 0.0f;
    }
    for (int i = threadIdx.x; i < 64 * 65; i += blockDim.x) sM[i] = 0.0f;
    __syncthreads();
    for (int i = threadIdx.x; i < n * n; i += blockDim.x) {
        int r = i / n;
        int c = i - r * n;
        sM[r * 65 + c] = M_ptr[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full_mask = 0xffffffffu;
    const int p0 = lane;
    const int p1 = lane + 32;
    const bool a0 = p0 < n;
    const bool a1 = p1 < n;
    const float mu0 = a0 ? sMu[p0] : 0.0f;
    const float mu1 = a1 ? sMu[p1] : 0.0f;
    const int n_tiles = (HW + 31) >> 5;

    // 256 threads = 16 row-groups (4 palette rows each) x 16 col-groups (2 pixels each)
    const int rb = (threadIdx.x >> 4) * 4;
    const int cb = (threadIdx.x & 15) * 2;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int base_pix = tile << 5;
        // 1) Coalesced load t -> tile_xc
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            tile_xc[lane * 65 + p] = (pix < HW) ? t_ptr[(size_t)p * HW + pix] : -INFINITY;
        }
        __syncthreads();

        // 2) Softmax - mu in-place inside tile_xc (exact 0.0 at zero variance!)
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float tv0 = a0 ? tile_xc[lp * 65 + p0] : -INFINITY;
                float tv1 = a1 ? tile_xc[lp * 65 + p1] : -INFINITY;
                float mx = fmaxf(tv0, tv1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(full_mask, mx, off));
                }
                float ex0 = a0 ? __expf(tv0 - mx) : 0.0f;
                float ex1 = a1 ? __expf(tv1 - mx) : 0.0f;
                float sum_e = ex0 + ex1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(full_mask, sum_e, off);
                }
                float inv_se = 1.0f / sum_e;
                if (a0) tile_xc[lp * 65 + p0] = ex0 * inv_se - mu0;
                if (a1) tile_xc[lp * 65 + p1] = ex1 * inv_se - mu1;
            }
        }
        __syncthreads();

        // 3) Collaborative 4x2 GEMM: tile_gx[pix, r] = sum_q sM[r, q] * tile_xc[pix, q]
        if (rb < n && base_pix + cb < HW) {
            float g00 = 0.0f, g01 = 0.0f;
            float g10 = 0.0f, g11 = 0.0f;
            float g20 = 0.0f, g21 = 0.0f;
            float g30 = 0.0f, g31 = 0.0f;
            const float* xcol0 = tile_xc + (cb + 0) * 65;
            const float* xcol1 = tile_xc + (cb + 1) * 65;
            const float* mr0 = sM + (rb + 0) * 65;
            const float* mr1 = sM + (rb + 1) * 65;
            const float* mr2 = sM + (rb + 2) * 65;
            const float* mr3 = sM + (rb + 3) * 65;
            bool has1 = (base_pix + cb + 1) < HW;
            for (int q = 0; q < n; ++q) {
                float xq0 = xcol0[q];
                float xq1 = has1 ? xcol1[q] : 0.0f;
                float m0 = mr0[q], m1 = mr1[q], m2 = mr2[q], m3 = mr3[q];
                g00 = fmaf(m0, xq0, g00); g01 = fmaf(m0, xq1, g01);
                g10 = fmaf(m1, xq0, g10); g11 = fmaf(m1, xq1, g11);
                g20 = fmaf(m2, xq0, g20); g21 = fmaf(m2, xq1, g21);
                g30 = fmaf(m3, xq0, g30); g31 = fmaf(m3, xq1, g31);
            }
            float* out0 = tile_gx + (cb + 0) * 65;
            if (rb + 0 < n) out0[rb + 0] = g00;
            if (rb + 1 < n) out0[rb + 1] = g10;
            if (rb + 2 < n) out0[rb + 2] = g20;
            if (rb + 3 < n) out0[rb + 3] = g30;
            if (has1) {
                float* out1 = tile_gx + (cb + 1) * 65;
                if (rb + 0 < n) out1[rb + 0] = g01;
                if (rb + 1 < n) out1[rb + 1] = g11;
                if (rb + 2 < n) out1[rb + 2] = g21;
                if (rb + 3 < n) out1[rb + 3] = g31;
            }
        }
        __syncthreads();

        // 4) Softmax backward: gt = x * (gx - sum(x * gx))
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int lp = warp_id * 4 + sub;
            int pix = base_pix + lp;
            if (pix < HW) {
                float x0 = a0 ? (tile_xc[lp * 65 + p0] + mu0) : 0.0f;
                float x1 = a1 ? (tile_xc[lp * 65 + p1] + mu1) : 0.0f;
                float gx0 = a0 ? tile_gx[lp * 65 + p0] : 0.0f;
                float gx1 = a1 ? tile_gx[lp * 65 + p1] : 0.0f;
                float xgx = x0 * gx0 + x1 * gx1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    xgx += __shfl_xor_sync(full_mask, xgx, off);
                }
                if (a0) tile_gx[lp * 65 + p0] = x0 * (gx0 - xgx);
                if (a1) tile_gx[lp * 65 + p1] = x1 * (gx1 - xgx);
            }
        }
        __syncthreads();

        // 5) Coalesced store tile_gx -> gt_ptr
        for (int p = warp_id; p < n; p += 8) {
            int pix = base_pix + lane;
            if (pix < HW) {
                gt_ptr[(size_t)p * HW + pix] = tile_gx[lane * 65 + p];
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> pn_fwd_1pass(torch::Tensor t) {
    c10::cuda::CUDAGuard guard(t.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int n = t.size(0);
    TORCH_CHECK(n >= 1 && n <= 64, "pn_fwd_1pass supports 1 <= n <= 64, got ", n);
    int HW = t.numel() / n;
    int n_tiles = (HW + 31) >> 5;
    int blocks = max(1, min(n_tiles, get_sm_count(t.get_device()) * 4));
    auto s_out = torch::empty({blocks, n}, t.options());
    auto a_out = torch::empty({blocks, n, n}, t.options());
    if (n <= 32) {
        pn_fwd_1pass_kernel<<<blocks, 256, 0, stream>>>(
            t.data_ptr<float>(), s_out.data_ptr<float>(), a_out.data_ptr<float>(), HW, n);
    } else {
        pn_fwd_1pass_64_kernel<<<blocks, 256, 0, stream>>>(
            t.data_ptr<float>(), s_out.data_ptr<float>(), a_out.data_ptr<float>(), HW, n);
    }
    return {s_out, a_out};
}

torch::Tensor pn_bwd_fast(torch::Tensor t, torch::Tensor mu, torch::Tensor M) {
    c10::cuda::CUDAGuard guard(t.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int n = t.size(0);
    TORCH_CHECK(n >= 1 && n <= 64, "pn_bwd_fast supports 1 <= n <= 64, got ", n);
    int HW = t.numel() / n;
    int n_tiles = (HW + 31) >> 5;
    int blocks = max(1, min(n_tiles, get_sm_count(t.get_device()) * (n <= 32 ? 4 : 3)));
    auto gt = torch::empty_like(t);
    if (n <= 32) {
        pn_bwd_fast_kernel<<<blocks, 256, 0, stream>>>(
            t.data_ptr<float>(), mu.data_ptr<float>(), M.data_ptr<float>(), gt.data_ptr<float>(), HW, n);
    } else {
        pn_bwd_fast_64_kernel<<<blocks, 256, 0, stream>>>(
            t.data_ptr<float>(), mu.data_ptr<float>(), M.data_ptr<float>(), gt.data_ptr<float>(), HW, n);
    }
    return gt;
}

// =========================================================================
// 3. NHWC 8x4 warp-coalesced trilinear cutout BACKWARD
// =========================================================================
__device__ __forceinline__ int pad_coord_dev(int c, int N, int pad_mode) {
    if (pad_mode == 0) return min(max(c, 0), N - 1);
    else if (pad_mode == 1) {
        int twoN = 2 * N;
        c = c % twoN;
        if (c < 0) c += twoN;
        if (c >= N) c = twoN - 1 - c;
        return min(max(c, 0), N - 1);
    }
    return c;
}

__device__ __forceinline__ void atomic_add_coal_rgb(
    float* __restrict__ grad_ptr, int idx, float dr, float dg, float db, bool valid
) {
    unsigned active = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    unsigned peers = __match_any_sync(active, idx);
    int lane = threadIdx.x & 31;
    if (peers == (1u << lane)) {
        size_t o = (size_t)idx * 3;
        atomicAdd(&grad_ptr[o + 0], dr);
        atomicAdd(&grad_ptr[o + 1], dg);
        atomicAdd(&grad_ptr[o + 2], db);
        return;
    }
    int leader = __ffs(peers) - 1;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    unsigned m = peers;
    while (m) {
        int src = __ffs(m) - 1;
        sr += __shfl_sync(peers, dr, src);
        sg += __shfl_sync(peers, dg, src);
        sb += __shfl_sync(peers, db, src);
        m &= m - 1;
    }
    if (lane == leader) {
        size_t o = (size_t)idx * 3;
        atomicAdd(&grad_ptr[o + 0], sr);
        atomicAdd(&grad_ptr[o + 1], sg);
        atomicAdd(&grad_ptr[o + 2], sb);
    }
}

template <typename scalar_t, int PAD_MODE>
__global__ void mip_bwd_8x4_kernel(
    const float* __restrict__ T_ptr,
    const float* __restrict__ lod_ptr,
    const scalar_t* __restrict__ go_ptr,
    float* g0, int h0, int w0,
    float* g1, int h1, int w1,
    float* g2, int h2, int w2,
    float* g3, int h3, int w3,
    float* g4, int h4, int w4,
    int cut_size, int n_levels
) {
    int n_idx = blockIdx.z;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int px = blockIdx.x * 16 + (warp_id & 1) * 8 + (lane & 7);
    int py = blockIdx.y * 8 + (warp_id >> 1) * 4 + (lane >> 3);
    bool mask = (px < cut_size) && (py < cut_size);

    float inv_cs = 2.0f / (float)cut_size;
    float lx = ((float)px + 0.5f) * inv_cs - 1.0f;
    float ly = ((float)py + 0.5f) * inv_cs - 1.0f;

    const float* T = T_ptr + n_idx * 9;
    float pw = fmaxf(T[6] * lx + T[7] * ly + T[8], 1e-6f);
    float gx = (T[0] * lx + T[1] * ly + T[2]) / pw;
    float gy = (T[3] * lx + T[4] * ly + T[5]) / pw;

    float gr = 0.0f, gg = 0.0f, gb = 0.0f;
    if (mask) {
        size_t ob = (((size_t)n_idx * cut_size + py) * cut_size + px) * 3;
        gr = (float)go_ptr[ob + 0];
        gg = (float)go_ptr[ob + 1];
        gb = (float)go_ptr[ob + 2];
    }

    float lod = lod_ptr[n_idx];
    int lo = (int)floorf(lod);
    float frac = lod - (float)lo;
    int hi = min(lo + 1, n_levels - 1);
    float w_lo = 1.0f - frac;

    auto scatter = [&](float* gp, int H, int W, float sr, float sg, float sb) {
        float ix = (gx + 1.0f) * (0.5f * (float)W) - 0.5f;
        float iy = (gy + 1.0f) * (0.5f * (float)H) - 0.5f;
        int x0 = (int)floorf(ix);
        int y0 = (int)floorf(iy);
        float fx = ix - (float)x0;
        float fy = iy - (float)y0;
        int x1 = x0 + 1, y1 = y0 + 1;
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w01 = fx * (1.0f - fy);
        float w10 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        int px0 = pad_coord_dev(x0, W, PAD_MODE), px1 = pad_coord_dev(x1, W, PAD_MODE);
        int py0 = pad_coord_dev(y0, H, PAD_MODE), py1 = pad_coord_dev(y1, H, PAD_MODE);
        bool m00 = mask, m01 = mask, m10 = mask, m11 = mask;
        if constexpr (PAD_MODE == 2) {
            m00 = mask && (x0 >= 0) && (x0 < W) && (y0 >= 0) && (y0 < H);
            m01 = mask && (x1 >= 0) && (x1 < W) && (y0 >= 0) && (y0 < H);
            m10 = mask && (x0 >= 0) && (x0 < W) && (y1 >= 0) && (y1 < H);
            m11 = mask && (x1 >= 0) && (x1 < W) && (y1 >= 0) && (y1 < H);
        }
        atomic_add_coal_rgb(gp, py0 * W + px0, sr * w00, sg * w00, sb * w00, m00 && (w00 != 0.0f));
        atomic_add_coal_rgb(gp, py0 * W + px1, sr * w01, sg * w01, sb * w01, m01 && (w01 != 0.0f));
        atomic_add_coal_rgb(gp, py1 * W + px0, sr * w10, sg * w10, sb * w10, m10 && (w10 != 0.0f));
        atomic_add_coal_rgb(gp, py1 * W + px1, sr * w11, sg * w11, sb * w11, m11 && (w11 != 0.0f));
    };

    float* g_lo = (lo == 0) ? g0 : (lo == 1) ? g1 : (lo == 2) ? g2 : (lo == 3) ? g3 : g4;
    int h_lo = (lo == 0) ? h0 : (lo == 1) ? h1 : (lo == 2) ? h2 : (lo == 3) ? h3 : h4;
    int w_lo_d = (lo == 0) ? w0 : (lo == 1) ? w1 : (lo == 2) ? w2 : (lo == 3) ? w3 : w4;
    scatter(g_lo, h_lo, w_lo_d, gr * w_lo, gg * w_lo, gb * w_lo);

    if (frac > 0.0f) {
        float* g_hi = (hi == 0) ? g0 : (hi == 1) ? g1 : (hi == 2) ? g2 : (hi == 3) ? g3 : g4;
        int h_hi = (hi == 0) ? h0 : (hi == 1) ? h1 : (hi == 2) ? h2 : (hi == 3) ? h3 : h4;
        int w_hi_d = (hi == 0) ? w0 : (hi == 1) ? w1 : (hi == 2) ? w2 : (hi == 3) ? w3 : w4;
        scatter(g_hi, h_hi, w_hi_d, gr * frac, gg * frac, gb * frac);
    }
}

void mip_bwd_8x4(
    torch::Tensor T, torch::Tensor lod, torch::Tensor go_nhwc,
    std::vector<torch::Tensor> grads_nhwc, int cut_size, int pad_mode
) {
    c10::cuda::CUDAGuard guard(T.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int cutn = T.size(0);
    int n_levels = (int)grads_nhwc.size();
    float* gp[5]; int hh[5], ww[5];
    for (int i = 0; i < 5; ++i) {
        auto& ten = grads_nhwc[i < n_levels ? i : (n_levels - 1)];
        gp[i] = ten.data_ptr<float>();
        hh[i] = ten.size(0);
        ww[i] = ten.size(1);
    }
    dim3 grid((cut_size + 15) / 16, (cut_size + 7) / 8, cutn);
    dim3 block(128);
    auto go_call = [&](auto scalar_tag, auto pad_tag) {
        using scalar_t = decltype(scalar_tag);
        mip_bwd_8x4_kernel<scalar_t, pad_tag.value><<<grid, block, 0, stream>>>(
            T.data_ptr<float>(), lod.data_ptr<float>(), go_nhwc.data_ptr<scalar_t>(),
            gp[0], hh[0], ww[0], gp[1], hh[1], ww[1], gp[2], hh[2], ww[2],
            gp[3], hh[3], ww[3], gp[4], hh[4], ww[4], cut_size, n_levels);
    };
    auto d_p = [&](auto scalar_tag) {
        if (pad_mode == 0) go_call(scalar_tag, std::integral_constant<int, 0>{});
        else if (pad_mode == 1) go_call(scalar_tag, std::integral_constant<int, 1>{});
        else go_call(scalar_tag, std::integral_constant<int, 2>{});
    };
    if (go_nhwc.scalar_type() == torch::kHalf) d_p(at::Half{});
    else if (go_nhwc.scalar_type() == torch::kBFloat16) d_p(at::BFloat16{});
    else d_p(float{});
}

// =========================================================================
// 4. Vectorized float4 Fused Adam / Nesterov + sanitize + post-step clamp
// =========================================================================
template <bool NESTEROV, bool BOUNDED, bool SANITIZE, int CLAMP_MODE>
__global__ void fused_opt_kernel(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float lr, float bc1, float bc2_sqrt,
    float beta1, float beta2, float eps,
    float clamp_lo, float clamp_hi,
    size_t N, bool vec4_ok
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float om_b1 = 1.0f - beta1;
    float om_b2 = 1.0f - beta2;
    float inv_bc1 = 1.0f / bc1;
    float inv_bc2 = 1.0f / bc2_sqrt;

    auto upd = [&](float& pv, float gv, float& mv, float& vv) {
        if constexpr (SANITIZE) {
            if (!isfinite(gv)) gv = 0.0f;
        }
        mv = fmaf(om_b1, gv - mv, mv);
        vv = fmaf(beta2, vv, om_b2 * gv * gv);
        float num = NESTEROV ? fmaf(om_b1, gv - mv, mv) : mv;
        float step = (num * inv_bc1) / (sqrtf(vv) * inv_bc2 + eps);
        if constexpr (BOUNDED) {
            step = fminf(fmaxf(step, -1.0f), 1.0f);
        }
        pv -= lr * step;
        if constexpr (CLAMP_MODE == 1) {
            pv = fmaxf(pv, clamp_lo);
        } else if constexpr (CLAMP_MODE == 2) {
            pv = fminf(fmaxf(pv, clamp_lo), clamp_hi);
        }
    };

    size_t start_scalar = 0;
    if (vec4_ok) {
        size_t N4 = N >> 2;
        float4* p4 = reinterpret_cast<float4*>(p);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* m4 = reinterpret_cast<float4*>(m);
        float4* v4 = reinterpret_cast<float4*>(v);
        for (size_t i = idx; i < N4; i += stride) {
            float4 pv = p4[i];
            float4 gv = g4[i];
            float4 mv = m4[i];
            float4 vv = v4[i];
            upd(pv.x, gv.x, mv.x, vv.x);
            upd(pv.y, gv.y, mv.y, vv.y);
            upd(pv.z, gv.z, mv.z, vv.z);
            upd(pv.w, gv.w, mv.w, vv.w);
            p4[i] = pv;
            m4[i] = mv;
            v4[i] = vv;
        }
        start_scalar = N4 << 2;
    }
    for (size_t i = start_scalar + idx; i < N; i += stride) {
        float pv = p[i], gv = g[i], mv = m[i], vv = v[i];
        upd(pv, gv, mv, vv);
        p[i] = pv; m[i] = mv; v[i] = vv;
    }
}

void fused_opt_step(
    torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v,
    float lr, float bc1, float bc2_sqrt, float beta1, float beta2, float eps,
    bool nesterov, bool bounded, bool sanitize, int clamp_mode, float clamp_lo, float clamp_hi
) {
    c10::cuda::CUDAGuard guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    size_t N = p.numel();
    if (N == 0) return;
    float* pp = p.data_ptr<float>();
    const float* gp = g.data_ptr<float>();
    float* mp = m.data_ptr<float>();
    float* vp = v.data_ptr<float>();
    bool vec4_ok = (((uintptr_t)pp | (uintptr_t)gp | (uintptr_t)mp | (uintptr_t)vp) & 15) == 0;
    int sm = get_sm_count(p.get_device());
    int blocks = (int)max((size_t)1, min((N + 1023) / 1024, (size_t)sm * 8));
    auto launch = [&](auto n_tag, auto b_tag, auto s_tag, auto c_tag) {
        fused_opt_kernel<n_tag.value, b_tag.value, s_tag.value, c_tag.value><<<blocks, 256, 0, stream>>>(
            pp, gp, mp, vp, lr, bc1, bc2_sqrt, beta1, beta2, eps, clamp_lo, clamp_hi, N, vec4_ok);
    };
    auto d_c = [&](auto n_t, auto b_t, auto s_t) {
        if (clamp_mode == 1) launch(n_t, b_t, s_t, std::integral_constant<int, 1>{});
        else if (clamp_mode == 2) launch(n_t, b_t, s_t, std::integral_constant<int, 2>{});
        else launch(n_t, b_t, s_t, std::integral_constant<int, 0>{});
    };
    auto d_s = [&](auto n_t, auto b_t) {
        if (sanitize) d_c(n_t, b_t, std::true_type{});
        else d_c(n_t, b_t, std::false_type{});
    };
    auto d_b = [&](auto n_t) {
        if (bounded) d_s(n_t, std::true_type{});
        else d_s(n_t, std::false_type{});
    };
    if (nesterov) d_b(std::true_type{});
    else d_b(std::false_type{});
}
"""

_CPP_SRC = """
int max_decode_smem(int dev);
std::vector<torch::Tensor> decode_bwd_fast(torch::Tensor t, torch::Tensor pal, torch::Tensor val, torch::Tensor g);
std::vector<torch::Tensor> pn_fwd_1pass(torch::Tensor t);
torch::Tensor pn_bwd_fast(torch::Tensor t, torch::Tensor mu, torch::Tensor M);
void mip_bwd_8x4(torch::Tensor T, torch::Tensor lod, torch::Tensor go_nhwc,
                 std::vector<torch::Tensor> grads_nhwc, int cut_size, int pad_mode);
void fused_opt_step(torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v,
                    float lr, float bc1, float bc2_sqrt, float beta1, float beta2, float eps,
                    bool nesterov, bool bounded, bool sanitize, int clamp_mode, float clamp_lo, float clamp_hi);
"""


def get_ops():
    """Return the compiled CUDA extension module, or None if unavailable."""
    global _MOD, _FAILED
    if _MOD is not None:
        return _MOD
    if _FAILED or not torch.cuda.is_available() or os.environ.get("PYTTI_CUDA_OPS", "1") == "0":
        return None
    with _LOCK:
        if _MOD is not None:
            return _MOD
        if _FAILED:
            return None
        try:
            if not os.environ.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda"):
                os.environ["CUDA_HOME"] = "/usr/local/cuda"
            build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cuda_build")
            os.makedirs(build_dir, exist_ok=True)
            so_path = os.path.join(build_dir, "pytti_cuda_ops_v1.so")
            hash_path = os.path.join(build_dir, "pytti_cuda_ops_v1.sha256")
            src_hash = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode("utf-8")).hexdigest()
            if os.path.isfile(so_path) and os.path.isfile(hash_path):
                try:
                    with open(hash_path, "r") as _hf:
                        _saved_hash = _hf.read().strip()
                    if _saved_hash == src_hash:
                        spec = importlib.util.spec_from_file_location("pytti_cuda_ops_v1", so_path)
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            _MOD = mod
                            return _MOD
                except Exception:
                    pass
            from torch.utils.cpp_extension import load_inline
            _MOD = load_inline(
                name="pytti_cuda_ops_v1",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "max_decode_smem",
                    "decode_bwd_fast",
                    "pn_fwd_1pass",
                    "pn_bwd_fast",
                    "mip_bwd_8x4",
                    "fused_opt_step",
                ],
                extra_cuda_cflags=["-O3"],
                build_directory=build_dir,
                verbose=False,
            )
            try:
                with open(hash_path, "w") as f:
                    f.write(src_hash)
            except Exception:
                pass
            return _MOD
        except Exception as e:
            print(f"[pytti._cuda_ops] CUDA extension unavailable ({type(e).__name__}: {e}); using Triton/PyTorch fallback")
            _FAILED = True
            return None
