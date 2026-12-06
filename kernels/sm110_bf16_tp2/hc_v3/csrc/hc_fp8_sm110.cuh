// SPDX-License-Identifier: Apache-2.0
// SM110a (AGX Thor, 20 SMs) fast rowwise FP8 E4M3 HyperConnection kernels.
// Uses pre-converted FP16 L2-hot mirrors (xn_f16, t_f16), 256-bit v8.u32 loads for M=1,
// 16-row x 5-split-K (80 CTAs = 4 waves x 20 SMs, 100% lane utilization) for M=2..16 down,
// and 128-CTA 4-warp Split-S mma_f16_m16n8k16 for up+mix.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang::hc_fp8_sm110 {

namespace {

using bf16 = __nv_bfloat16;
using f16 = __half;

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;  // 8192
constexpr int kRank = 256;
constexpr int kMaxRows = 32;
constexpr float kInvStreams = 1.0f / static_cast<float>(kStreams);
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
constexpr int kKSplits = 5;  // 16 row-blocks * 5 = 80 CTAs (exact multiple of 20 SMs)

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_v8_nc(void const* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr)
      : "memory");
  return r;
}

__device__ __forceinline__ float sigmoid_f32(float v) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
}

__device__ __forceinline__ float silu_f32(float v) {
  return __fmul_rn(v, sigmoid_f32(v));
}

__device__ __forceinline__ float gate_scale(float dot) {
  return __fdiv_rn(2.0f, __fadd_rn(1.0f, expf(-dot * kInvStreams)));
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t pair) {
  float const a = fminf(fmaxf(__uint_as_float(pair << 16), -65504.0f), 65504.0f);
  float const b = fminf(fmaxf(__uint_as_float(pair & 0xffff0000u), -65504.0f), 65504.0f);
  __half2 const h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t const*>(&h);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_clamped(uint4 v) {
  uint4 o;
  o.x = bf16x2_to_f16x2_clamped(v.x);
  o.y = bf16x2_to_f16x2_clamped(v.y);
  o.z = bf16x2_to_f16x2_clamped(v.z);
  o.w = bf16x2_to_f16x2_clamped(v.w);
  return o;
}

__device__ __forceinline__ void fp8x4_to_f16x2_pair(uint32_t w4, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<unsigned short>(w4 & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<unsigned short>(w4 >> 16)));
#else
  __nv_fp8x2_e4m3 p0;
  p0.__x = static_cast<__nv_fp8x2_storage_t>(w4 & 0xffffu);
  __nv_fp8x2_e4m3 p1;
  p1.__x = static_cast<__nv_fp8x2_storage_t>(w4 >> 16);
  float2 f0 = static_cast<float2>(p0);
  float2 f1 = static_cast<float2>(p1);
  __half2 hh0 = __floats2half2_rn(f0.x, f0.y);
  __half2 hh1 = __floats2half2_rn(f1.x, f1.y);
  h0 = *reinterpret_cast<uint32_t const*>(&hh0);
  h1 = *reinterpret_cast<uint32_t const*>(&hh1);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], uint32_t const a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid = (M * 4), Block = 256 (each thread owns 1 uint4 = 8 BF16 -> 256 * 8 = 2048).
// Optionally performs combine (x_out = x + gate_scale(gate_in) * y) and writes both normed (BF16) and xn_f16 (FP16).
template <bool COMBINE>
__global__ void __launch_bounds__(256) k_hc4_norm_f16(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16* __restrict__ normed,
    f16* __restrict__ xn_f16,
    float eps) {
  int const row = blockIdx.x;
  int const m = row >> 2;
  int const s = row & 3;
  int const tx = threadIdx.x;

  uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(row) * kHidden) + tx);
  if constexpr (COMBINE) {
    uint4 const yv = __ldg(reinterpret_cast<uint4 const*>(y + static_cast<size_t>(m) * kHidden) + tx);
    float const a = gate_scale(gate_in[m * kStreams + s]);
    __nv_bfloat162 const* xp = reinterpret_cast<__nv_bfloat162 const*>(&xv);
    __nv_bfloat162 const* yp = reinterpret_cast<__nv_bfloat162 const*>(&yv);
    __nv_bfloat162* xo = reinterpret_cast<__nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(xp[j]);
      float2 yf = __bfloat1622float2(yp[j]);
      xo[j] = __floats2bfloat162_rn(xf.x + a * yf.x, xf.y + a * yf.y);
    }
    reinterpret_cast<uint4*>(x_out + static_cast<size_t>(row) * kHidden)[tx] = xv;
  }

  uint4 const wv = __ldg(reinterpret_cast<uint4 const*>(norm_w + static_cast<size_t>(s) * kHidden) + tx);
  __nv_bfloat162 const* xp = reinterpret_cast<__nv_bfloat162 const*>(&xv);
  __nv_bfloat162 const* wp = reinterpret_cast<__nv_bfloat162 const*>(&wv);
  float2 xf0 = __bfloat1622float2(xp[0]), xf1 = __bfloat1622float2(xp[1]);
  float2 xf2 = __bfloat1622float2(xp[2]), xf3 = __bfloat1622float2(xp[3]);

  float ss = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y,
             fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y,
             fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y,
             fmaf(xf3.x, xf3.x, xf3.y * xf3.y)))))));

  __shared__ float smem[8];
  int const lane = tx & 31, wid = tx >> 5;
  ss = warp_reduce_sum(ss);
  if (lane == 0) smem[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[0] = rsqrtf(v * kInvHidden + eps);
  }
  __syncthreads();
  float const inv = smem[0];

  float2 wf0 = __bfloat1622float2(wp[0]), wf1 = __bfloat1622float2(wp[1]);
  float2 wf2 = __bfloat1622float2(wp[2]), wf3 = __bfloat1622float2(wp[3]);

  uint4 ov;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
  op[0] = __floats2bfloat162_rn(xf0.x * inv * (1.0f + wf0.x), xf0.y * inv * (1.0f + wf0.y));
  op[1] = __floats2bfloat162_rn(xf1.x * inv * (1.0f + wf1.x), xf1.y * inv * (1.0f + wf1.y));
  op[2] = __floats2bfloat162_rn(xf2.x * inv * (1.0f + wf2.x), xf2.y * inv * (1.0f + wf2.y));
  op[3] = __floats2bfloat162_rn(xf3.x * inv * (1.0f + wf3.x), xf3.y * inv * (1.0f + wf3.y));
  reinterpret_cast<uint4*>(normed + static_cast<size_t>(row) * kHidden)[tx] = ov;
  reinterpret_cast<uint4*>(xn_f16 + static_cast<size_t>(row) * kHidden)[tx] = bf16x8_to_f16x8_clamped(ov);
}

// Convert existing BF16 normed [M, 8192] -> FP16 xn_f16 [M, 8192]. Grid = (M * 4), Block = 256.
__global__ void __launch_bounds__(256) k_bf16_to_f16_hc(bf16 const* __restrict__ in, f16* __restrict__ out) {
  size_t const idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  uint4 const v = __ldg(reinterpret_cast<uint4 const*>(in) + idx);
  reinterpret_cast<uint4*>(out)[idx] = bf16x8_to_f16x8_clamped(v);
}

__device__ __forceinline__ float dot8_f16_fp8(uint32_t w0, uint32_t w1, __half2 const* px) {
  uint32_t h0, h1, h2, h3;
  fp8x4_to_f16x2_pair(w0, h0, h1);
  fp8x4_to_f16x2_pair(w1, h2, h3);
  float2 const wf0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
  float2 const wf1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
  float2 const wf2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
  float2 const wf3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
  float2 const xf0 = __half22float2(px[0]);
  float2 const xf1 = __half22float2(px[1]);
  float2 const xf2 = __half22float2(px[2]);
  float2 const xf3 = __half22float2(px[3]);
  return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
         fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
}

// M = 1 FP8 Down [256, 8192] + optional parallel 4-CTA inject.
// Grid = (64 [+ 4 if inject]), Block = 256 (for down: 4 rows/CTA, 2 warps/row, 256-bit ld_v8_nc).
__global__ void __launch_bounds__(256) k_hc4_down_fp8_m1(
    uint8_t const* __restrict__ down_fp8,
    float const* __restrict__ down_scale,
    f16 const* __restrict__ xn_f16,
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ inject,
    f16* __restrict__ t_f16,
    bf16* __restrict__ t_bf16,
    float* __restrict__ gate_out) {
  int const tx = threadIdx.x;
  int const wid = tx >> 5;
  int const lane = tx & 31;

  if (blockIdx.x >= (kRank >> 2)) {
    int const k = blockIdx.x - (kRank >> 2);
    uint4 const* wv = reinterpret_cast<uint4 const*>(inject + static_cast<size_t>(k) * kWidth);
    uint4 const* xv = reinterpret_cast<uint4 const*>(normed);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const idx = j * 256 + tx;
      uint4 const xu = __ldg(xv + idx);
      uint4 const wu = __ldg(wv + idx);
      __nv_bfloat162 const* xp = reinterpret_cast<__nv_bfloat162 const*>(&xu);
      __nv_bfloat162 const* wp = reinterpret_cast<__nv_bfloat162 const*>(&wu);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 xf = __bfloat1622float2(xp[u]);
        float2 wf = __bfloat1622float2(wp[u]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
      }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm_inj[8];
    if (lane == 0) sm_inj[wid] = acc;
    __syncthreads();
    if (tx == 0) {
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sm_inj[w];
      gate_out[k] = s;
    }
    return;
  }

  int const r_loc = wid >> 1;
  int const k_wid = wid & 1;
  int const row = blockIdx.x * 4 + r_loc;
  uint8_t const* w_row = down_fp8 + static_cast<size_t>(row) * kWidth;
  float acc = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int const k32 = (iter * 2 + k_wid) * 32 + lane;
    u32x8 const w = ld_v8_nc(w_row + static_cast<size_t>(k32) * 32);
    uint4 const* xp = reinterpret_cast<uint4 const*>(xn_f16 + static_cast<size_t>(k32) * 32);
    uint4 const x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
    acc += (dot8_f16_fp8(w.v[0], w.v[1], reinterpret_cast<__half2 const*>(&x0))
          + dot8_f16_fp8(w.v[2], w.v[3], reinterpret_cast<__half2 const*>(&x1)))
         + (dot8_f16_fp8(w.v[4], w.v[5], reinterpret_cast<__half2 const*>(&x2))
          + dot8_f16_fp8(w.v[6], w.v[7], reinterpret_cast<__half2 const*>(&x3)));
  }
  acc = warp_reduce_sum(acc);
  __shared__ float sm[4][2];
  if (lane == 0) sm[r_loc][k_wid] = acc;
  __syncthreads();
  if (k_wid == 0 && lane == 0) {
    float s = (sm[r_loc][0] + sm[r_loc][1]) * __ldg(down_scale + row) * kInvStreams;
    float sv = silu_f32(s);
    t_bf16[row] = __float2bfloat16_rn(sv);
    t_f16[row] = __float2half_rn(fminf(fmaxf(sv, -65504.0f), 65504.0f));
  }
}

// M = 1 FP8 Up+Mix [8192, 256] using 256-bit v8.u32 loads. Grid = 128, Block = 128.
__global__ void __launch_bounds__(128) k_hc4_up_mix_fp8_m1(
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ up_scale,
    f16 const* __restrict__ t_f16,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out) {
  int const wid = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const sub_d = lane >> 3;
  int const kc = lane & 7;
  int const d = blockIdx.x * 16 + wid * 4 + sub_d;

  uint4 const* xp = reinterpret_cast<uint4 const*>(t_f16 + kc * 32);
  uint4 const x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
  __half2 const* px0 = reinterpret_cast<__half2 const*>(&x0);
  __half2 const* px1 = reinterpret_cast<__half2 const*>(&x1);
  __half2 const* px2 = reinterpret_cast<__half2 const*>(&x2);
  __half2 const* px3 = reinterpret_cast<__half2 const*>(&x3);

  float mix_acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    int const row = s * kHidden + d;
    u32x8 const w = ld_v8_nc(up_fp8 + static_cast<size_t>(row) * kRank + kc * 32);
    float acc = (dot8_f16_fp8(w.v[0], w.v[1], px0) + dot8_f16_fp8(w.v[2], w.v[3], px1))
              + (dot8_f16_fp8(w.v[4], w.v[5], px2) + dot8_f16_fp8(w.v[6], w.v[7], px3));
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    if (kc == 0) {
      float up_v = acc * __ldg(up_scale + row);
      float xn_v = __bfloat162float(__ldg(normed + row));
      mix_acc = fmaf(xn_v, sigmoid_f32(up_v), mix_acc);
    }
  }
  if (kc == 0) {
    out[d] = __float2bfloat16_rn(mix_acc * kInvStreams);
  }
}

// M = 2..16 FP8 Down [256, 8192]: 16 row blocks x K_SPLITS=5 = 80 CTAs (exact 4x20 SMs), 128 threads/CTA, 100% lanes active.
template <int K_SPLITS, int M_TILES>
__global__ void __launch_bounds__(128) k_hc4_down_fp8_splits(
    uint8_t const* __restrict__ down_fp8,
    f16 const* __restrict__ xn_f16,
    float* __restrict__ part,
    int M) {
  int const rb = blockIdx.x;
  int const ks = blockIdx.y;
  int const wid = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const gid = lane >> 2;
  int const tid = lane & 3;

  constexpr int n_k64_tot = kWidth >> 6;  // 128
  int const k64_beg = (ks * n_k64_tot) / K_SPLITS;
  int const k64_end = ((ks + 1) * n_k64_tot) / K_SPLITS;

  int const r0 = rb * 16 + gid;
  int const r1 = r0 + 8;
  uint4 const* W0 = reinterpret_cast<uint4 const*>(down_fp8 + static_cast<size_t>(r0) * kWidth);
  uint4 const* W1 = reinterpret_cast<uint4 const*>(down_fp8 + static_cast<size_t>(r1) * kWidth);
  uint4 const* xm[M_TILES];
  float d[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    int const mr = mt * 8 + gid;
    xm[mt] = (mr < M) ? reinterpret_cast<uint4 const*>(xn_f16 + static_cast<size_t>(mr) * kWidth) : nullptr;
    d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
  }
  uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
  int const k64_first = k64_beg + wid;

  for (int k64 = k64_first; k64 < k64_end; k64 += 4) {
    int const kw = k64 * 4 + tid;
    int const xoff = kw * 2;
    uint4 const w0 = __ldg(W0 + kw);
    uint4 const w1 = __ldg(W1 + kw);
    if constexpr (M_TILES == 1) {
      uint4 const xa = xm[0] ? __ldg(xm[0] + xoff + 0) : z4;
      uint4 const xb = xm[0] ? __ldg(xm[0] + xoff + 1) : z4;
      uint32_t a[4];
      fp8x4_to_f16x2_pair(w0.x, a[0], a[2]); fp8x4_to_f16x2_pair(w1.x, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xa.x, xa.y);
      fp8x4_to_f16x2_pair(w0.y, a[0], a[2]); fp8x4_to_f16x2_pair(w1.y, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xa.z, xa.w);
      fp8x4_to_f16x2_pair(w0.z, a[0], a[2]); fp8x4_to_f16x2_pair(w1.z, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xb.x, xb.y);
      fp8x4_to_f16x2_pair(w0.w, a[0], a[2]); fp8x4_to_f16x2_pair(w1.w, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xb.z, xb.w);
    } else {
      uint32_t a0[4], a1[4];
      fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
      fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint4 const xa = xm[mt] ? __ldg(xm[mt] + xoff + 0) : z4;
        mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
        mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
      }
      fp8x4_to_f16x2_pair(w0.z, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.z, a0[1], a0[3]);
      fp8x4_to_f16x2_pair(w0.w, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.w, a1[1], a1[3]);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint4 const xb = xm[mt] ? __ldg(xm[mt] + xoff + 1) : z4;
        mma_f16_m16n8k16(d[mt], a0, xb.x, xb.y);
        mma_f16_m16n8k16(d[mt], a1, xb.z, xb.w);
      }
    }
  }

  __shared__ float sm[4][32][M_TILES * 4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) sm[wid][lane][mt * 4 + j] = d[mt][j];
  }
  __syncthreads();
  if (wid == 0) {
    int const m0 = tid * 2, m1 = m0 + 1;
    float* dst = part + static_cast<size_t>(ks) * (M * kRank);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] += sm[w][lane][mt * 4 + j];
      }
      int const gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
      if (gm0 < M) { dst[static_cast<size_t>(gm0) * kRank + r0] = s[0]; dst[static_cast<size_t>(gm0) * kRank + r1] = s[2]; }
      if (gm1 < M) { dst[static_cast<size_t>(gm1) * kRank + r0] = s[1]; dst[static_cast<size_t>(gm1) * kRank + r1] = s[3]; }
    }
  }
}

// Split-K Reduce + down_scale + SiLU(x/4) -> t_f16 + t_bf16, plus optional 4-CTA parallel inject dot!
template <int K_SPLITS>
__global__ void __launch_bounds__(256) k_hc4_down_reduce_and_inj(
    float const* __restrict__ part,
    float const* __restrict__ down_scale,
    f16* __restrict__ t_f16,
    bf16* __restrict__ t_bf16,
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ inject,
    float* __restrict__ gate_out,
    int M) {
  int const tx = threadIdx.x;
  if (blockIdx.x < M) {
    int const m = blockIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int ks = 0; ks < K_SPLITS; ++ks) {
      acc += __ldg(part + (static_cast<size_t>(ks) * M + m) * kRank + tx);
    }
    float const sv = silu_f32(acc * __ldg(down_scale + tx) * kInvStreams);
    t_bf16[static_cast<size_t>(m) * kRank + tx] = __float2bfloat16_rn(sv);
    t_f16[static_cast<size_t>(m) * kRank + tx] = __float2half_rn(fminf(fmaxf(sv, -65504.0f), 65504.0f));
    return;
  }
  int const k = blockIdx.x - M;
  int const wid = tx >> 5;
  int const lane = tx & 31;
  __shared__ float sm_inj[kMaxRows][8];
  uint4 const* wv = reinterpret_cast<uint4 const*>(inject + static_cast<size_t>(k) * kWidth);
  uint4 w_reg[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w_reg[j] = __ldg(wv + j * 256 + tx);
  for (int m = 0; m < M; ++m) {
    uint4 const* xv = reinterpret_cast<uint4 const*>(normed + static_cast<size_t>(m) * kWidth);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint4 const xu = __ldg(xv + j * 256 + tx);
      __nv_bfloat162 const* xp = reinterpret_cast<__nv_bfloat162 const*>(&xu);
      __nv_bfloat162 const* wp = reinterpret_cast<__nv_bfloat162 const*>(&w_reg[j]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 xf = __bfloat1622float2(xp[u]);
        float2 wf = __bfloat1622float2(wp[u]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) sm_inj[m][wid] = acc;
  }
  __syncthreads();
  if (tx < M) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_inj[tx][w];
    gate_out[static_cast<size_t>(tx) * kStreams + k] = s;
  }
}

// M = 2..16 FP8 Up+Mix [8192, 256]: 128 CTAs x 128 threads (4-warp Split-S), reading t_f16 directly.
template <int M_TILES>
__global__ void __launch_bounds__(128) k_hc4_up_mix_fp8_mma(
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ up_scale,
    f16 const* __restrict__ t_f16,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int M) {
  int const s = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const gid = lane >> 2;
  int const tid = lane & 3;
  int const d0 = blockIdx.x * 16 + gid;
  int const d1 = d0 + 8;
  int const r0 = s * kHidden + d0;
  int const r1 = s * kHidden + d1;

  uint4 const* W0_u4 = reinterpret_cast<uint4 const*>(up_fp8 + static_cast<size_t>(r0) * kRank);
  uint4 const* W1_u4 = reinterpret_cast<uint4 const*>(up_fp8 + static_cast<size_t>(r1) * kRank);
  uint4 const* xm[M_TILES];
  float d[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    int const mr = mt * 8 + gid;
    xm[mt] = (mr < M) ? reinterpret_cast<uint4 const*>(t_f16 + static_cast<size_t>(mr) * kRank) : nullptr;
    d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
  }
  uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int const kw = iter * 4 + tid;
    int const xoff = kw * 2;
    uint4 const w0 = __ldg(W0_u4 + kw);
    uint4 const w1 = __ldg(W1_u4 + kw);
    if constexpr (M_TILES == 1) {
      uint4 const xa = xm[0] ? __ldg(xm[0] + xoff + 0) : z4;
      uint4 const xb = xm[0] ? __ldg(xm[0] + xoff + 1) : z4;
      uint32_t a[4];
      fp8x4_to_f16x2_pair(w0.x, a[0], a[2]); fp8x4_to_f16x2_pair(w1.x, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xa.x, xa.y);
      fp8x4_to_f16x2_pair(w0.y, a[0], a[2]); fp8x4_to_f16x2_pair(w1.y, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xa.z, xa.w);
      fp8x4_to_f16x2_pair(w0.z, a[0], a[2]); fp8x4_to_f16x2_pair(w1.z, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xb.x, xb.y);
      fp8x4_to_f16x2_pair(w0.w, a[0], a[2]); fp8x4_to_f16x2_pair(w1.w, a[1], a[3]);
      mma_f16_m16n8k16(d[0], a, xb.z, xb.w);
    } else {
      uint32_t a0[4], a1[4];
      fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
      fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint4 const xa = xm[mt] ? __ldg(xm[mt] + xoff + 0) : z4;
        mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
        mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
      }
      fp8x4_to_f16x2_pair(w0.z, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.z, a0[1], a0[3]);
      fp8x4_to_f16x2_pair(w0.w, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.w, a1[1], a1[3]);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint4 const xb = xm[mt] ? __ldg(xm[mt] + xoff + 1) : z4;
        mma_f16_m16n8k16(d[mt], a0, xb.x, xb.y);
        mma_f16_m16n8k16(d[mt], a1, xb.z, xb.w);
      }
    }
  }

  float const sc0 = __ldg(up_scale + r0);
  float const sc1 = __ldg(up_scale + r1);
  int const m0 = tid * 2, m1 = m0 + 1;
  __shared__ float sm[4][32][M_TILES * 4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    int const gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
    sm[s][lane][mt * 4 + 0] = (gm0 < M) ? __bfloat162float(__ldg(normed + static_cast<size_t>(gm0) * kWidth + r0)) * sigmoid_f32(d[mt][0] * sc0) : 0.0f;
    sm[s][lane][mt * 4 + 1] = (gm1 < M) ? __bfloat162float(__ldg(normed + static_cast<size_t>(gm1) * kWidth + r0)) * sigmoid_f32(d[mt][1] * sc0) : 0.0f;
    sm[s][lane][mt * 4 + 2] = (gm0 < M) ? __bfloat162float(__ldg(normed + static_cast<size_t>(gm0) * kWidth + r1)) * sigmoid_f32(d[mt][2] * sc1) : 0.0f;
    sm[s][lane][mt * 4 + 3] = (gm1 < M) ? __bfloat162float(__ldg(normed + static_cast<size_t>(gm1) * kWidth + r1)) * sigmoid_f32(d[mt][3] * sc1) : 0.0f;
  }
  __syncthreads();

  if (s == 0) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      float const c0 = (sm[0][lane][mt * 4 + 0] + sm[1][lane][mt * 4 + 0] + sm[2][lane][mt * 4 + 0] + sm[3][lane][mt * 4 + 0]) * kInvStreams;
      float const c1 = (sm[0][lane][mt * 4 + 1] + sm[1][lane][mt * 4 + 1] + sm[2][lane][mt * 4 + 1] + sm[3][lane][mt * 4 + 1]) * kInvStreams;
      float const c2 = (sm[0][lane][mt * 4 + 2] + sm[1][lane][mt * 4 + 2] + sm[2][lane][mt * 4 + 2] + sm[3][lane][mt * 4 + 2]) * kInvStreams;
      float const c3 = (sm[0][lane][mt * 4 + 3] + sm[1][lane][mt * 4 + 3] + sm[2][lane][mt * 4 + 3] + sm[3][lane][mt * 4 + 3]) * kInvStreams;
      int const gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
      int const c0d = blockIdx.x * 16 + gid;
      int const c1d = c0d + 8;
      if (gm0 < M) {
        out[static_cast<size_t>(gm0) * kHidden + c0d] = __float2bfloat16_rn(c0);
        out[static_cast<size_t>(gm0) * kHidden + c1d] = __float2bfloat16_rn(c2);
      }
      if (gm1 < M) {
        out[static_cast<size_t>(gm1) * kHidden + c0d] = __float2bfloat16_rn(c1);
        out[static_cast<size_t>(gm1) * kHidden + c1d] = __float2bfloat16_rn(c3);
      }
    }
  }
}

template <bool DO_NORM, bool COMBINE>
inline void launch_hc_fp8(
    int m,
    DLDevice device,
    bf16 const* x,
    bf16 const* y,
    float const* gate_in,
    bf16* x_out,
    bf16 const* norm_w,
    uint8_t const* down_fp8,
    float const* down_scale,
    uint8_t const* up_fp8,
    float const* up_scale,
    bf16 const* inject,
    bf16* normed,
    f16* xn_f16,
    float* part,
    f16* t_f16,
    bf16* t_bf16,
    float* gate_out,
    bf16* out,
    float eps,
    bool has_inject) {
  if constexpr (DO_NORM) {
    host::LaunchKernel(m * kStreams, 256, device)(
        k_hc4_norm_f16<COMBINE>, x, y, gate_in, x_out, norm_w, normed, xn_f16, eps);
  } else {
    host::LaunchKernel(m * kStreams, 256, device)(
        k_bf16_to_f16_hc, normed, xn_f16);
  }

  bf16 const* n_const = static_cast<bf16 const*>(normed);
  f16 const* xf_const = static_cast<f16 const*>(xn_f16);
  f16 const* tf_const = static_cast<f16 const*>(t_f16);

  if (m == 1) {
    int const down_grid = (kRank >> 2) + (has_inject ? kStreams : 0);
    host::LaunchKernel(down_grid, 256, device)(
        k_hc4_down_fp8_m1, down_fp8, down_scale, xf_const, n_const, inject, t_f16, t_bf16, gate_out);
    host::LaunchKernel(kHidden / 16, 128, device)(
        k_hc4_up_mix_fp8_m1, up_fp8, up_scale, tf_const, n_const, out);
  } else if (m <= 8) {
    host::LaunchKernel(dim3(kRank / 16, kKSplits, 1), 128, device)(
        k_hc4_down_fp8_splits<kKSplits, 1>, down_fp8, xf_const, part, m);
    host::LaunchKernel(m + (has_inject ? kStreams : 0), 256, device)(
        k_hc4_down_reduce_and_inj<kKSplits>, static_cast<float const*>(part), down_scale, t_f16, t_bf16, n_const, inject, gate_out, m);
    host::LaunchKernel(kHidden / 16, 128, device)(
        k_hc4_up_mix_fp8_mma<1>, up_fp8, up_scale, tf_const, n_const, out, m);
  } else if (m <= 16) {
    host::LaunchKernel(dim3(kRank / 16, kKSplits, 1), 128, device)(
        k_hc4_down_fp8_splits<kKSplits, 2>, down_fp8, xf_const, part, m);
    host::LaunchKernel(m + (has_inject ? kStreams : 0), 256, device)(
        k_hc4_down_reduce_and_inj<kKSplits>, static_cast<float const*>(part), down_scale, t_f16, t_bf16, n_const, inject, gate_out, m);
    host::LaunchKernel(kHidden / 16, 128, device)(
        k_hc4_up_mix_fp8_mma<2>, up_fp8, up_scale, tf_const, n_const, out, m);
  } else {
    host::LaunchKernel(dim3(kRank / 16, kKSplits, 1), 128, device)(
        k_hc4_down_fp8_splits<kKSplits, 4>, down_fp8, xf_const, part, m);
    host::LaunchKernel(m + (has_inject ? kStreams : 0), 256, device)(
        k_hc4_down_reduce_and_inj<kKSplits>, static_cast<float const*>(part), down_scale, t_f16, t_bf16, n_const, inject, gate_out, m);
    host::LaunchKernel(kHidden / 16, 128, device)(
        k_hc4_up_mix_fp8_mma<4>, up_fp8, up_scale, tf_const, n_const, out, m);
  }
}

}  // namespace

inline void hc_boundary_fp8(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate_in,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down_fp8,
    tvm::ffi::TensorView down_scale,
    tvm::ffi::TensorView up_fp8,
    tvm::ffi::TensorView up_scale,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView xn_f16,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView t_f16,
    tvm::ffi::TensorView t_bf16,
    tvm::ffi::TensorView gate_out,
    tvm::ffi::TensorView out,
    double eps,
    int64_t combine,
    int64_t has_inject) {
  int const m = static_cast<int>(x.size(0));
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_fp8_sm110: unsupported row count");
  DLDevice dev = x.device();
  if (combine) {
    launch_hc_fp8<true, true>(
        m, dev,
        static_cast<bf16 const*>(x.data_ptr()),
        static_cast<bf16 const*>(y.data_ptr()),
        static_cast<float const*>(gate_in.data_ptr()),
        static_cast<bf16*>(x_out.data_ptr()),
        static_cast<bf16 const*>(norm_w.data_ptr()),
        static_cast<uint8_t const*>(down_fp8.data_ptr()),
        static_cast<float const*>(down_scale.data_ptr()),
        static_cast<uint8_t const*>(up_fp8.data_ptr()),
        static_cast<float const*>(up_scale.data_ptr()),
        has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr,
        static_cast<bf16*>(normed.data_ptr()),
        static_cast<f16*>(xn_f16.data_ptr()),
        static_cast<float*>(part.data_ptr()),
        static_cast<f16*>(t_f16.data_ptr()),
        static_cast<bf16*>(t_bf16.data_ptr()),
        has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
        static_cast<bf16*>(out.data_ptr()),
        static_cast<float>(eps),
        has_inject != 0);
  } else {
    launch_hc_fp8<true, false>(
        m, dev,
        static_cast<bf16 const*>(x.data_ptr()),
        nullptr,
        nullptr,
        static_cast<bf16*>(x_out.data_ptr()),
        static_cast<bf16 const*>(norm_w.data_ptr()),
        static_cast<uint8_t const*>(down_fp8.data_ptr()),
        static_cast<float const*>(down_scale.data_ptr()),
        static_cast<uint8_t const*>(up_fp8.data_ptr()),
        static_cast<float const*>(up_scale.data_ptr()),
        has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr,
        static_cast<bf16*>(normed.data_ptr()),
        static_cast<f16*>(xn_f16.data_ptr()),
        static_cast<float*>(part.data_ptr()),
        static_cast<f16*>(t_f16.data_ptr()),
        static_cast<bf16*>(t_bf16.data_ptr()),
        has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
        static_cast<bf16*>(out.data_ptr()),
        static_cast<float>(eps),
        has_inject != 0);
  }
}

inline void hc_norm_mix_fp8(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down_fp8,
    tvm::ffi::TensorView down_scale,
    tvm::ffi::TensorView up_fp8,
    tvm::ffi::TensorView up_scale,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView xn_f16,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView t_f16,
    tvm::ffi::TensorView t_bf16,
    tvm::ffi::TensorView out,
    double eps) {
  int const m = static_cast<int>(x.size(0));
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_fp8_sm110: unsupported row count");
  launch_hc_fp8<true, false>(
      m, x.device(),
      static_cast<bf16 const*>(x.data_ptr()),
      nullptr,
      nullptr,
      nullptr,
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<uint8_t const*>(down_fp8.data_ptr()),
      static_cast<float const*>(down_scale.data_ptr()),
      static_cast<uint8_t const*>(up_fp8.data_ptr()),
      static_cast<float const*>(up_scale.data_ptr()),
      nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<f16*>(xn_f16.data_ptr()),
      static_cast<float*>(part.data_ptr()),
      static_cast<f16*>(t_f16.data_ptr()),
      static_cast<bf16*>(t_bf16.data_ptr()),
      nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      false);
}

inline void hc_mix_fp8(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView down_fp8,
    tvm::ffi::TensorView down_scale,
    tvm::ffi::TensorView up_fp8,
    tvm::ffi::TensorView up_scale,
    tvm::ffi::TensorView xn_f16,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView t_f16,
    tvm::ffi::TensorView t_bf16,
    tvm::ffi::TensorView out) {
  int const m = static_cast<int>(normed.size(0));
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_fp8_sm110: unsupported row count");
  launch_hc_fp8<false, false>(
      m, normed.device(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      static_cast<uint8_t const*>(down_fp8.data_ptr()),
      static_cast<float const*>(down_scale.data_ptr()),
      static_cast<uint8_t const*>(up_fp8.data_ptr()),
      static_cast<float const*>(up_scale.data_ptr()),
      nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<f16*>(xn_f16.data_ptr()),
      static_cast<float*>(part.data_ptr()),
      static_cast<f16*>(t_f16.data_ptr()),
      static_cast<bf16*>(t_bf16.data_ptr()),
      nullptr,
      static_cast<bf16*>(out.data_ptr()),
      0.0f,
      false);
}

}  // namespace sglang::hc_fp8_sm110
