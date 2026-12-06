// Thor SM110a PDL-enabled Fused NVFP4 Quantization Suite v2:
//   1. rmsnorm_nvfp4_quant (standard & Gemma 1+w)
//   2. rmsnorm_add_nvfp4_quant (residual += x; RMSNorm(residual) -> NVFP4, for DFlash2 / Qwen3 layers)
//   3. rmsnorm_gated_nvfp4_quant (GDN RMSNormGated(x, z, head_dim=128, swish/sigmoid) -> NVFP4)
//   4. swiglu_nvfp4_quant (shared_expert SiluAndMul -> NVFP4)
//   5. nvfp4_quant_static (fast static-scale BF16 -> NVFP4 swizzled)
// All kernels support Blackwell PDL (cudaLaunchAttributeProgrammaticStreamSerialization +
// griddepcontrol.wait / griddepcontrol.launch_dependents) and match FlashInfer fp4_quantize bit-for-bit.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4_thor_quant_v2 {
using namespace sglang;

constexpr float kE4M3Max = 448.0f;
constexpr float kInv6 = 1.0f / 6.0f;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3_bits(float v, float& rounded) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
  uint8_t bits = static_cast<uint8_t>(pair & 0xFFu);
  uint32_t halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
  rounded = __half2float(__ushort_as_half(static_cast<uint16_t>(halves & 0xFFFFu)));
  return bits;
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1_byte(float lo, float hi) {
  uint32_t packed;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }"
      : "=r"(packed)
      : "f"(lo), "f"(hi));
  return packed;
}

__device__ __forceinline__ int64_t swizzle_128x4_off(int row, int col4, int k_atoms) {
  return (static_cast<int64_t>(row / 128) * k_atoms + col4) * 512 +
         (row % 32) * 16 + ((row / 32) % 4) * 4;
}

__global__ void __launch_bounds__(128) zero_swizzle_tail_kernel(
    uint8_t* __restrict__ xs,
    int rows,
    int rows_pad128,
    int k_atoms) {
  int const tid = threadIdx.x;
  int const tile = blockIdx.x * 4 + (tid >> 5);
  int const lane = tid & 31;
  int const first_row_tile = rows / 128;
  int const num_row_tiles = (rows_pad128 / 128) - first_row_tile;
  int const total_tiles = num_row_tiles * k_atoms;
  if (tile >= total_tiles) return;
  int const r_tile = first_row_tile + (tile / k_atoms);
  int const c_atom = tile % k_atoms;
  uint8_t* base = xs + (static_cast<int64_t>(r_tile) * k_atoms + c_atom) * 512;
  int const start_r = r_tile * 128;
  int const r_sub = lane;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    int const r = start_r + q * 32 + r_sub;
    if (r >= rows) {
      *reinterpret_cast<uint32_t*>(base + r_sub * 16 + q * 4) = 0u;
    }
  }
}

// Inline tail zero helper for single/low-row launches (eliminates 2nd kernel launch for M <= 128!)
__device__ __forceinline__ void inline_zero_tail_rows(
    uint8_t* __restrict__ xs, int rows, int rows_pad128, int k_atoms, int tid, int nthreads) {
  int const total_tail_u32 = (rows_pad128 - rows) * k_atoms;
  for (int idx = tid; idx < total_tail_u32; idx += nthreads) {
    int const r = rows + idx / k_atoms;
    int const c_atom = idx % k_atoms;
    int64_t const off = swizzle_128x4_off(r, c_atom, k_atoms);
    *reinterpret_cast<uint32_t*>(xs + off) = 0u;
  }
}


template <int kChunksPerThread, bool kGemma, bool kHasResidual>
__global__ void __launch_bounds__(128) rmsnorm_nvfp4_quant_v2_kernel(
    __nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16 const* __restrict__ w,
    float const* __restrict__ x_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int rows,
    int K,
    float eps) {
  __shared__ float s_wsum[4];
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const n_sf_blocks = K >> 4;
  int const k_atoms = K >> 6;

  // Pre-load static norm weights & global scale BEFORE pdl_wait (PDL weight prologue overlap!)
  float const x_gs = x_gs_ptr[0];
  uint4 reg_w[kChunksPerThread][2];
#pragma unroll
  for (int c = 0; c < kChunksPerThread; ++c) {
    int const sf_idx = tid + c * 128;
    if (sf_idx < n_sf_blocks) {
      int const col = sf_idx * 16;
      reg_w[c][0] = *reinterpret_cast<uint4 const*>(w + col);
      reg_w[c][1] = *reinterpret_cast<uint4 const*>(w + col + 8);
    }
  }

  pdl_wait();

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    float sq_sum = 0.0f;
    __nv_bfloat16 const* x_row = x + static_cast<int64_t>(row) * K;
    __nv_bfloat16* res_row = kHasResidual ? (residual + static_cast<int64_t>(row) * K) : nullptr;
    uint4 reg_x[kChunksPerThread][2];

#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      int const sf_idx = tid + c * 128;
      if (sf_idx < n_sf_blocks) {
        int const col = sf_idx * 16;
        uint4 x0 = *reinterpret_cast<uint4 const*>(x_row + col);
        uint4 x1 = *reinterpret_cast<uint4 const*>(x_row + col + 8);
        if constexpr (kHasResidual) {
          uint4 r0 = *reinterpret_cast<uint4 const*>(res_row + col);
          uint4 r1 = *reinterpret_cast<uint4 const*>(res_row + col + 8);
          __nv_bfloat162 const* hx0 = reinterpret_cast<__nv_bfloat162 const*>(&x0);
          __nv_bfloat162 const* hx1 = reinterpret_cast<__nv_bfloat162 const*>(&x1);
          __nv_bfloat162* hr0 = reinterpret_cast<__nv_bfloat162*>(&r0);
          __nv_bfloat162* hr1 = reinterpret_cast<__nv_bfloat162*>(&r1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            hr0[i] = __hadd2(hx0[i], hr0[i]);
            hr1[i] = __hadd2(hx1[i], hr1[i]);
          }
          *reinterpret_cast<uint4*>(res_row + col) = r0;
          *reinterpret_cast<uint4*>(res_row + col + 8) = r1;
          reg_x[c][0] = r0;
          reg_x[c][1] = r1;
        } else {
          reg_x[c][0] = x0;
          reg_x[c][1] = x1;
        }
        __nv_bfloat162 const* hx = reinterpret_cast<__nv_bfloat162 const*>(reg_x[c]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fx = __bfloat1622float2(hx[i]);
          sq_sum = fmaf(fx.x, fx.x, sq_sum);
          sq_sum = fmaf(fx.y, fx.y, sq_sum);
        }
      }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
    }
    if (lane == 0) s_wsum[warp] = sq_sum;
    __syncthreads();
    if (tid == 0) {
      float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
      s_wsum[0] = rsqrtf(tot / static_cast<float>(K) + eps);
    }
    __syncthreads();
    float const inv_rms = s_wsum[0];

#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      int const sf_idx = tid + c * 128;
      uint32_t sbyte = 0;
      if (sf_idx < n_sf_blocks) {
        __nv_bfloat162 const* hx = reinterpret_cast<__nv_bfloat162 const*>(reg_x[c]);
        __nv_bfloat162 const* hw = reinterpret_cast<__nv_bfloat162 const*>(reg_w[c]);
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fx = __bfloat1622float2(hx[i]);
          float2 fw = __bfloat1622float2(hw[i]);
          if constexpr (kGemma) {
            fw.x += 1.0f;
            fw.y += 1.0f;
          }
          float v0 = __bfloat162float(__float2bfloat16_rn(fx.x * inv_rms * fw.x));
          float v1 = __bfloat162float(__float2bfloat16_rn(fx.y * inv_rms * fw.y));
          vals[2 * i] = v0;
          vals[2 * i + 1] = v1;
          bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
        float scale_e4m3;
        sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
        float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
        uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
          p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
        }
        *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(row) * (K >> 1) + sf_idx * 8) = make_uint2(p_lo, p_hi);
      }
      uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
      uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
      uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
      if (sf_idx < n_sf_blocks && (tid & 3) == 0) {
        uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
        int64_t off = swizzle_128x4_off(row, sf_idx >> 2, k_atoms);
        *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
      }
    }
  }
  pdl_launch_dependents();
}

// Gated RMSNorm + NVFP4 Quant for Qwen4 GDN (Hv=32, D=128 -> K=4096, norm_w=[128], zero smem/syncthreads!)
// 256 threads/block: each thread owns 1 SF block (16 elements); 8 threads = 1 head (128 elements).
template <bool kSigmoidGate>
__global__ void __launch_bounds__(256) rmsnorm_gated_128_nvfp4_quant_kernel(
    __nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ z,
    __nv_bfloat16 const* __restrict__ w,
    float const* __restrict__ x_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int rows,
    int K,
    float eps) {
  int const tid = threadIdx.x;
  int const n_sf_blocks = K >> 4;
  int const k_atoms = K >> 6;
  int const head_col = (tid & 7) << 4;

  // Preload static norm_w[128] + x_gs BEFORE pdl_wait
  float const x_gs = x_gs_ptr[0];
  uint4 w0 = *reinterpret_cast<uint4 const*>(w + head_col);
  uint4 w1 = *reinterpret_cast<uint4 const*>(w + head_col + 8);
  __nv_bfloat162 const* hw0 = reinterpret_cast<__nv_bfloat162 const*>(&w0);
  __nv_bfloat162 const* hw1 = reinterpret_cast<__nv_bfloat162 const*>(&w1);

  pdl_wait();

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    __nv_bfloat16 const* x_row = x + static_cast<int64_t>(row) * K;
    __nv_bfloat16 const* z_row = z + static_cast<int64_t>(row) * K;
    for (int base = 0; base < n_sf_blocks; base += 256) {
      int const sf_idx = base + tid;
      uint32_t sbyte = 0;
      if (sf_idx < n_sf_blocks) {
        int const col = sf_idx * 16;
        uint4 x0 = *reinterpret_cast<uint4 const*>(x_row + col);
        uint4 x1 = *reinterpret_cast<uint4 const*>(x_row + col + 8);
        uint4 z0 = *reinterpret_cast<uint4 const*>(z_row + col);
        uint4 z1 = *reinterpret_cast<uint4 const*>(z_row + col + 8);
        __nv_bfloat162 const* hx0 = reinterpret_cast<__nv_bfloat162 const*>(&x0);
        __nv_bfloat162 const* hx1 = reinterpret_cast<__nv_bfloat162 const*>(&x1);
        __nv_bfloat162 const* hz0 = reinterpret_cast<__nv_bfloat162 const*>(&z0);
        __nv_bfloat162 const* hz1 = reinterpret_cast<__nv_bfloat162 const*>(&z1);
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fx = __bfloat1622float2(i < 4 ? hx0[i] : hx1[i - 4]);
          sq = fmaf(fx.x, fx.x, sq);
          sq = fmaf(fx.y, fx.y, sq);
        }
        // Width-8 subgroup reduction over head_dim=128 (8 threads * 16 elems = 128)
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        float const inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fx = __bfloat1622float2(i < 4 ? hx0[i] : hx1[i - 4]);
          float2 fz = __bfloat1622float2(i < 4 ? hz0[i] : hz1[i - 4]);
          float2 fw = __bfloat1622float2(i < 4 ? hw0[i] : hw1[i - 4]);
          float g0 = 1.0f / (1.0f + expf(-fz.x));
          float g1 = 1.0f / (1.0f + expf(-fz.y));
          if constexpr (!kSigmoidGate) {
            g0 *= fz.x;
            g1 *= fz.y;
          }
          float v0 = __bfloat162float(__float2bfloat16_rn((fx.x * inv_rms * fw.x) * g0));
          float v1 = __bfloat162float(__float2bfloat16_rn((fx.y * inv_rms * fw.y) * g1));
          vals[2 * i] = v0;
          vals[2 * i + 1] = v1;
          bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
        float scale_e4m3;
        sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
        float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
        uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
          p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
        }
        *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(row) * (K >> 1) + sf_idx * 8) = make_uint2(p_lo, p_hi);
      }
      uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
      uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
      uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
      if (sf_idx < n_sf_blocks && (tid & 3) == 0) {
        uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
        int64_t off = swizzle_128x4_off(row, sf_idx >> 2, k_atoms);
        *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
      }
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) swiglu_512_nvfp4_quant_v2_kernel(
    __nv_bfloat16 const* __restrict__ gate_up,
    float const* __restrict__ x_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int rows) {
  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  constexpr int I = 512;
  constexpr int kAtoms = 8;
  float const x_gs = x_gs_ptr[0];

  pdl_wait();

  for (int base_row = blockIdx.x * 4; base_row < rows; base_row += gridDim.x * 4) {
    int const row = base_row + warp;
    if (row >= rows) break;
    __nv_bfloat16 const* g_ptr = gate_up + static_cast<int64_t>(row) * (2 * I) + lane * 16;
    __nv_bfloat16 const* u_ptr = g_ptr + I;
    uint4 g0 = *reinterpret_cast<uint4 const*>(g_ptr);
    uint4 g1 = *reinterpret_cast<uint4 const*>(g_ptr + 8);
    uint4 u0 = *reinterpret_cast<uint4 const*>(u_ptr);
    uint4 u1 = *reinterpret_cast<uint4 const*>(u_ptr + 8);
    __nv_bfloat162 const* hg0 = reinterpret_cast<__nv_bfloat162 const*>(&g0);
    __nv_bfloat162 const* hg1 = reinterpret_cast<__nv_bfloat162 const*>(&g1);
    __nv_bfloat162 const* hu0 = reinterpret_cast<__nv_bfloat162 const*>(&u0);
    __nv_bfloat162 const* hu1 = reinterpret_cast<__nv_bfloat162 const*>(&u1);
    float vals[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fg = __bfloat1622float2(i < 4 ? hg0[i] : hg1[i - 4]);
      float2 fu = __bfloat1622float2(i < 4 ? hu0[i] : hu1[i - 4]);
      float a0 = __bfloat162float(__float2bfloat16_rn((fg.x / (1.0f + expf(-fg.x))) * fu.x));
      float a1 = __bfloat162float(__float2bfloat16_rn((fg.y / (1.0f + expf(-fg.y))) * fu.y));
      vals[2 * i] = a0;
      vals[2 * i + 1] = a1;
      bmax = fmaxf(bmax, fmaxf(fabsf(a0), fabsf(a1)));
    }
    float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
    float scale_e4m3;
    uint32_t const sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
    float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
    uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
      p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
    }
    *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(row) * 256 + lane * 8) = make_uint2(p_lo, p_hi);
    uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
    uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
    uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
    if ((lane & 3) == 0) {
      uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
      int64_t off = swizzle_128x4_off(row, lane >> 2, kAtoms);
      *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) swiglu_general_nvfp4_quant_v2_kernel(
    __nv_bfloat16 const* __restrict__ gate_up,
    float const* __restrict__ x_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int rows,
    int I) {
  int const tid = threadIdx.x;
  int const n_sf_blocks = I >> 4;
  int const k_atoms = I >> 6;
  float const x_gs = x_gs_ptr[0];

  pdl_wait();

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    __nv_bfloat16 const* row_ptr = gate_up + static_cast<int64_t>(row) * (2 * I);
    for (int base = 0; base < n_sf_blocks; base += 128) {
      int const sf_idx = base + tid;
      uint32_t sbyte = 0;
      if (sf_idx < n_sf_blocks) {
        int const col = sf_idx * 16;
        uint4 g0 = *reinterpret_cast<uint4 const*>(row_ptr + col);
        uint4 g1 = *reinterpret_cast<uint4 const*>(row_ptr + col + 8);
        uint4 u0 = *reinterpret_cast<uint4 const*>(row_ptr + I + col);
        uint4 u1 = *reinterpret_cast<uint4 const*>(row_ptr + I + col + 8);
        __nv_bfloat162 const* hg0 = reinterpret_cast<__nv_bfloat162 const*>(&g0);
        __nv_bfloat162 const* hg1 = reinterpret_cast<__nv_bfloat162 const*>(&g1);
        __nv_bfloat162 const* hu0 = reinterpret_cast<__nv_bfloat162 const*>(&u0);
        __nv_bfloat162 const* hu1 = reinterpret_cast<__nv_bfloat162 const*>(&u1);
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fg = __bfloat1622float2(i < 4 ? hg0[i] : hg1[i - 4]);
          float2 fu = __bfloat1622float2(i < 4 ? hu0[i] : hu1[i - 4]);
          float a0 = __bfloat162float(__float2bfloat16_rn((fg.x / (1.0f + expf(-fg.x))) * fu.x));
          float a1 = __bfloat162float(__float2bfloat16_rn((fg.y / (1.0f + expf(-fg.y))) * fu.y));
          vals[2 * i] = a0;
          vals[2 * i + 1] = a1;
          bmax = fmaxf(bmax, fmaxf(fabsf(a0), fabsf(a1)));
        }
        float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
        float scale_e4m3;
        sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
        float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
        uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
          p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
        }
        *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(row) * (I >> 1) + sf_idx * 8) = make_uint2(p_lo, p_hi);
      }
      uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
      uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
      uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
      if (sf_idx < n_sf_blocks && (tid & 3) == 0) {
        uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
        int64_t off = swizzle_128x4_off(row, sf_idx >> 2, k_atoms);
        *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
      }
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) nvfp4_quant_static_v2_kernel(
    __nv_bfloat16 const* __restrict__ x,
    float const* __restrict__ x_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int rows,
    int K) {
  int const tid = threadIdx.x;
  int const n_sf_blocks = K >> 4;
  int const k_atoms = K >> 6;
  float const x_gs = x_gs_ptr[0];

  pdl_wait();

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    __nv_bfloat16 const* x_row = x + static_cast<int64_t>(row) * K;
    for (int base = 0; base < n_sf_blocks; base += 128) {
      int const sf_idx = base + tid;
      uint32_t sbyte = 0;
      if (sf_idx < n_sf_blocks) {
        int const col = sf_idx * 16;
        uint4 x0 = *reinterpret_cast<uint4 const*>(x_row + col);
        uint4 x1 = *reinterpret_cast<uint4 const*>(x_row + col + 8);
        __nv_bfloat162 const* hx0 = reinterpret_cast<__nv_bfloat162 const*>(&x0);
        __nv_bfloat162 const* hx1 = reinterpret_cast<__nv_bfloat162 const*>(&x1);
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float2 fx = __bfloat1622float2(i < 4 ? hx0[i] : hx1[i - 4]);
          vals[2 * i] = fx.x;
          vals[2 * i + 1] = fx.y;
          bmax = fmaxf(bmax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
        }
        float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
        float scale_e4m3;
        sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
        float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
        uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
          p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
        }
        *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(row) * (K >> 1) + sf_idx * 8) = make_uint2(p_lo, p_hi);
      }
      uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
      uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
      uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
      if (sf_idx < n_sf_blocks && (tid & 3) == 0) {
        uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
        int64_t off = swizzle_128x4_off(row, sf_idx >> 2, k_atoms);
        *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
      }
    }
  }
  pdl_launch_dependents();
}

inline void launch_tail_zero(int rows, int rows_pad128, int k_atoms, DLDevice dev) {
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    int const zgrid = (tail_tiles + 3) / 4;
    // Launched via normal LaunchKernel; callers write xs
  }
}

void rmsnorm_nvfp4_quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView x_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    double eps,
    int64_t gemma) {
  int const rows = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (rows <= 0) return;
  host::RuntimeCheck(K <= 4096 && K % 64 == 0, "rmsnorm_nvfp4_quant: K <= 4096 and multiple of 64");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = K >> 6;
  int const grid = std::min(rows, 2048);
  auto const dev = x.device();
  auto const* xp = static_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto const* wp = static_cast<__nv_bfloat16 const*>(norm_w.data_ptr());
  auto const* gsp = static_cast<float const*>(x_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  float const feps = static_cast<float>(eps);
  __nv_bfloat16* dummy_res = nullptr;

  if (K <= 2048) {
    if (gemma) host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<1, true, false>, xp, dummy_res, wp, gsp, xqp, xsp, rows, K, feps);
    else host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<1, false, false>, xp, dummy_res, wp, gsp, xqp, xsp, rows, K, feps);
  } else {
    if (gemma) host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<2, true, false>, xp, dummy_res, wp, gsp, xqp, xsp, rows, K, feps);
    else host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<2, false, false>, xp, dummy_res, wp, gsp, xqp, xsp, rows, K, feps);
  }
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
  }
}

void rmsnorm_add_nvfp4_quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView x_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    double eps,
    int64_t gemma) {
  int const rows = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (rows <= 0) return;
  host::RuntimeCheck(K <= 4096 && K % 64 == 0, "rmsnorm_add_nvfp4_quant: K <= 4096 and multiple of 64");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = K >> 6;
  int const grid = std::min(rows, 2048);
  auto const dev = x.device();
  auto const* xp = static_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto* rp = static_cast<__nv_bfloat16*>(residual.data_ptr());
  auto const* wp = static_cast<__nv_bfloat16 const*>(norm_w.data_ptr());
  auto const* gsp = static_cast<float const*>(x_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  float const feps = static_cast<float>(eps);

  if (K <= 2048) {
    if (gemma) host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<1, true, true>, xp, rp, wp, gsp, xqp, xsp, rows, K, feps);
    else host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<1, false, true>, xp, rp, wp, gsp, xqp, xsp, rows, K, feps);
  } else {
    if (gemma) host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<2, true, true>, xp, rp, wp, gsp, xqp, xsp, rows, K, feps);
    else host::LaunchKernel(grid, 128, dev).enable_pdl(true)(rmsnorm_nvfp4_quant_v2_kernel<2, false, true>, xp, rp, wp, gsp, xqp, xsp, rows, K, feps);
  }
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
  }
}

void rmsnorm_gated_nvfp4_quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView z,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView x_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    double eps,
    int64_t sigmoid_gate) {
  int const rows = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (rows <= 0) return;
  host::RuntimeCheck(K % 128 == 0 && norm_w.size(0) == 128, "rmsnorm_gated_nvfp4_quant: K % 128 == 0 and norm_w == 128");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = K >> 6;
  int const grid = std::min(rows, 2048);
  auto const dev = x.device();
  auto const* xp = static_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto const* zp = static_cast<__nv_bfloat16 const*>(z.data_ptr());
  auto const* wp = static_cast<__nv_bfloat16 const*>(norm_w.data_ptr());
  auto const* gsp = static_cast<float const*>(x_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  float const feps = static_cast<float>(eps);

  if (sigmoid_gate) {
    host::LaunchKernel(grid, 256, dev).enable_pdl(true)(rmsnorm_gated_128_nvfp4_quant_kernel<true>, xp, zp, wp, gsp, xqp, xsp, rows, K, feps);
  } else {
    host::LaunchKernel(grid, 256, dev).enable_pdl(true)(rmsnorm_gated_128_nvfp4_quant_kernel<false>, xp, zp, wp, gsp, xqp, xsp, rows, K, feps);
  }
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
  }
}

void swiglu_nvfp4_quant(
    tvm::ffi::TensorView gate_up,
    tvm::ffi::TensorView x_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs) {
  int const rows = static_cast<int>(gate_up.size(0));
  int const I = static_cast<int>(gate_up.size(1)) / 2;
  if (rows <= 0) return;
  host::RuntimeCheck(I % 64 == 0, "swiglu_nvfp4_quant: I must be multiple of 64");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = I >> 6;
  auto const dev = gate_up.device();
  auto const* gup = static_cast<__nv_bfloat16 const*>(gate_up.data_ptr());
  auto const* gsp = static_cast<float const*>(x_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  if (I == 512) {
    int const grid = std::min((rows + 3) / 4, 2048);
    host::LaunchKernel(grid, 128, dev).enable_pdl(true)(swiglu_512_nvfp4_quant_v2_kernel, gup, gsp, xqp, xsp, rows);
  } else {
    int const grid = std::min(rows, 2048);
    host::LaunchKernel(grid, 128, dev).enable_pdl(true)(swiglu_general_nvfp4_quant_v2_kernel, gup, gsp, xqp, xsp, rows, I);
  }
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
  }
}

void nvfp4_quant_static(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView x_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs) {
  int const rows = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (rows <= 0) return;
  host::RuntimeCheck(K % 64 == 0, "nvfp4_quant_static: K must be multiple of 64");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = K >> 6;
  int const grid = std::min(rows, 2048);
  auto const dev = x.device();
  auto const* xp = static_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto const* gsp = static_cast<float const*>(x_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  host::LaunchKernel(grid, 128, dev).enable_pdl(true)(nvfp4_quant_static_v2_kernel, xp, gsp, xqp, xsp, rows, K);
  if (rows_pad128 != rows) {
    int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
    host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
  }
}


__global__ void __launch_bounds__(1024) nvfp4_quant_dyn_single_kernel(
    __nv_bfloat16 const* __restrict__ x,
    float const* __restrict__ w_gs_ptr,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    float* __restrict__ alpha_out,
    int rows,
    int K,
    int rows_pad128) {
  __shared__ float s_wmax[32];
  __shared__ float s_xgs;
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const n_sf_per_row = K >> 4;
  int const total_sf = rows * n_sf_per_row;
  int const k_atoms = K >> 6;

  float const w_gs = w_gs_ptr[0];
  pdl_wait();

  float local_max = 0.0f;
  for (int sf = tid; sf < total_sf; sf += 1024) {
    int const r = sf / n_sf_per_row;
    int const c = (sf % n_sf_per_row) * 16;
    __nv_bfloat16 const* p = x + static_cast<int64_t>(r) * K + c;
    uint4 v0 = *reinterpret_cast<uint4 const*>(p);
    uint4 v1 = *reinterpret_cast<uint4 const*>(p + 8);
    __nv_bfloat162 const* hv0 = reinterpret_cast<__nv_bfloat162 const*>(&v0);
    __nv_bfloat162 const* hv1 = reinterpret_cast<__nv_bfloat162 const*>(&v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = __bfloat1622float2(i < 4 ? hv0[i] : hv1[i - 4]);
      local_max = fmaxf(local_max, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_wmax[warp] = local_max;
  __syncthreads();
  if (tid < 32) {
    float v = s_wmax[tid];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (tid == 0) {
      float amax = fmaxf(v, 1e-6f);
      float x_gs = 2688.0f / amax;
      s_xgs = x_gs;
      alpha_out[0] = 1.0f / (x_gs * w_gs);
    }
  }
  __syncthreads();
  float const x_gs = s_xgs;

  for (int sf = tid; sf < total_sf; sf += 1024) {
    int const r = sf / n_sf_per_row;
    int const sf_c = sf % n_sf_per_row;
    __nv_bfloat16 const* p = x + static_cast<int64_t>(r) * K + sf_c * 16;
    uint4 v0 = *reinterpret_cast<uint4 const*>(p);
    uint4 v1 = *reinterpret_cast<uint4 const*>(p + 8);
    __nv_bfloat162 const* hv0 = reinterpret_cast<__nv_bfloat162 const*>(&v0);
    __nv_bfloat162 const* hv1 = reinterpret_cast<__nv_bfloat162 const*>(&v1);
    float vals[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = __bfloat1622float2(i < 4 ? hv0[i] : hv1[i - 4]);
      vals[2 * i] = fx.x;
      vals[2 * i + 1] = fx.y;
      bmax = fmaxf(bmax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
    float scale_f = fminf(bmax * x_gs * kInv6, kE4M3Max);
    float scale_e4m3;
    uint32_t const sbyte = f32_to_e4m3_bits(scale_f, scale_e4m3);
    float const inv_s = (scale_e4m3 > 0.0f) ? (x_gs / scale_e4m3) : 0.0f;
    uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p_lo |= f32x2_to_e2m1_byte(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s) << (8 * i);
      p_hi |= f32x2_to_e2m1_byte(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s) << (8 * i);
    }
    *reinterpret_cast<uint2*>(xq + static_cast<int64_t>(r) * (K >> 1) + sf_c * 8) = make_uint2(p_lo, p_hi);
    uint32_t const s1 = __shfl_down_sync(0xffffffffu, sbyte, 1);
    uint32_t const s2 = __shfl_down_sync(0xffffffffu, sbyte, 2);
    uint32_t const s3 = __shfl_down_sync(0xffffffffu, sbyte, 3);
    if ((sf_c & 3) == 0) {
      uint32_t packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
      int64_t off = swizzle_128x4_off(r, sf_c >> 2, k_atoms);
      *reinterpret_cast<uint32_t*>(xs + off) = packed_sc;
    }
  }
  if (rows_pad128 != rows) {
    inline_zero_tail_rows(xs, rows, rows_pad128, k_atoms, tid, 1024);
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) reduce_amax_stage1_kernel(
    __nv_bfloat16 const* __restrict__ x,
    float* __restrict__ partial_max,
    int64_t total_vec8) {
  __shared__ float s_w[8];
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  pdl_wait();
  uint4 const* xv = reinterpret_cast<uint4 const*>(x);
  float m = 0.0f;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < total_vec8; i += stride) {
    uint4 v = xv[i];
    __nv_bfloat162 const* hv = reinterpret_cast<__nv_bfloat162 const*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __bfloat1622float2(hv[j]);
      m = fmaxf(m, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (lane == 0) s_w[warp] = m;
  __syncthreads();
  if (tid < 8) {
    float v = s_w[tid];
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
    if (tid == 0) partial_max[blockIdx.x] = v;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(32) finalize_xgs_alpha_kernel(
    float const* __restrict__ partial_max,
    int n_blocks,
    float const* __restrict__ w_gs_ptr,
    float* __restrict__ x_gs_out,
    float* __restrict__ alpha_out) {
  int const tid = threadIdx.x;
  pdl_wait();
  float m = 0.0f;
  for (int i = tid; i < n_blocks; i += 32) m = fmaxf(m, partial_max[i]);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (tid == 0) {
    float amax = fmaxf(m, 1e-6f);
    float x_gs = 2688.0f / amax;
    x_gs_out[0] = x_gs;
    alpha_out[0] = 1.0f / (x_gs * w_gs_ptr[0]);
  }
  pdl_launch_dependents();
}

void nvfp4_quant_dyn(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w_gs,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView x_gs_scratch,
    tvm::ffi::TensorView alpha_out) {
  int const rows = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (rows <= 0) return;
  host::RuntimeCheck(K % 64 == 0, "nvfp4_quant_dyn: K must be multiple of 64");
  int const rows_pad128 = ((rows + 127) / 128) * 128;
  int const k_atoms = K >> 6;
  auto const dev = x.device();
  auto const* xp = static_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto const* wgsp = static_cast<float const*>(w_gs.data_ptr());
  auto* xqp = static_cast<uint8_t*>(xq.data_ptr());
  auto* xsp = static_cast<uint8_t*>(xs.data_ptr());
  auto* xgs_tmp = static_cast<float*>(x_gs_scratch.data_ptr());
  auto* alphp = static_cast<float*>(alpha_out.data_ptr());

  int64_t const total_elems = static_cast<int64_t>(rows) * K;
  if (total_elems <= 65536 && rows <= 128) {
    host::LaunchKernel(1, 1024, dev).enable_pdl(true)(
        nvfp4_quant_dyn_single_kernel, xp, wgsp, xqp, xsp, alphp, rows, K, rows_pad128);
  } else {
    int const nblk = 20;
    host::LaunchKernel(nblk, 256, dev).enable_pdl(true)(
        reduce_amax_stage1_kernel, xp, xgs_tmp, total_elems >> 3);
    host::LaunchKernel(1, 32, dev).enable_pdl(true)(
        finalize_xgs_alpha_kernel, xgs_tmp, nblk, wgsp, xgs_tmp, alphp);
    int const grid = std::min(rows, 2048);
    host::LaunchKernel(grid, 128, dev).enable_pdl(true)(
        nvfp4_quant_static_v2_kernel, xp, xgs_tmp, xqp, xsp, rows, K);
    if (rows_pad128 != rows) {
      int const tail_tiles = ((rows_pad128 / 128) - (rows / 128)) * k_atoms;
      host::LaunchKernel((tail_tiles + 3) / 4, 128, dev)(zero_swizzle_tail_kernel, xsp, rows, rows_pad128, k_atoms);
    }
  }
}

}  // namespace qwen4_thor_quant_v2

TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm_nvfp4_quant, qwen4_thor_quant_v2::rmsnorm_nvfp4_quant);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm_add_nvfp4_quant, qwen4_thor_quant_v2::rmsnorm_add_nvfp4_quant);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm_gated_nvfp4_quant, qwen4_thor_quant_v2::rmsnorm_gated_nvfp4_quant);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(swiglu_nvfp4_quant, qwen4_thor_quant_v2::swiglu_nvfp4_quant);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(nvfp4_quant_static, qwen4_thor_quant_v2::nvfp4_quant_static);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(nvfp4_quant_dyn, qwen4_thor_quant_v2::nvfp4_quant_dyn);
