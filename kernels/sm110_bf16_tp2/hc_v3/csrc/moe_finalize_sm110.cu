// Deterministic 1-pass top-k MoE finalize kernel for SM110a (Jetson Thor T5000, 20 SMs).
// Zero atomicAdd: accumulates slots k=0..top_k-1 in fixed slot order using FP32 FMA
// (matching FlashInfer moe_unpermute / Basalt pk_combine_span rounding contract).
// Supports input_is_expanded=true/false, topk_scales in fp32/bf16/fp16, vectorized 128-bit
// BF16x8 loads/stores, and Blackwell PDL (griddepcontrol.wait / launch_dependents).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <cstdint>

namespace qwen4_thor_v2 {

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

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

__device__ __forceinline__ float2 mul_bf16_pair(uint32_t word, float scale) {
  float2 out;
  __nv_bfloat162_raw raw;
  raw.x = static_cast<uint16_t>(word & 0xffffu);
  raw.y = static_cast<uint16_t>(word >> 16);
  __nv_bfloat162 b2(raw);
  float2 f2 = __bfloat1622float2(b2);
  out.x = __fmul_rn(f2.x, scale);
  out.y = __fmul_rn(f2.y, scale);
  return out;
}

__device__ __forceinline__ void fma_bf16_pair(uint32_t word, float scale, float2& acc) {
  __nv_bfloat162_raw raw;
  raw.x = static_cast<uint16_t>(word & 0xffffu);
  raw.y = static_cast<uint16_t>(word >> 16);
  __nv_bfloat162 b2(raw);
  float2 f2 = __bfloat1622float2(b2);
  acc.x = __fmaf_rn(f2.x, scale, acc.x);
  acc.y = __fmaf_rn(f2.y, scale, acc.y);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float2 acc) {
  __nv_bfloat162 b2 = __floats2bfloat162_rn(acc.x, acc.y);
  __nv_bfloat162_raw raw = b2;
  return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_v8_nc(void const* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr)
      : "memory");
#else
  uint4 const* p = reinterpret_cast<uint4 const*>(ptr);
  uint4 a = __ldcg(p + 0), b = __ldcg(p + 1);
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
  r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
  return r;
}

__device__ __forceinline__ void st_v8(void* ptr, u32x8 const& r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :
      : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
        "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
      : "memory");
#else
  uint4* p = reinterpret_cast<uint4*>(ptr);
  p[0] = make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]);
  p[1] = make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]);
#endif
}

template <int TOPK, int SPLIT_H, int VECS, bool EXPANDED, typename ScaleT>
__global__ void __launch_bounds__(128 / (SPLIT_H * VECS)) moe_finalize_sm110_v8_kernel(
    __nv_bfloat16 const* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int32_t const* __restrict__ mapping,
    ScaleT const* __restrict__ scales,
    int num_tokens,
    int hidden_size) {
  int const tok = blockIdx.x / SPLIT_H;
  if (tok >= num_tokens) return;
  int const split = blockIdx.x % SPLIT_H;
  int const tid = threadIdx.x;
  int const cols_per_tok = hidden_size >> 4;  // hidden / 16 (32B u32x8)

  int32_t rows[TOPK];
  float w[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    int32_t m = mapping[tok * TOPK + k];
    rows[k] = m;
    w[k] = (m >= 0) ? to_float(scales[tok * TOPK + k]) : 0.0f;
  }

  pdl_wait();

  u32x8 const* in_v = reinterpret_cast<u32x8 const*>(in);
  u32x8* out_v = reinterpret_cast<u32x8*>(out);

#pragma unroll
  for (int v_i = 0; v_i < VECS; ++v_i) {
    int const col16 = (split * VECS + v_i) * blockDim.x + tid;
    if (col16 < cols_per_tok) {
      float2 acc[8];
      bool started = false;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        int32_t const m = rows[k];
        if (m >= 0) {
          int64_t const row_idx = EXPANDED ? (static_cast<int64_t>(tok) * TOPK + k) : static_cast<int64_t>(m);
          u32x8 const v = ld_v8_nc(&in_v[row_idx * cols_per_tok + col16]);
          float const wk = w[k];
          if (!started) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = mul_bf16_pair(v.v[j], wk);
            started = true;
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) fma_bf16_pair(v.v[j], wk, acc[j]);
          }
        }
      }
      u32x8 out_u;
#pragma unroll
      for (int j = 0; j < 8; ++j) out_u.v[j] = pack_bf16_pair(acc[j]);
      st_v8(&out_v[static_cast<int64_t>(tok) * cols_per_tok + col16], out_u);
    }
  }
  pdl_launch_dependents();
}

template <int TOPK, int SPLIT_H, int VECS, bool EXPANDED, typename ScaleT>
__global__ void __launch_bounds__(256 / (SPLIT_H * VECS)) moe_finalize_sm110_kernel(
    __nv_bfloat16 const* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int32_t const* __restrict__ mapping,
    ScaleT const* __restrict__ scales,
    int num_tokens,
    int hidden_size) {
  int const tok = blockIdx.x / SPLIT_H;
  if (tok >= num_tokens) return;
  int const split = blockIdx.x % SPLIT_H;
  int const tid = threadIdx.x;
  int const cols_per_tok = hidden_size >> 3;

  int32_t rows[TOPK];
  float w[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    int32_t m = mapping[tok * TOPK + k];
    rows[k] = m;
    w[k] = (m >= 0) ? to_float(scales[tok * TOPK + k]) : 0.0f;
  }

  pdl_wait();

  uint4 const* in_v = reinterpret_cast<uint4 const*>(in);
  uint4* out_v = reinterpret_cast<uint4*>(out);

#pragma unroll
  for (int v_i = 0; v_i < VECS; ++v_i) {
    int const col8 = (split * VECS + v_i) * blockDim.x + tid;
    if (col8 < cols_per_tok) {
      float2 acc0{0.0f, 0.0f}, acc1{0.0f, 0.0f}, acc2{0.0f, 0.0f}, acc3{0.0f, 0.0f};
      bool started = false;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        int32_t const m = rows[k];
        if (m >= 0) {
          int64_t const row_idx = EXPANDED ? (static_cast<int64_t>(tok) * TOPK + k) : static_cast<int64_t>(m);
          uint4 const v = __ldcg(&in_v[row_idx * cols_per_tok + col8]);
          float const wk = w[k];
          if (!started) {
            acc0 = mul_bf16_pair(v.x, wk);
            acc1 = mul_bf16_pair(v.y, wk);
            acc2 = mul_bf16_pair(v.z, wk);
            acc3 = mul_bf16_pair(v.w, wk);
            started = true;
          } else {
            fma_bf16_pair(v.x, wk, acc0);
            fma_bf16_pair(v.y, wk, acc1);
            fma_bf16_pair(v.z, wk, acc2);
            fma_bf16_pair(v.w, wk, acc3);
          }
        }
      }
      uint4 out_u;
      out_u.x = pack_bf16_pair(acc0);
      out_u.y = pack_bf16_pair(acc1);
      out_u.z = pack_bf16_pair(acc2);
      out_u.w = pack_bf16_pair(acc3);
      out_v[static_cast<int64_t>(tok) * cols_per_tok + col8] = out_u;
    }
  }
  pdl_launch_dependents();
}

template <int TOPK, bool EXPANDED, typename ScaleT>
__global__ void __launch_bounds__(256) moe_finalize_sm110_general_kernel(
    __nv_bfloat16 const* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int32_t const* __restrict__ mapping,
    ScaleT const* __restrict__ scales,
    int num_tokens,
    int hidden_size) {
  int const cols_per_tok = hidden_size >> 3;
  int const tid = threadIdx.x;
  __shared__ int32_t s_rows[TOPK];
  __shared__ float s_w[TOPK];
  uint4 const* in_v = reinterpret_cast<uint4 const*>(in);
  uint4* out_v = reinterpret_cast<uint4*>(out);

  for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
    if (tid < TOPK) {
      int32_t m = mapping[tok * TOPK + tid];
      s_rows[tid] = m;
      s_w[tid] = (m >= 0) ? to_float(scales[tok * TOPK + tid]) : 0.0f;
    }
    if (tok == blockIdx.x) pdl_wait();
    __syncthreads();

    for (int col8 = tid; col8 < cols_per_tok; col8 += blockDim.x) {
      float2 acc0{0.0f, 0.0f}, acc1{0.0f, 0.0f}, acc2{0.0f, 0.0f}, acc3{0.0f, 0.0f};
      bool started = false;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        int32_t const m = s_rows[k];
        if (m >= 0) {
          int64_t const row_idx = EXPANDED ? (static_cast<int64_t>(tok) * TOPK + k) : static_cast<int64_t>(m);
          uint4 const v = __ldcg(&in_v[row_idx * cols_per_tok + col8]);
          float const wk = s_w[k];
          if (!started) {
            acc0 = mul_bf16_pair(v.x, wk);
            acc1 = mul_bf16_pair(v.y, wk);
            acc2 = mul_bf16_pair(v.z, wk);
            acc3 = mul_bf16_pair(v.w, wk);
            started = true;
          } else {
            fma_bf16_pair(v.x, wk, acc0);
            fma_bf16_pair(v.y, wk, acc1);
            fma_bf16_pair(v.z, wk, acc2);
            fma_bf16_pair(v.w, wk, acc3);
          }
        }
      }
      uint4 out_u;
      out_u.x = pack_bf16_pair(acc0);
      out_u.y = pack_bf16_pair(acc1);
      out_u.z = pack_bf16_pair(acc2);
      out_u.w = pack_bf16_pair(acc3);
      out_v[static_cast<int64_t>(tok) * cols_per_tok + col8] = out_u;
    }
    __syncthreads();
  }
  pdl_launch_dependents();
}

void launch_pdl_kernel(cudaStream_t stream, dim3 grid, dim3 block, void const* fn, void** args, bool enable_pdl) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  if (enable_pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  cudaLaunchKernelExC(&cfg, fn, args);
}

template <int TOPK, bool EXPANDED, typename ScaleT>
void dispatch_scale(
    __nv_bfloat16 const* in, __nv_bfloat16* out, int32_t const* mapping, ScaleT const* scales,
    int num_tokens, int hidden_size, bool enable_pdl, cudaStream_t stream) {
  void* args[] = {&in, &out, &mapping, &scales, &num_tokens, &hidden_size};
  bool const aligned32 = ((reinterpret_cast<uintptr_t>(in) & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out) & 31) == 0) &&
                         ((hidden_size & 15) == 0);
  if (hidden_size == 2048 && aligned32) {
    if (num_tokens <= 2) {
      launch_pdl_kernel(stream, dim3(num_tokens * 4), dim3(32), (void const*)moe_finalize_sm110_v8_kernel<TOPK, 4, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else if (num_tokens <= 8) {
      launch_pdl_kernel(stream, dim3(num_tokens * 2), dim3(64), (void const*)moe_finalize_sm110_v8_kernel<TOPK, 2, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else if (num_tokens <= 1024) {
      launch_pdl_kernel(stream, dim3(num_tokens), dim3(128), (void const*)moe_finalize_sm110_v8_kernel<TOPK, 1, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else {
      launch_pdl_kernel(stream, dim3(num_tokens), dim3(64), (void const*)moe_finalize_sm110_v8_kernel<TOPK, 1, 2, EXPANDED, ScaleT>, args, enable_pdl);
    }
  } else if (hidden_size == 2048) {
    if (num_tokens <= 2) {
      launch_pdl_kernel(stream, dim3(num_tokens * 8), dim3(32), (void const*)moe_finalize_sm110_kernel<TOPK, 8, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else if (num_tokens <= 5) {
      launch_pdl_kernel(stream, dim3(num_tokens * 4), dim3(64), (void const*)moe_finalize_sm110_kernel<TOPK, 4, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else if (num_tokens <= 8) {
      launch_pdl_kernel(stream, dim3(num_tokens * 2), dim3(128), (void const*)moe_finalize_sm110_kernel<TOPK, 2, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else if (num_tokens <= 1024) {
      launch_pdl_kernel(stream, dim3(num_tokens), dim3(256), (void const*)moe_finalize_sm110_kernel<TOPK, 1, 1, EXPANDED, ScaleT>, args, enable_pdl);
    } else {
      launch_pdl_kernel(stream, dim3(num_tokens), dim3(128), (void const*)moe_finalize_sm110_kernel<TOPK, 1, 2, EXPANDED, ScaleT>, args, enable_pdl);
    }
  } else {
    int grid = std::min(num_tokens, 160);
    launch_pdl_kernel(stream, dim3(grid), dim3(256), (void const*)moe_finalize_sm110_general_kernel<TOPK, EXPANDED, ScaleT>, args, enable_pdl);
  }
}

void moe_finalize_sm110(
    tvm::ffi::TensorView permuted_input,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView mapping,
    tvm::ffi::TensorView topk_scales,
    int64_t num_tokens,
    int64_t top_k,
    int64_t input_is_expanded,
    int64_t enable_pdl) {
  if (num_tokens <= 0) return;
  int const nt = static_cast<int>(num_tokens);
  int const H = static_cast<int>(output.size(1));
  TVM_FFI_ICHECK_EQ(top_k, 8) << "moe_finalize_sm110: only top_k=8 supported currently";
  TVM_FFI_ICHECK_EQ(H % 8, 0) << "hidden_size must be divisible by 8";

  DLDevice dev = output.device();
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));
  auto const* inp = static_cast<__nv_bfloat16 const*>(permuted_input.data_ptr());
  auto* outp = static_cast<__nv_bfloat16*>(output.data_ptr());
  auto const* mapp = static_cast<int32_t const*>(mapping.data_ptr());
  bool exp = input_is_expanded != 0;
  bool pdl = enable_pdl != 0;
  auto dt = topk_scales.dtype();
  if (dt.code == kDLFloat && dt.bits == 32) {
    if (exp) dispatch_scale<8, true>(inp, outp, mapp, static_cast<float const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
    else dispatch_scale<8, false>(inp, outp, mapp, static_cast<float const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
  } else if (dt.code == kDLBfloat && dt.bits == 16) {
    if (exp) dispatch_scale<8, true>(inp, outp, mapp, static_cast<__nv_bfloat16 const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
    else dispatch_scale<8, false>(inp, outp, mapp, static_cast<__nv_bfloat16 const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
  } else {
    TVM_FFI_ICHECK(dt.code == kDLFloat && dt.bits == 16) << "topk_scales must be fp32, bf16, or fp16";
    if (exp) dispatch_scale<8, true>(inp, outp, mapp, static_cast<__half const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
    else dispatch_scale<8, false>(inp, outp, mapp, static_cast<__half const*>(topk_scales.data_ptr()), nt, H, pdl, stream);
  }
}

}  // namespace qwen4_thor_v2

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_finalize_sm110, qwen4_thor_v2::moe_finalize_sm110);
