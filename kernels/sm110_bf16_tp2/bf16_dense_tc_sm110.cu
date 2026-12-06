#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ u32x8 load_weight_256b_ef(const void* ptr, uint64_t policy) {
    u32x8 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr), "l"(policy)
        : "memory");
    return r;
}

__device__ __forceinline__ u32x8 load_val_256b(const void* ptr) {
    u32x8 r;
    asm volatile(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
    return r;
}

__device__ __forceinline__ void mma16_tile(float (&acc)[4], const u32x8& low, const u32x8& high, const u32x8& b) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(low.v[2 * i]), "r"(high.v[2 * i]),
              "r"(low.v[2 * i + 1]), "r"(high.v[2 * i + 1]),
              "r"(b.v[2 * i]), "r"(b.v[2 * i + 1]));
    }
}

// Generic MT (1..4 -> M<=8, 16, 24, 32) N_TILE=16 kernel sharing weight loads across all MT B-tiles!
template <int WARPS, bool OUT_FP32, int MT>
__global__ __launch_bounds__(WARPS * 32) void bf16_gemm_k2048_n16_tc_sm110_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out_raw,
    int M,
    int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const int row_base = blockIdx.x << 4;

    constexpr int CHUNKS = 32 / WARPS;
    const int k_base = warp * (CHUNKS * 64);

    const __nv_bfloat16* wl_row = w + (int64_t)(row_base + group) * 2048;
    const __nv_bfloat16* wh_row = w + (int64_t)(row_base + 8 + group) * 2048;
    const uint64_t ef_pol = make_evict_first_policy();

    float acc[MT][4];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f;
    }
    u32x8 z = {};

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int ko = k_base + c * 64 + quarter * 16;
        const u32x8 wl = load_weight_256b_ef(wl_row + ko, ef_pol);
        const u32x8 wh = load_weight_256b_ef(wh_row + ko, ef_pol);
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int mr = t * 8 + group;
            const u32x8 xv = (mr < M) ? load_val_256b(x + (int64_t)mr * 2048 + ko) : z;
            mma16_tile(acc[t], wl, wh, xv);
        }
    }

    __shared__ float4 s_red[MT][WARPS][32];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        s_red[t][warp][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    __syncthreads();

    if (warp < MT) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        #pragma unroll
        for (int w_i = 0; w_i < WARPS; ++w_i) {
            float4 v = s_red[warp][w_i][lane];
            c0 += v.x; c1 += v.y; c2 += v.z; c3 += v.w;
        }
        const int m0 = warp * 8 + quarter * 2;
        const int m1 = m0 + 1;
        if constexpr (OUT_FP32) {
            float* out = reinterpret_cast<float*>(out_raw);
            if (m0 < M) { out[(int64_t)m0 * N + row_base + group] = c0; out[(int64_t)m0 * N + row_base + 8 + group] = c2; }
            if (m1 < M) { out[(int64_t)m1 * N + row_base + group] = c1; out[(int64_t)m1 * N + row_base + 8 + group] = c3; }
        } else {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_raw);
            if (m0 < M) { out[(int64_t)m0 * N + row_base + group] = __float2bfloat16_rn(c0); out[(int64_t)m0 * N + row_base + 8 + group] = __float2bfloat16_rn(c2); }
            if (m1 < M) { out[(int64_t)m1 * N + row_base + group] = __float2bfloat16_rn(c1); out[(int64_t)m1 * N + row_base + 8 + group] = __float2bfloat16_rn(c3); }
        }
    }
}

template <int WARPS, bool OUT_FP32, bool M_HIGH>
__global__ __launch_bounds__(WARPS * 32) void bf16_gemm_k2048_n32_tc_sm110_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out_raw,
    int M,
    int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const int row_base = blockIdx.x << 5;

    constexpr int CHUNKS = 32 / WARPS;
    const int k_base = warp * (CHUNKS * 64);

    const __nv_bfloat16* w0l = w + (int64_t)(row_base + group) * 2048;
    const __nv_bfloat16* w0h = w + (int64_t)(row_base + 8 + group) * 2048;
    const __nv_bfloat16* w1l = w + (int64_t)(row_base + 16 + group) * 2048;
    const __nv_bfloat16* w1h = w + (int64_t)(row_base + 24 + group) * 2048;
    const __nv_bfloat16* x_lo = (group < M) ? (x + (int64_t)group * 2048) : nullptr;
    const __nv_bfloat16* x_hi = (M_HIGH && (group + 8 < M)) ? (x + (int64_t)(group + 8) * 2048) : nullptr;
    const uint64_t ef_pol = make_evict_first_policy();

    float acc00[4] = {0.f, 0.f, 0.f, 0.f};
    float acc10[4] = {0.f, 0.f, 0.f, 0.f};
    float acc01[4] = {0.f, 0.f, 0.f, 0.f};
    float acc11[4] = {0.f, 0.f, 0.f, 0.f};
    u32x8 z = {};

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int ko = k_base + c * 64 + quarter * 16;
        const u32x8 xv0 = (x_lo != nullptr) ? load_val_256b(x_lo + ko) : z;
        const u32x8 xv1 = M_HIGH && (x_hi != nullptr) ? load_val_256b(x_hi + ko) : z;
        const u32x8 a0 = load_weight_256b_ef(w0l + ko, ef_pol);
        const u32x8 a1 = load_weight_256b_ef(w0h + ko, ef_pol);
        mma16_tile(acc00, a0, a1, xv0);
        if constexpr (M_HIGH) mma16_tile(acc01, a0, a1, xv1);
        const u32x8 b0 = load_weight_256b_ef(w1l + ko, ef_pol);
        const u32x8 b1 = load_weight_256b_ef(w1h + ko, ef_pol);
        mma16_tile(acc10, b0, b1, xv0);
        if constexpr (M_HIGH) mma16_tile(acc11, b0, b1, xv1);
    }

    __shared__ float4 s_red[M_HIGH ? 4 : 2][WARPS][32];
    s_red[0][warp][lane] = make_float4(acc00[0], acc00[1], acc00[2], acc00[3]);
    s_red[1][warp][lane] = make_float4(acc10[0], acc10[1], acc10[2], acc10[3]);
    if constexpr (M_HIGH) {
        s_red[2][warp][lane] = make_float4(acc01[0], acc01[1], acc01[2], acc01[3]);
        s_red[3][warp][lane] = make_float4(acc11[0], acc11[1], acc11[2], acc11[3]);
    }
    __syncthreads();

    if (warp < (M_HIGH ? 4 : 2)) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        #pragma unroll
        for (int w_i = 0; w_i < WARPS; ++w_i) {
            float4 v = s_red[warp][w_i][lane];
            c0 += v.x; c1 += v.y; c2 += v.z; c3 += v.w;
        }
        const int n_tile = warp & 1;
        const int m_tile = warp >> 1;
        const int m0 = m_tile * 8 + quarter * 2;
        const int m1 = m0 + 1;
        const int r0 = row_base + n_tile * 16 + group;
        const int r1 = r0 + 8;
        if constexpr (OUT_FP32) {
            float* out = reinterpret_cast<float*>(out_raw);
            if (m0 < M) { out[(int64_t)m0 * N + r0] = c0; out[(int64_t)m0 * N + r1] = c2; }
            if (m1 < M) { out[(int64_t)m1 * N + r0] = c1; out[(int64_t)m1 * N + r1] = c3; }
        } else {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_raw);
            if (m0 < M) { out[(int64_t)m0 * N + r0] = __float2bfloat16_rn(c0); out[(int64_t)m0 * N + r1] = __float2bfloat16_rn(c2); }
            if (m1 < M) { out[(int64_t)m1 * N + r0] = __float2bfloat16_rn(c1); out[(int64_t)m1 * N + r1] = __float2bfloat16_rn(c3); }
        }
    }
}

extern "C" int bf16_gemm_k2048_tc_out_launch(
    const void* x, const void* w, void* out, int M, int N, int warps, int out_fp32, cudaStream_t stream
) {
    if (M <= 0 || M > 32 || (N & 15) != 0) return -1;
    (void)cudaGetLastError();
    auto px = (const __nv_bfloat16*)x;
    auto pw = (const __nv_bfloat16*)w;
    if (M <= 16 && (N == 6176 || N >= 16384) && (N & 31) == 0) {
        if (M <= 8) {
            if (out_fp32) bf16_gemm_k2048_n32_tc_sm110_kernel<4, true, false><<<N>>5, 128, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n32_tc_sm110_kernel<4, false, false><<<N>>5, 128, 0, stream>>>(px, pw, out, M, N);
        } else {
            if (out_fp32) bf16_gemm_k2048_n32_tc_sm110_kernel<4, true, true><<<N>>5, 128, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n32_tc_sm110_kernel<4, false, true><<<N>>5, 128, 0, stream>>>(px, pw, out, M, N);
        }
    } else {
        int grid = N >> 4;
        if (M <= 8) {
            if (out_fp32) bf16_gemm_k2048_n16_tc_sm110_kernel<8, true, 1><<<grid, 256, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n16_tc_sm110_kernel<8, false, 1><<<grid, 256, 0, stream>>>(px, pw, out, M, N);
        } else if (M <= 16) {
            if (out_fp32) bf16_gemm_k2048_n16_tc_sm110_kernel<8, true, 2><<<grid, 256, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n16_tc_sm110_kernel<8, false, 2><<<grid, 256, 0, stream>>>(px, pw, out, M, N);
        } else if (M <= 24) {
            if (out_fp32) bf16_gemm_k2048_n16_tc_sm110_kernel<4, true, 3><<<grid, 128, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n16_tc_sm110_kernel<4, false, 3><<<grid, 128, 0, stream>>>(px, pw, out, M, N);
        } else {
            if (out_fp32) bf16_gemm_k2048_n16_tc_sm110_kernel<4, true, 4><<<grid, 128, 0, stream>>>(px, pw, out, M, N);
            else bf16_gemm_k2048_n16_tc_sm110_kernel<4, false, 4><<<grid, 128, 0, stream>>>(px, pw, out, M, N);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int bf16_gemm_k2048_tc_launch(
    const void* x, const void* w, void* out, int M, int N, int warps, cudaStream_t stream
) {
    return bf16_gemm_k2048_tc_out_launch(x, w, out, M, N, warps, 0, stream);
}
