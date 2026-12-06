#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ uint64_t make_ef_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ u32x8 load_weight_256b(const void* ptr, uint64_t pol) {
    u32x8 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr), "l"(pol)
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

template <int MT>
__global__ __launch_bounds__(256) void bf16_shared_w13_gate_tc_sm110_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w13,
    const __nv_bfloat16* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ inter,
    float* __restrict__ gate_sig,
    int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const int k_base = warp * 256;
    const uint64_t pol = make_ef_policy();
    u32x8 z = {};

    if (blockIdx.x == 32) {
        if (w_gate == nullptr) {
            if (threadIdx.x < M) gate_sig[threadIdx.x] = 1.0f;
            return;
        }
        __shared__ float s_gpart[8][32];
        float acc[MT][4];
        #pragma unroll
        for (int t = 0; t < MT; ++t) { acc[t][0]=0.f; acc[t][1]=0.f; acc[t][2]=0.f; acc[t][3]=0.f; }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ko = k_base + c * 64 + quarter * 16;
            const u32x8 wg = (group == 0) ? load_weight_256b(w_gate + ko, pol) : z;
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int mr = t * 8 + group;
                const u32x8 xv = (mr < M) ? load_val_256b(x + (int64_t)mr * 2048 + ko) : z;
                mma16_tile(acc[t], wg, z, xv);
            }
        }
        if (group == 0) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                s_gpart[warp][t * 8 + quarter * 2 + 0] = acc[t][0];
                s_gpart[warp][t * 8 + quarter * 2 + 1] = acc[t][1];
            }
        }
        __syncthreads();
        if (threadIdx.x < M) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_gpart[w][threadIdx.x];
            gate_sig[threadIdx.x] = 1.0f / (1.0f + expf(-sum));
        }
        return;
    }

    const int r_base = blockIdx.x << 3;
    float acc[MT][4];
    #pragma unroll
    for (int t = 0; t < MT; ++t) { acc[t][0]=0.f; acc[t][1]=0.f; acc[t][2]=0.f; acc[t][3]=0.f; }
    const __nv_bfloat16* wg_row = w13 + (int64_t)(r_base + group) * 2048;
    const __nv_bfloat16* wu_row = w13 + (int64_t)(r_base + 256 + group) * 2048;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int ko = k_base + c * 64 + quarter * 16;
        const u32x8 wg = load_weight_256b(wg_row + ko, pol);
        const u32x8 wu = load_weight_256b(wu_row + ko, pol);
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int mr = t * 8 + group;
            const u32x8 xv = (mr < M) ? load_val_256b(x + (int64_t)mr * 2048 + ko) : z;
            mma16_tile(acc[t], wg, wu, xv);
        }
    }

    __shared__ float4 s_red[MT][8][32];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        s_red[t][warp][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    __syncthreads();

    if (warp < MT) {
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float4 v = s_red[warp][w][lane];
            g0 += v.x; g1 += v.y; u0 += v.z; u1 += v.w;
        }
        const int r = r_base + group;
        const int m0 = warp * 8 + quarter * 2;
        const int m1 = m0 + 1;
        if (m0 < M) inter[(int64_t)m0 * 256 + r] = __float2bfloat16_rn((g0 / (1.0f + expf(-g0))) * u0);
        if (m1 < M) inter[(int64_t)m1 * 256 + r] = __float2bfloat16_rn((g1 / (1.0f + expf(-g1))) * u1);
    }
}

template <int MT>
__global__ __launch_bounds__(64) void bf16_shared_w2_scale_tc_sm110_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ gate_sig,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const int col_base = blockIdx.x << 4;
    const int k_base = warp * 128;
    const uint64_t pol = make_ef_policy();

    const __nv_bfloat16* wl_row = w2 + (int64_t)(col_base + group) * 256;
    const __nv_bfloat16* wh_row = w2 + (int64_t)(col_base + 8 + group) * 256;
    u32x8 z = {};

    const int ko0 = k_base + quarter * 16;
    const int ko1 = ko0 + 64;
    const u32x8 wl0 = load_weight_256b(wl_row + ko0, pol);
    const u32x8 wh0 = load_weight_256b(wh_row + ko0, pol);
    const u32x8 wl1 = load_weight_256b(wl_row + ko1, pol);
    const u32x8 wh1 = load_weight_256b(wh_row + ko1, pol);

    float acc[MT][4];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t][0]=0.f; acc[t][1]=0.f; acc[t][2]=0.f; acc[t][3]=0.f;
        const int mr = t * 8 + group;
        const u32x8 iv0 = (mr < M) ? load_val_256b(inter + (int64_t)mr * 256 + ko0) : z;
        const u32x8 iv1 = (mr < M) ? load_val_256b(inter + (int64_t)mr * 256 + ko1) : z;
        mma16_tile(acc[t], wl0, wh0, iv0);
        mma16_tile(acc[t], wl1, wh1, iv1);
    }

    __shared__ float4 s_red[MT][32];
    if (warp == 1) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) s_red[t][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            float4 v1 = s_red[t][lane];
            const float a0 = acc[t][0] + v1.x;
            const float a1 = acc[t][1] + v1.y;
            const float a2 = acc[t][2] + v1.z;
            const float a3 = acc[t][3] + v1.w;
            const int m0 = t * 8 + quarter * 2;
            const int m1 = m0 + 1;
            if (m0 < M) {
                const float gs0 = gate_sig[m0];
                out[(int64_t)m0 * 2048 + col_base + group]     = __float2bfloat16_rn(a0 * gs0);
                out[(int64_t)m0 * 2048 + col_base + 8 + group] = __float2bfloat16_rn(a2 * gs0);
            }
            if (m1 < M) {
                const float gs1 = gate_sig[m1];
                out[(int64_t)m1 * 2048 + col_base + group]     = __float2bfloat16_rn(a1 * gs1);
                out[(int64_t)m1 * 2048 + col_base + 8 + group] = __float2bfloat16_rn(a3 * gs1);
            }
        }
    }
}

extern "C" int bf16_shared_expert_launch(
    const void* x, const void* w13, const void* w2, const void* w_gate,
    void* out, void* scratch_inter, void* scratch_gate_sig, int M, cudaStream_t stream
) {
    if (M <= 0 || M > 32) return -1;
    (void)cudaGetLastError();
    auto px = (const __nv_bfloat16*)x;
    auto pw13 = (const __nv_bfloat16*)w13;
    auto pw2 = (const __nv_bfloat16*)w2;
    auto pwg = (const __nv_bfloat16*)w_gate;
    auto pi = (__nv_bfloat16*)scratch_inter;
    auto pgs = (float*)scratch_gate_sig;
    auto po = (__nv_bfloat16*)out;
    if (M <= 8) {
        bf16_shared_w13_gate_tc_sm110_kernel<1><<<33, 256, 0, stream>>>(px, pw13, pwg, pi, pgs, M);
        bf16_shared_w2_scale_tc_sm110_kernel<1><<<128, 64, 0, stream>>>(pi, pw2, pgs, po, M);
    } else if (M <= 16) {
        bf16_shared_w13_gate_tc_sm110_kernel<2><<<33, 256, 0, stream>>>(px, pw13, pwg, pi, pgs, M);
        bf16_shared_w2_scale_tc_sm110_kernel<2><<<128, 64, 0, stream>>>(pi, pw2, pgs, po, M);
    } else if (M <= 24) {
        bf16_shared_w13_gate_tc_sm110_kernel<3><<<33, 256, 0, stream>>>(px, pw13, pwg, pi, pgs, M);
        bf16_shared_w2_scale_tc_sm110_kernel<3><<<128, 64, 0, stream>>>(pi, pw2, pgs, po, M);
    } else {
        bf16_shared_w13_gate_tc_sm110_kernel<4><<<33, 256, 0, stream>>>(px, pw13, pwg, pi, pgs, M);
        bf16_shared_w2_scale_tc_sm110_kernel<4><<<128, 64, 0, stream>>>(pi, pw2, pgs, po, M);
    }
    return (int)cudaGetLastError();
}
