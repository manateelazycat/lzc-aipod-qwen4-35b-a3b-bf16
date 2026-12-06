#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct alignas(32) u32x8 {
    uint32_t v[8];
};

struct alignas(16) ExpertGroup {
    int32_t expert_id;
    int32_t count;
    uint64_t mk_packed; // 8 packed uint8_t (m*8+k) -> 1-cycle bit-shift, ZERO stack frame!
};

__device__ __forceinline__ uint64_t make_ef_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ u32x8 load_weight_256b_ef(const void* ptr, uint64_t pol) {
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

template <typename IdT>
__global__ __launch_bounds__(256) void bf16_moe_dedup_groups_sm110_kernel(
    const IdT* __restrict__ topk_ids,
    ExpertGroup* __restrict__ groups,
    int* __restrict__ d_num_groups,
    int M
) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint8_t s_mk[256][32];
    __shared__ int s_num_groups;

    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    if (tid == 0) s_num_groups = 0;
    __syncthreads();

    const int total = M << 3;
    if (tid < total) {
        const int e = (int)topk_ids[tid];
        if ((unsigned)e < 256u) {
            const uint32_t pos = atomicAdd(&s_cnt[e], 1u);
            if (pos < 32u) s_mk[e][pos] = (uint8_t)tid;
        }
    }
    __syncthreads();

    const uint32_t cnt = s_cnt[tid];
    if (cnt > 0u) {
        const uint32_t n_chunks = (cnt + 7u) >> 3;
        const int base_g = atomicAdd(&s_num_groups, (int)n_chunks);
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t off = ch << 3;
            const uint32_t cur = (cnt - off > 8u) ? 8u : (cnt - off);
            uint64_t packed = 0ULL;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < (int)cur) packed |= ((uint64_t)s_mk[tid][off + j]) << (j * 8);
            }
            ExpertGroup gd;
            gd.expert_id = tid;
            gd.count = (int32_t)cur;
            gd.mk_packed = packed;
            groups[base_g + ch] = gd;
        }
    }
    __syncthreads();
    if (tid == 0) *d_num_groups = s_num_groups;
}

// Persistent 0-stack W13 TC kernel (160 CTAs = 8 CTAs/SM on Thor 20 SMs, ZERO empty CTAs, ZERO stack frame!)
template <bool INTERLEAVED>
__global__ __launch_bounds__(256) void bf16_moe_w13_tc_dedup_v3_sm110_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w13,
    const ExpertGroup* __restrict__ groups,
    const int* __restrict__ d_num_groups,
    __nv_bfloat16* __restrict__ inter
) {
    const int ng = *d_num_groups;
    const int total_tiles = ng << 5; // 32 row-tiles per group
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const int k_base = warp * 256;
    const uint64_t pol = make_ef_policy();
    __shared__ float4 s_red[8][32];
    u32x8 z = {};

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int g = tile >> 5;
        const int r_base = (tile & 31) << 3;
        const ExpertGroup gd = groups[g];
        const int e = gd.expert_id;
        const int cnt = gd.count;
        const uint64_t mkp = gd.mk_packed;
        const int mk_grp = (int)((mkp >> (group * 8)) & 0xFFULL);

        const __nv_bfloat16* e_base = w13 + (int64_t)e * (512LL * 2048LL);
        const __nv_bfloat16* wg_row;
        const __nv_bfloat16* wu_row;
        if constexpr (INTERLEAVED) {
            wg_row = e_base + (int64_t)(2 * (r_base + group)) * 2048;
            wu_row = wg_row + 2048;
        } else {
            wg_row = e_base + (int64_t)(r_base + group) * 2048;
            wu_row = e_base + (int64_t)(r_base + 256 + group) * 2048;
        }
        const __nv_bfloat16* x_row = (group < cnt) ? (x + (int64_t)(mk_grp >> 3) * 2048) : nullptr;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const int ko0 = k_base + quarter * 16;
        u32x8 wg = load_weight_256b_ef(wg_row + ko0, pol);
        u32x8 wu = load_weight_256b_ef(wu_row + ko0, pol);
        u32x8 xv = (x_row != nullptr) ? load_val_256b(x_row + ko0) : z;

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int ko_n = k_base + (c + 1) * 64 + quarter * 16;
            const u32x8 wg_n = load_weight_256b_ef(wg_row + ko_n, pol);
            const u32x8 wu_n = load_weight_256b_ef(wu_row + ko_n, pol);
            const u32x8 xv_n = (x_row != nullptr) ? load_val_256b(x_row + ko_n) : z;
            mma16_tile(acc, wg, wu, xv);
            wg = wg_n; wu = wu_n; xv = xv_n;
        }
        mma16_tile(acc, wg, wu, xv);

        s_red[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();

        if (warp == 0) {
            float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 v = s_red[w][lane];
                g0 += v.x; g1 += v.y; u0 += v.z; u1 += v.w;
            }
            const int r = r_base + group;
            const int s0 = quarter * 2;
            const int s1 = s0 + 1;
            __nv_bfloat16* inter_g = inter + (int64_t)g * (8 * 256);
            if (s0 < cnt) inter_g[s0 * 256 + r] = __float2bfloat16_rn((g0 / (1.0f + expf(-g0))) * u0);
            if (s1 < cnt) inter_g[s1 * 256 + r] = __float2bfloat16_rn((g1 / (1.0f + expf(-g1))) * u1);
        }
        __syncthreads();
    }
}

// Persistent 0-stack W2 TC kernel (64 cols/CTA, 4 warps, ZERO smem, ZERO syncthreads, ZERO empty CTAs!)
__global__ __launch_bounds__(128) void bf16_moe_w2_tc_dedup_v3_sm110_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ topk_weights,
    const ExpertGroup* __restrict__ groups,
    const int* __restrict__ d_num_groups,
    __nv_bfloat16* __restrict__ part_out,
    float rsf
) {
    const int ng = *d_num_groups;
    const int total_tiles = ng << 5; // 32 col-tiles per group (64 cols/tile)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quarter = lane & 3;
    const uint64_t pol = make_ef_policy();
    u32x8 z = {};

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int g = tile >> 5;
        const int col_base = ((tile & 31) << 6) + (warp << 4);
        const ExpertGroup gd = groups[g];
        const int e = gd.expert_id;
        const int cnt = gd.count;
        const uint64_t mkp = gd.mk_packed;

        const __nv_bfloat16* e_base = w2 + (int64_t)e * (2048LL * 256LL);
        const __nv_bfloat16* wl_row = e_base + (int64_t)(col_base + group) * 256;
        const __nv_bfloat16* wh_row = e_base + (int64_t)(col_base + 8 + group) * 256;
        const __nv_bfloat16* in_row = (group < cnt) ? (inter + (int64_t)g * (8 * 256) + group * 256) : nullptr;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const int ko0 = quarter * 16;
        u32x8 wl = load_weight_256b_ef(wl_row + ko0, pol);
        u32x8 wh = load_weight_256b_ef(wh_row + ko0, pol);
        u32x8 iv = (in_row != nullptr) ? load_val_256b(in_row + ko0) : z;

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int ko_n = (c + 1) * 64 + quarter * 16;
            const u32x8 wl_n = load_weight_256b_ef(wl_row + ko_n, pol);
            const u32x8 wh_n = load_weight_256b_ef(wh_row + ko_n, pol);
            const u32x8 iv_n = (in_row != nullptr) ? load_val_256b(in_row + ko_n) : z;
            mma16_tile(acc, wl, wh, iv);
            wl = wl_n; wh = wh_n; iv = iv_n;
        }
        mma16_tile(acc, wl, wh, iv);

        const int s0 = quarter * 2;
        const int s1 = s0 + 1;
        if (s0 < cnt) {
            const int mk0 = (int)((mkp >> (s0 * 8)) & 0xFFULL);
            const float tw0 = topk_weights[mk0] * rsf;
            part_out[(int64_t)mk0 * 2048 + col_base + group]     = __float2bfloat16_rn(acc[0] * tw0);
            part_out[(int64_t)mk0 * 2048 + col_base + 8 + group] = __float2bfloat16_rn(acc[2] * tw0);
        }
        if (s1 < cnt) {
            const int mk1 = (int)((mkp >> (s1 * 8)) & 0xFFULL);
            const float tw1 = topk_weights[mk1] * rsf;
            part_out[(int64_t)mk1 * 2048 + col_base + group]     = __float2bfloat16_rn(acc[1] * tw1);
            part_out[(int64_t)mk1 * 2048 + col_base + 8 + group] = __float2bfloat16_rn(acc[3] * tw1);
        }
    }
}

__global__ __launch_bounds__(128) void bf16_moe_reduce8_sm110_kernel(
    const __nv_bfloat16* __restrict__ part_out,
    __nv_bfloat16* __restrict__ out
) {
    const int m = blockIdx.x >> 1;
    const int half = blockIdx.x & 1;
    const int vec_idx = half * 128 + threadIdx.x;
    const uint4* base = reinterpret_cast<const uint4*>(part_out + (int64_t)m * (8 * 2048));
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 v = base[k * 256 + vec_idx];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            s[2 * i]     += f.x;
            s[2 * i + 1] += f.y;
        }
    }
    uint4 res;
    __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rp[i] = __floats2bfloat162_rn(s[2 * i], s[2 * i + 1]);
    reinterpret_cast<uint4*>(out + (int64_t)m * 2048)[vec_idx] = res;
}

extern "C" int bf16_moe_tc_dedup_launch(
    const void* x, const void* w13, const void* w2,
    const void* topk_ids, const void* topk_weights,
    void* out, void* scratch_groups, void* scratch_num_groups,
    void* scratch_inter, void* scratch_part_out,
    int M, float rsf, int interleaved, int ids_is_int64, cudaStream_t stream
) {
    if (M <= 0 || M > 32) return -1;
    (void)cudaGetLastError();
    auto groups = reinterpret_cast<ExpertGroup*>(scratch_groups);
    auto d_ng = reinterpret_cast<int*>(scratch_num_groups);
    if (ids_is_int64) {
        bf16_moe_dedup_groups_sm110_kernel<int64_t><<<1, 256, 0, stream>>>(
            reinterpret_cast<const int64_t*>(topk_ids), groups, d_ng, M);
    } else {
        bf16_moe_dedup_groups_sm110_kernel<int32_t><<<1, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(topk_ids), groups, d_ng, M);
    }
    const int pgrid_w13 = (M <= 2) ? 160 : 240;
    const int pgrid_w2  = (M <= 2) ? 160 : 240;
    if (interleaved) {
        bf16_moe_w13_tc_dedup_v3_sm110_kernel<true><<<pgrid_w13, 256, 0, stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w13, groups, d_ng, (__nv_bfloat16*)scratch_inter);
    } else {
        bf16_moe_w13_tc_dedup_v3_sm110_kernel<false><<<pgrid_w13, 256, 0, stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w13, groups, d_ng, (__nv_bfloat16*)scratch_inter);
    }
    bf16_moe_w2_tc_dedup_v3_sm110_kernel<<<pgrid_w2, 128, 0, stream>>>(
        (const __nv_bfloat16*)scratch_inter, (const __nv_bfloat16*)w2,
        (const float*)topk_weights, groups, d_ng, (__nv_bfloat16*)scratch_part_out, rsf);
    bf16_moe_reduce8_sm110_kernel<<<M * 2, 128, 0, stream>>>(
        (const __nv_bfloat16*)scratch_part_out, (__nv_bfloat16*)out);
    return (int)cudaGetLastError();
}
