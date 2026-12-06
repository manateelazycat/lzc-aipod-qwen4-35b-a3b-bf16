#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template <bool IS_SIGMOID, bool STRIDED_Z>
__global__ __launch_bounds__(128) void rms_norm_gated_d128_sm110_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_groups,
    int nv_heads,
    int64_t z_row_stride,
    int64_t z_head_stride,
    float eps
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_idx = blockIdx.x * 4 + warp_in_cta;
    if (group_idx >= total_groups) return;

    const int64_t x_off = (int64_t)group_idx * 128 + lane * 4;
    int64_t z_off;
    if constexpr (STRIDED_Z) {
        const int row = group_idx / nv_heads;
        const int h = group_idx - row * nv_heads;
        z_off = (int64_t)row * z_row_stride + (int64_t)h * z_head_stride + lane * 4;
    } else {
        z_off = x_off;
    }
    const int64_t w_off = lane * 4;

    const uint2 xv = *reinterpret_cast<const uint2*>(x + x_off);
    const uint2 zv = *reinterpret_cast<const uint2*>(z + z_off);
    const uint2 wv = *reinterpret_cast<const uint2*>(w + w_off);

    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);

    const float2 xf0 = __bfloat1622float2(xp[0]);
    const float2 xf1 = __bfloat1622float2(xp[1]);
    const float2 zf0 = __bfloat1622float2(zp[0]);
    const float2 zf1 = __bfloat1622float2(zp[1]);
    const float2 wf0 = __bfloat1622float2(wp[0]);
    const float2 wf1 = __bfloat1622float2(wp[1]);

    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, mask);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    auto gate_fn = [](float v) -> float {
        const float sig = 1.0f / (1.0f + __expf(-v));
        return IS_SIGMOID ? sig : (v * sig);
    };

    const float2 o0 = make_float2(
        (xf0.x * inv_rms) * wf0.x * gate_fn(zf0.x),
        (xf0.y * inv_rms) * wf0.y * gate_fn(zf0.y)
    );
    const float2 o1 = make_float2(
        (xf1.x * inv_rms) * wf1.x * gate_fn(zf1.x),
        (xf1.y * inv_rms) * wf1.y * gate_fn(zf1.y)
    );

    uint2 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __float22bfloat162_rn(o0);
    op[1] = __float22bfloat162_rn(o1);
    *reinterpret_cast<uint2*>(out + x_off) = ov;
}

extern "C" int gdn_rms_norm_gated_d128_launch(
    const void* x,
    const void* z,
    const void* w,
    void* out,
    int total_groups,
    int nv_heads,
    int64_t z_row_stride,
    int64_t z_head_stride,
    float eps,
    int is_sigmoid,
    int strided_z,
    cudaStream_t stream
) {
    if (total_groups <= 0) return 0;
    (void)cudaGetLastError();
    const int grid = (total_groups + 3) / 4;
    if (is_sigmoid) {
        if (strided_z) {
            rms_norm_gated_d128_sm110_kernel<true, true><<<grid, 128, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
                (__nv_bfloat16*)out, total_groups, nv_heads, z_row_stride, z_head_stride, eps);
        } else {
            rms_norm_gated_d128_sm110_kernel<true, false><<<grid, 128, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
                (__nv_bfloat16*)out, total_groups, nv_heads, z_row_stride, z_head_stride, eps);
        }
    } else {
        if (strided_z) {
            rms_norm_gated_d128_sm110_kernel<false, true><<<grid, 128, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
                (__nv_bfloat16*)out, total_groups, nv_heads, z_row_stride, z_head_stride, eps);
        } else {
            rms_norm_gated_d128_sm110_kernel<false, false><<<grid, 128, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
                (__nv_bfloat16*)out, total_groups, nv_heads, z_row_stride, z_head_stride, eps);
        }
    }
    return (int)cudaGetLastError();
}
