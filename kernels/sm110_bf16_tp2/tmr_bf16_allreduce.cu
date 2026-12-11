#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
template <typename K, typename... Args>
static inline void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, K kernel, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

#include <string.h>

namespace {
__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_nc_gpu_v4(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const uint4 *p) {
    uint4 v;
#if __CUDA_ARCH__ >= 900
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.relaxed.sys.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy) : "memory");
#else
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#endif
    return v;
}
__device__ __forceinline__ void st_relaxed_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys_v4(uint4 *p, uint4 v) {
#if __CUDA_ARCH__ >= 900
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.relaxed.sys.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
#else
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}
__device__ __forceinline__ void st_release_gpu(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }

constexpr int C_SEQ = 0, C_NBYTES = 1, C_ERROR = 2, C_PEER = 3, C_SLOT_NBYTES = 4, C_HCA = 6;

__device__ __forceinline__ bool tmr_host_faulted(const uint32_t *ctrl) {
    return ld_relaxed_sys_u32(ctrl + C_ERROR) != 0u;
}

__device__ __forceinline__ uint4 bf16_sum_pack(uint4 a, uint4 b) {
    uint4 r;
    const __nv_bfloat162 *pa = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *pb = reinterpret_cast<const __nv_bfloat162 *>(&b);
    __nv_bfloat162 *pr = reinterpret_cast<__nv_bfloat162 *>(&r);
    #pragma unroll
    for (int k = 0; k < 4; ++k) pr[k] = __hadd2(pa[k], pb[k]);
    return r;
}

__global__ void __launch_bounds__(512) tmr_bf16_allreduce_1cta_kernel(
    const uint4 *__restrict__ in, uint4 *__restrict__ out, int n_packs, uint32_t nbytes,
    char *recv_base, char *flag_base, char *send_base, uint32_t *ctrl,
    long long slot_bytes, uint32_t *epoch, uint32_t *poison,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca)
{
    const int tid = threadIdx.x;
    const int peer = 1 - rank;
    const bool has0 = (tid < n_packs);
    const bool has1 = (tid + blockDim.x < n_packs);



    pdl_wait();
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    uint4 *send_slot = reinterpret_cast<uint4 *>(send_base + (long long)slot * slot_bytes);
    if (ld_relaxed_gpu(poison) != 0u) return;

    uint4 v0 = {0, 0, 0, 0}, v1 = {0, 0, 0, 0};
    if (has0) { v0 = ld_nc_gpu_v4(in + tid); st_relaxed_sys_v4(send_slot + tid, v0); }
    if (has1) { v1 = ld_nc_gpu_v4(in + tid + blockDim.x); st_relaxed_sys_v4(send_slot + tid + blockDim.x, v1); }
    for (int i = tid + 2 * blockDim.x; i < n_packs; i += blockDim.x) {
        st_relaxed_sys_v4(send_slot + i, ld_nc_gpu_v4(in + i));
    }
    __syncthreads();

    if (tid == 0) {
        st_relaxed_sys(ctrl + C_NBYTES, nbytes);
        st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
        fence_sc_sys();
        st_release_sys(ctrl + C_SEQ, seq);
    }
    pdl_trigger();

    if (tid < n_hca) {
        const uint32_t *flag = reinterpret_cast<const uint32_t *>(
            flag_base + (((long long)peer * slots + slot) * n_hca + tid) * flag_stride);
        uint64_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if ((polls & 1023u) == 1023u && tmr_host_faulted(ctrl)) {
                st_release_gpu(poison, seq);
                break;
            }
            if (++polls >= spin_limit) {
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                st_release_sys(ctrl + C_ERROR, seq);
                st_release_gpu(poison, seq);
                break;
            }
            __nanosleep(polls < 32u ? 1 : 12);
        }
    }
    __syncthreads();

    if (ld_relaxed_gpu(poison) == 0u) {
        const uint4 *peer_slot = reinterpret_cast<const uint4 *>(
            recv_base + ((long long)peer * slots + slot) * slot_bytes);
        if (has0) out[tid] = bf16_sum_pack(v0, ld_relaxed_sys_v4(peer_slot + tid));
        if (has1) out[tid + blockDim.x] = bf16_sum_pack(v1, ld_relaxed_sys_v4(peer_slot + tid + blockDim.x));
        for (int i = tid + 2 * blockDim.x; i < n_packs; i += blockDim.x) {
            out[i] = bf16_sum_pack(ld_nc_gpu_v4(in + i), ld_relaxed_sys_v4(peer_slot + i));
        }
    }
    __syncthreads();
    if (tid == 0) {
        st_release_gpu(epoch, seq);
    }

}

__global__ void __launch_bounds__(512) tmr_bf16_allreduce_multicta_kernel(
    const uint4 *__restrict__ in, uint4 *__restrict__ out, int n_packs, uint32_t nbytes,
    char *recv_base, char *flag_base, char *send_base, uint32_t *ctrl,
    long long slot_bytes, uint32_t *epoch, uint32_t *poison, uint32_t *bar_state,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca)
{

    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int gstride = gridDim.x * blockDim.x;
    pdl_wait();
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    uint4 *send_slot = reinterpret_cast<uint4 *>(send_base + (long long)slot * slot_bytes);
    if (ld_relaxed_gpu(poison) != 0u) return;

    for (int i = gtid; i < n_packs; i += gstride) {
        st_relaxed_sys_v4(send_slot + i, ld_nc_gpu_v4(in + i));
    }
    __syncthreads();

    __shared__ int is_leader_cta;
    if (tid == 0) {
        __threadfence_system();
        uint32_t old = atomicAdd(&bar_state[0], 1u);
        is_leader_cta = (old == gridDim.x - 1u) ? 1 : 0;
        if (is_leader_cta) {
            bar_state[0] = 0u;
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            fence_sc_sys();
            st_release_sys(ctrl + C_SEQ, seq);
        }
    }
    __syncthreads();

    pdl_trigger();
    const int peer = 1 - rank;
    if (is_leader_cta) {
        if (tid < n_hca) {
            const uint32_t *flag = reinterpret_cast<const uint32_t *>(
                flag_base + (((long long)peer * slots + slot) * n_hca + tid) * flag_stride);
            uint64_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if ((polls & 1023u) == 1023u && tmr_host_faulted(ctrl)) {
                    st_release_gpu(poison, seq);
                    break;
                }
                if (++polls >= spin_limit) {
                    st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                    st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                    st_release_sys(ctrl + C_ERROR, seq);
                    st_release_gpu(poison, seq);
                    break;
                }
                __nanosleep(polls < 32u ? 1 : 12);
            }
        }
        __syncthreads();
        if (tid == 0) {
            st_release_gpu(&bar_state[1], seq);
        }
    } else {
        if (tid == 0) {
            while (ld_acquire_gpu(&bar_state[1]) != seq) {
                if (ld_relaxed_gpu(poison) != 0u) break;
                __nanosleep(10);
            }
        }
        __syncthreads();
    }

    if (ld_relaxed_gpu(poison) == 0u) {
        const uint4 *peer_slot = reinterpret_cast<const uint4 *>(
            recv_base + ((long long)peer * slots + slot) * slot_bytes);
        for (int i = gtid; i < n_packs; i += gstride) {
            out[i] = bf16_sum_pack(ld_nc_gpu_v4(in + i), ld_relaxed_sys_v4(peer_slot + i));
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        uint32_t old2 = atomicAdd(&bar_state[2], 1u);
        if (old2 == gridDim.x - 1u) {
            bar_state[2] = 0u;
            st_release_gpu(epoch, seq);
        }
    }

}

__global__ void __launch_bounds__(512) tmr_allgather_multicta_kernel(
    const char *__restrict__ in_bytes, char *__restrict__ out_bytes, uint32_t nbytes,
    char *recv_base, char *flag_base, char *send_base, uint32_t *ctrl,
    long long slot_bytes, uint32_t *epoch, uint32_t *poison, uint32_t *bar_state,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca)
{

    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int gstride = gridDim.x * blockDim.x;
    pdl_wait();
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    char *send_raw = send_base + (long long)slot * slot_bytes;
    if (ld_relaxed_gpu(poison) != 0u) return;

    char *local_dst = out_bytes + (size_t)rank * nbytes;
    const bool vec16 = ((nbytes & 15u) == 0u) && (((uintptr_t)in_bytes & 15u) == 0u) && (((uintptr_t)out_bytes & 15u) == 0u);

    if (vec16) {
        const int n_packs = (int)(nbytes >> 4);
        const uint4 *in4 = reinterpret_cast<const uint4 *>(in_bytes);
        uint4 *loc4 = reinterpret_cast<uint4 *>(local_dst);
        uint4 *snd4 = reinterpret_cast<uint4 *>(send_raw);
        for (int i = gtid; i < n_packs; i += gstride) {
            uint4 v = ld_nc_gpu_v4(in4 + i);
            st_relaxed_sys_v4(snd4 + i, v);
            loc4[i] = v;
        }
    } else {
        const int n_words = (int)(nbytes >> 2);
        const uint32_t *inw = reinterpret_cast<const uint32_t *>(in_bytes);
        uint32_t *locw = reinterpret_cast<uint32_t *>(local_dst);
        uint32_t *sndw = reinterpret_cast<uint32_t *>(send_raw);
        for (int i = gtid; i < n_words; i += gstride) {
            uint32_t v = inw[i];
            st_relaxed_sys(sndw + i, v);
            locw[i] = v;
        }
    }
    __syncthreads();

    __shared__ int is_leader_cta;
    if (gridDim.x == 1) {
        is_leader_cta = 1;
        if (tid == 0) {
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            fence_sc_sys();
            st_release_sys(ctrl + C_SEQ, seq);
        }
    } else {
        if (tid == 0) {
            __threadfence_system();
            uint32_t old = atomicAdd(&bar_state[0], 1u);
            is_leader_cta = (old == gridDim.x - 1u) ? 1 : 0;
            if (is_leader_cta) {
                bar_state[0] = 0u;
                st_relaxed_sys(ctrl + C_NBYTES, nbytes);
                st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
                fence_sc_sys();
                st_release_sys(ctrl + C_SEQ, seq);
            }
        }
    }
    __syncthreads();

    pdl_trigger();
    const int peer = 1 - rank;
    if (is_leader_cta) {
        if (tid < n_hca) {
            const uint32_t *flag = reinterpret_cast<const uint32_t *>(
                flag_base + (((long long)peer * slots + slot) * n_hca + tid) * flag_stride);
            uint64_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if ((polls & 1023u) == 1023u && tmr_host_faulted(ctrl)) {
                    st_release_gpu(poison, seq);
                    break;
                }
                if (++polls >= spin_limit) {
                    st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                    st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                    st_release_sys(ctrl + C_ERROR, seq);
                    st_release_gpu(poison, seq);
                    break;
                }
                __nanosleep(polls < 32u ? 1 : 12);
            }
        }
        __syncthreads();
        if (gridDim.x > 1 && tid == 0) {
            st_release_gpu(&bar_state[1], seq);
        }
    } else {
        if (tid == 0) {
            while (ld_acquire_gpu(&bar_state[1]) != seq) {
                if (ld_relaxed_gpu(poison) != 0u) break;
                __nanosleep(10);
            }
        }
        __syncthreads();
    }

    if (ld_relaxed_gpu(poison) == 0u) {
        const char *peer_raw = recv_base + ((long long)peer * slots + slot) * slot_bytes;
        char *peer_dst = out_bytes + (size_t)peer * nbytes;
        if (vec16) {
            const int n_packs = (int)(nbytes >> 4);
            const uint4 *pr4 = reinterpret_cast<const uint4 *>(peer_raw);
            uint4 *pd4 = reinterpret_cast<uint4 *>(peer_dst);
            for (int i = gtid; i < n_packs; i += gstride) {
                pd4[i] = ld_relaxed_sys_v4(pr4 + i);
            }
        } else {
            const int n_words = (int)(nbytes >> 2);
            const uint32_t *prw = reinterpret_cast<const uint32_t *>(peer_raw);
            uint32_t *pdw = reinterpret_cast<uint32_t *>(peer_dst);
            for (int i = gtid; i < n_words; i += gstride) {
                pdw[i] = ld_relaxed_sys_u32(prw + i);
            }
        }
    }
    __syncthreads();

    if (gridDim.x == 1) {
        if (tid == 0) st_release_gpu(epoch, seq);
    } else if (tid == 0) {
        __threadfence();
        uint32_t old2 = atomicAdd(&bar_state[2], 1u);
        if (old2 == gridDim.x - 1u) {
            bar_state[2] = 0u;
            st_release_gpu(epoch, seq);
        }
    }

}


// Double-buffered pipelined multi-CTA BF16 AllReduce for large prefill tensors (>slot_bytes, up to 64MB+).
// Overlaps BF16 sum writeback of chunk (c-1) with 4x25GbE 100GbE RDMA flight of chunk c!
__global__ void __launch_bounds__(512) tmr_bf16_allreduce_pipelined_kernel(
    const uint4 *__restrict__ in_base, uint4 *__restrict__ out_base,
    int total_packs, int chunk_packs,
    char *recv_base, char *flag_base, char *send_base, uint32_t *ctrl,
    long long slot_bytes, uint32_t *epoch, uint32_t *poison, uint32_t *bar_state,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca)
{
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int gstride = gridDim.x * blockDim.x;
    const int peer = 1 - rank;
    if (ld_relaxed_gpu(poison) != 0u) return;

    uint32_t cur_seq = ld_relaxed_gpu(epoch);
    const int n_chunks = (total_packs + chunk_packs - 1) / chunk_packs;
    __shared__ int is_leader;

    int prev_off = 0, prev_len = 0;
    uint32_t prev_slot = 0;

    for (int c = 0; c < n_chunks; ++c) {
        const int off = c * chunk_packs;
        const int len = (off + chunk_packs <= total_packs) ? chunk_packs : (total_packs - off);
        const uint32_t nbytes = (uint32_t)len << 4;
        cur_seq += 1u;
        const uint32_t slot = cur_seq & 1u;
        uint4 *send_slot = reinterpret_cast<uint4 *>(send_base + (long long)slot * slot_bytes);
        const uint4 *in_c = in_base + off;

        // 1. Copy chunk c -> send_slot[slot]
        for (int i = gtid; i < len; i += gstride) {
            st_relaxed_sys_v4(send_slot + i, ld_nc_gpu_v4(in_c + i));
        }
        __syncthreads();

        // 2. Grid barrier -> last CTA triggers 4x25GbE RDMA send for chunk c
        if (tid == 0) {
            __threadfence_system();
            uint32_t old = atomicAdd(&bar_state[0], 1u);
            is_leader = (old == gridDim.x - 1u) ? 1 : 0;
            if (is_leader) {
                bar_state[0] = 0u;
                st_relaxed_sys(ctrl + C_NBYTES, nbytes);
                st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
                fence_sc_sys();
                st_release_sys(ctrl + C_SEQ, cur_seq);
            }
        }
        __syncthreads();

        // 3. OVERLAP: while chunk c is flying on 100GbE optics, sum chunk (c-1) into out_base!
        if (c > 0 && ld_relaxed_gpu(poison) == 0u) {
            const uint4 *peer_prev = reinterpret_cast<const uint4 *>(
                recv_base + ((long long)peer * slots + prev_slot) * slot_bytes);
            const uint4 *in_prev = in_base + prev_off;
            uint4 *out_prev = out_base + prev_off;
            for (int i = gtid; i < prev_len; i += gstride) {
                out_prev[i] = bf16_sum_pack(ld_nc_gpu_v4(in_prev + i), ld_relaxed_sys_v4(peer_prev + i));
            }
        }

        // 4. Wait for chunk c RDMA completion across all 4x25GbE HCAs
        if (is_leader) {
            if (tid < n_hca) {
                const uint32_t *flag = reinterpret_cast<const uint32_t *>(
                    flag_base + (((long long)peer * slots + slot) * n_hca + tid) * flag_stride);
                uint64_t polls = 0;
                while (ld_acquire_sys(flag) != cur_seq) {
                    if ((polls & 1023u) == 1023u && tmr_host_faulted(ctrl)) {
                        st_release_gpu(poison, cur_seq);
                        break;
                    }
                    if (++polls >= spin_limit) {
                        st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                        st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                        st_release_sys(ctrl + C_ERROR, cur_seq);
                        st_release_gpu(poison, cur_seq);
                        break;
                    }
                    __nanosleep(polls < 32u ? 1 : 12);
                }
            }
            __syncthreads();
            if (tid == 0) st_release_gpu(&bar_state[1], cur_seq);
        } else {
            if (tid == 0) {
                while (ld_acquire_gpu(&bar_state[1]) != cur_seq) {
                    if (ld_relaxed_gpu(poison) != 0u) break;
                    __nanosleep(10);
                }
            }
            __syncthreads();
        }

        prev_off = off;
        prev_len = len;
        prev_slot = slot;
        if (ld_relaxed_gpu(poison) != 0u) break;
    }

    // Epilogue: sum final chunk
    if (ld_relaxed_gpu(poison) == 0u) {
        const uint4 *peer_last = reinterpret_cast<const uint4 *>(
            recv_base + ((long long)peer * slots + prev_slot) * slot_bytes);
        const uint4 *in_last = in_base + prev_off;
        uint4 *out_last = out_base + prev_off;
        for (int i = gtid; i < prev_len; i += gstride) {
            out_last[i] = bf16_sum_pack(ld_nc_gpu_v4(in_last + i), ld_relaxed_sys_v4(peer_last + i));
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        uint32_t old2 = atomicAdd(&bar_state[2], 1u);
        if (old2 == gridDim.x - 1u) {
            bar_state[2] = 0u;
            st_release_gpu(epoch, cur_seq);
        }
    }
}

} // namespace

extern "C" int tmr_bf16_allreduce_launch(
    uint64_t in_ptr, uint64_t out_ptr, int n_packs, uint32_t nbytes,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr)
{
    (void)cudaGetLastError();
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (blocks <= 1) {
        launch_pdl(1, threads, stream, tmr_bf16_allreduce_1cta_kernel, 
            reinterpret_cast<const uint4 *>(in_ptr),
            reinterpret_cast<uint4 *>(out_ptr),
            n_packs, nbytes,
            reinterpret_cast<char *>(recv_base),
            reinterpret_cast<char *>(flag_base),
            reinterpret_cast<char *>(send_base),
            reinterpret_cast<uint32_t *>(ctrl_ptr),
            (long long)slot_bytes,
            reinterpret_cast<uint32_t *>(epoch_ptr),
            reinterpret_cast<uint32_t *>(poison_ptr),
            spin_limit, rank, slots, flag_stride, n_hca);
    } else {
        launch_pdl(blocks, threads, stream, tmr_bf16_allreduce_multicta_kernel, 
            reinterpret_cast<const uint4 *>(in_ptr),
            reinterpret_cast<uint4 *>(out_ptr),
            n_packs, nbytes,
            reinterpret_cast<char *>(recv_base),
            reinterpret_cast<char *>(flag_base),
            reinterpret_cast<char *>(send_base),
            reinterpret_cast<uint32_t *>(ctrl_ptr),
            (long long)slot_bytes,
            reinterpret_cast<uint32_t *>(epoch_ptr),
            reinterpret_cast<uint32_t *>(poison_ptr),
            reinterpret_cast<uint32_t *>(bar_ptr),
            spin_limit, rank, slots, flag_stride, n_hca);
    }
    return (int)cudaGetLastError();
}

extern "C" int tmr_allgather_launch(
    uint64_t in_ptr, uint64_t out_ptr, uint32_t nbytes,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr)
{
    (void)cudaGetLastError();
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_pdl(blocks <= 1 ? 1 : blocks, threads, stream, tmr_allgather_multicta_kernel, 
        reinterpret_cast<const char *>(in_ptr),
        reinterpret_cast<char *>(out_ptr),
        nbytes,
        reinterpret_cast<char *>(recv_base),
        reinterpret_cast<char *>(flag_base),
        reinterpret_cast<char *>(send_base),
        reinterpret_cast<uint32_t *>(ctrl_ptr),
        (long long)slot_bytes,
        reinterpret_cast<uint32_t *>(epoch_ptr),
        reinterpret_cast<uint32_t *>(poison_ptr),
        reinterpret_cast<uint32_t *>(bar_ptr),
        spin_limit, rank, slots, flag_stride, n_hca);
    return (int)cudaGetLastError();
}

extern "C" int tmr_roce_alloc_mapped(uint64_t bytes, uint64_t *out_host, uint64_t *out_dev) {
    void *h = nullptr;
    void *d = nullptr;
    cudaError_t err = cudaHostAlloc(&h, (size_t)bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) return (int)err;
    memset(h, 0, (size_t)bytes);
    err = cudaHostGetDevicePointer(&d, h, 0);
    if (err != cudaSuccess) { cudaFreeHost(h); return (int)err; }
    *out_host = (uint64_t)(uintptr_t)h;
    *out_dev = (uint64_t)(uintptr_t)d;
    return 0;
}

extern "C" int tmr_bf16_allreduce_pipelined_launch(
    uint64_t in_ptr, uint64_t out_ptr, int total_packs, int chunk_packs,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr)
{
    (void)cudaGetLastError();
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_pdl(blocks, threads, stream, tmr_bf16_allreduce_pipelined_kernel, 
        reinterpret_cast<const uint4 *>(in_ptr),
        reinterpret_cast<uint4 *>(out_ptr),
        total_packs, chunk_packs,
        reinterpret_cast<char *>(recv_base),
        reinterpret_cast<char *>(flag_base),
        reinterpret_cast<char *>(send_base),
        reinterpret_cast<uint32_t *>(ctrl_ptr),
        (long long)slot_bytes,
        reinterpret_cast<uint32_t *>(epoch_ptr),
        reinterpret_cast<uint32_t *>(poison_ptr),
        reinterpret_cast<uint32_t *>(bar_ptr),
        spin_limit, rank, slots, flag_stride, n_hca);
    return (int)cudaGetLastError();
}
