#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <chrono>

extern "C" {
int tmr_roce_alloc_mapped(uint64_t bytes, uint64_t *out_host, uint64_t *out_dev);
int tmr_bf16_allreduce_launch(
    uint64_t in_ptr, uint64_t out_ptr, int n_packs, uint32_t nbytes,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr);
int tmr_allgather_launch(
    uint64_t in_ptr, uint64_t out_ptr, uint32_t nbytes,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr);
int tmr_bf16_allreduce_pipelined_launch(
    uint64_t in_ptr, uint64_t out_ptr, int total_packs, int chunk_packs,
    uint64_t recv_base, uint64_t flag_base, uint64_t send_base, uint64_t ctrl_ptr,
    int64_t slot_bytes, uint64_t epoch_ptr, uint64_t poison_ptr, uint64_t bar_ptr,
    uint64_t spin_limit, int rank, int slots, int flag_stride, int n_hca,
    int blocks, int threads, void *stream_ptr);
}

static int run_kernel_abort_test(const char *name, int mode, int expect_fast) {
    const uint64_t slot_bytes = 65536ULL;
    const int slots = 2;
    const int n_hca = 4;
    const int flag_stride = 128;
    const uint64_t recv_off = 0ULL;
    const uint64_t flag_off = 2ULL * slots * slot_bytes;
    const uint64_t flag_bytes = 4096ULL;
    const uint64_t send_off = flag_off + flag_bytes;
    const uint64_t ctrl_off = send_off + slots * slot_bytes;
    const uint64_t total_bytes = ctrl_off + 4096ULL;

    uint64_t h_ptr = 0, d_ptr = 0;
    if (tmr_roce_alloc_mapped(total_bytes, &h_ptr, &d_ptr) != 0) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    uint8_t *host = reinterpret_cast<uint8_t *>((uintptr_t)h_ptr);
    volatile uint32_t *host_ctrl = reinterpret_cast<volatile uint32_t *>(host + ctrl_off);

    uint32_t nbytes = (mode == 0) ? 4096U : (mode == 3 ? 131072U : 65536U);
    void *d_in = nullptr, *d_out = nullptr;
    uint32_t *d_epoch = nullptr, *d_poison = nullptr, *d_bar = nullptr;
    cudaMalloc(&d_in, nbytes);
    cudaMalloc(&d_out, nbytes * 2);
    cudaMemset(d_in, 0x3F, nbytes);
    cudaMemset(d_out, 0xAA, nbytes * 2);
    cudaMalloc(&d_epoch, sizeof(uint32_t));
    cudaMalloc(&d_poison, sizeof(uint32_t));
    cudaMalloc(&d_bar, 4 * sizeof(uint32_t));
    cudaMemset(d_epoch, 0, sizeof(uint32_t));
    cudaMemset(d_poison, 0, sizeof(uint32_t));
    cudaMemset(d_bar, 0, 4 * sizeof(uint32_t));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    const uint64_t spin_limit = 2000000ULL;
    auto t_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t_fault;

    std::thread fault_thr([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        t_fault = std::chrono::steady_clock::now();
        __atomic_store_n(&host_ctrl[2], 1U, __ATOMIC_RELEASE); /* C_ERROR = 1 */
    });

    int launch_rc = 0;
    if (mode == 0) {
        launch_rc = tmr_bf16_allreduce_launch(
            (uint64_t)(uintptr_t)d_in, (uint64_t)(uintptr_t)d_out, nbytes / 16, nbytes,
            d_ptr + recv_off, d_ptr + flag_off, d_ptr + send_off, d_ptr + ctrl_off,
            slot_bytes, (uint64_t)(uintptr_t)d_epoch, (uint64_t)(uintptr_t)d_poison, (uint64_t)(uintptr_t)d_bar,
            spin_limit, 0, slots, flag_stride, n_hca, 1, 256, stream);
    } else if (mode == 1) {
        launch_rc = tmr_bf16_allreduce_launch(
            (uint64_t)(uintptr_t)d_in, (uint64_t)(uintptr_t)d_out, nbytes / 16, nbytes,
            d_ptr + recv_off, d_ptr + flag_off, d_ptr + send_off, d_ptr + ctrl_off,
            slot_bytes, (uint64_t)(uintptr_t)d_epoch, (uint64_t)(uintptr_t)d_poison, (uint64_t)(uintptr_t)d_bar,
            spin_limit, 0, slots, flag_stride, n_hca, 8, 512, stream);
    } else if (mode == 2) {
        launch_rc = tmr_allgather_launch(
            (uint64_t)(uintptr_t)d_in, (uint64_t)(uintptr_t)d_out, nbytes,
            d_ptr + recv_off, d_ptr + flag_off, d_ptr + send_off, d_ptr + ctrl_off,
            slot_bytes, (uint64_t)(uintptr_t)d_epoch, (uint64_t)(uintptr_t)d_poison, (uint64_t)(uintptr_t)d_bar,
            spin_limit, 0, slots, flag_stride, n_hca, 8, 512, stream);
    } else {
        launch_rc = tmr_bf16_allreduce_pipelined_launch(
            (uint64_t)(uintptr_t)d_in, (uint64_t)(uintptr_t)d_out, nbytes / 16, (int)(slot_bytes / 16),
            d_ptr + recv_off, d_ptr + flag_off, d_ptr + send_off, d_ptr + ctrl_off,
            slot_bytes, (uint64_t)(uintptr_t)d_epoch, (uint64_t)(uintptr_t)d_poison, (uint64_t)(uintptr_t)d_bar,
            spin_limit, 0, slots, flag_stride, n_hca, 8, 512, stream);
    }

    cudaError_t sync_rc = cudaStreamSynchronize(stream);
    auto t_end = std::chrono::steady_clock::now();
    fault_thr.join();

    uint32_t h_poison = 0;
    cudaMemcpy(&h_poison, d_poison, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double after_fault_ms = std::chrono::duration<double, std::milli>(t_end - t_fault).count();
    printf("  %-18s: launch_rc=%d sync_rc=%d total=%.1fms after_ctrl_err=%.1fms poison=%u ctrl_err=%u\n",
           name, launch_rc, (int)sync_rc, total_ms, after_fault_ms, h_poison, host_ctrl[2]);

    cudaStreamDestroy(stream);
    cudaFree(d_bar);
    cudaFree(d_poison);
    cudaFree(d_epoch);
    cudaFree(d_out);
    cudaFree(d_in);
    cudaFreeHost(host);

    if (expect_fast && (after_fault_ms > 50.0 || h_poison == 0)) {
        fprintf(stderr, "FAIL %s: expected <50ms abort with poison!=0, got %.1fms poison=%u\n",
                name, after_fault_ms, h_poison);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    int expect_fast = (argc > 1 && strcmp(argv[1], "--expect-fast") == 0);
    int fails = 0;
    fails += run_kernel_abort_test("1cta_allreduce", 0, expect_fast);
    fails += run_kernel_abort_test("multicta_allreduce", 1, expect_fast);
    fails += run_kernel_abort_test("multicta_allgather", 2, expect_fast);
    fails += run_kernel_abort_test("pipelined_allreduce", 3, expect_fast);
    if (expect_fast)
        printf("GPU CTRL[C_ERROR] ABORT TEST: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails ? 1 : 0;
}
