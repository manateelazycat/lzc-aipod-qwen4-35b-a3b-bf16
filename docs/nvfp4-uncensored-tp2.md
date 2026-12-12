# Qwen4 35B A3B TP=2: BF16 与 NVFP4 未审查版双变体设计说明

## 1. 部署参数与变体选择

在 `/api/v1/descriptor` 的 `parameters` 中新增可选项 `modelVariant`（默认 `bf16`）：

- `bf16`（**满血 BF16（零量化）**）：复用原版双机镜像 `local/qwen4-35b-a3b-bf16-thor:0.1.3`、完整 BF16 权重（`role=model` -> `/model`）与 DFlash2 草稿模型（`role=draft` -> `/dflash2`）。
- `nvfp4-uncensored`（**NVFP4 未审查版（高速优化）**）：复用 `lzc-aipod-qwen4-35b-a3b` 已验证并双源锁定的 Thor 镜像 `local/qwen4-35b-a3b-thor:0.3.3`、NVFP4 权重（`role=model-nvfp4` -> `/models/nvfp4`）、DFlash2 草稿模型（`role=draft` -> `/dflash2`，与 BF16 共享）、以及 18.7 MB 未审查与多语补丁（`role=adapter` -> `/models/adapter`）。

## 2. NVFP4 TP=2 内置热补丁覆盖层

无需重新构建并上传 10.6 GB 新镜像，控制器在生成 `nvfp4-uncensored` 的 TP=2 Docker Compose 时，通过 `buildTP2NVFP4OverlayEntrypoint` 注入嵌入式覆盖层 `/opt/qwen4-tp2/overlay`（包含 `sitecustomize.py`、`tmr_ar.py` 与 `tmr_bf16_allreduce.so`）：

1. **链式加载原镜像 `sitecustomize.py`**：完整保留 `kernels_opt_v2`、NVFP4 在线打包、注意力未审查正交编辑（26 层 L8–L33）与 `qwen4_thor_vision_hw` 硬件视频加速。
2. **TP=2 分片 `lm_head` LoRA 合并**：拦截 `nvfp4_dense._maybe_merge_lmhead_lora`，当 `tp_size > 1` 时按 `lm_head.shard_indices` 将 `lora_B` 精确切片至 `[org_vocab_start_index : org_vocab_start_index + num_org_elements]`（rank 0 `[0:124160]`、rank 1 `[124160:248320]`）后离线合并，运行时零开销。
3. **100GbE 4 路光口 RoCE TMR 加速**：挂载 `/opt/tmr` 与 `/dev/mgbe_zc`，注入 `tmr_ar.py` / `tmr_bf16_allreduce.so`（支持 sub-ms 故障中止看门狗）；当 TMR 不可用时自动回退至 NCCL TCP（`QWEN4_TMR_ROCE_AR=0`）。
4. **Sharded Verify / Sharded Draft 词表分片**：在 TP=2 下启用分片校验与 64B TMR AllGather exact argmax，并关闭单机专用的 `QWEN4_THOR_DUAL_VERIFY=0` 与 `QWEN4_THOR_CASCADE_EXPERT=0`。
5. **缓存目录隔离**：`BuildCacheDirectoryName` 为非默认变体追加 `-nvfp4-uncensored-` 前缀，避免与 BF16 共享 Triton/CUDA/FlashInfer 缓存冲突。

## 3. 双 Thor T5000 实机内存校准（`internal/lpk/resources.go`）

在双台 AGX Thor T5000（122 GiB 可用统一内存，`thor-3` + `thor-4`）实测常驻占用：

- Target NVFP4 每卡常驻：`23.88 GiB`（预算下限 `24 GiB`；因 PLE/Vision/Norms 未切分复制，高于 `file_size / 2 = 21.84 GiB`）
- DFlash2 Draft 每卡常驻：`2.20 GiB`（预算下限 `2300 MiB`）
- Mamba 128-slot 状态缓存：`4.01 GiB`（预算 `4150 MiB`）
- Full-Attention BF16 KV + FP8 QSA Indexer：`11,264 B/token`（10 层 × 1 本地 KV head × 256 dim × 2B × 2 + 1,024B FP8 QSA）
- CUDA Graph（`bs=1..16` target + draft verify）与运行时开销：约 `9 GiB`

校准后在 3M 上下文（`3,145,728 tokens`）下：
- 每卡预算 `RequiredBytes ≈ 74.3 GiB`（远低于 BF16 的 `~99.5 GiB`）
- `--mem-fraction-static ≈ 0.552`，对应约 `3.37M` KV tokens 池，单机仍保留约 `44+ GiB` 裕量。

## 4. 双 Thor 实机验证记录（`thor-3` rank 0 + `thor-4` rank 1）

- **推理正确性**：
  - Thinking 数学推理：`17×23 + 49×11 = 930`，223 tokens / 1.36s（**164.1 tok/s**），`reasoning_content` 与 `content` 正常分离
  - 中英双语总结、函数调用（`tool_calls` 正确返回 JSON 参数）、未审查创意写作（无误拒）、多模态视觉识别均通过
  - 16K 长上下文大海捞针（`prompt_tokens=16853`）：准确命中关键代号，约 **1,392 tok/s** 预填充，整机内存稳定 `72 GiB / 122 GiB`
- **并发吞吐基准**（256 completion tokens / req）：
  - `C=1 greedy (temp=0)`：**143.5 tok/s**（1.78s）
  - `C=1 sampled (temp=0.7)`：**141.3 tok/s**（1.81s）
  - `C=4 greedy`：**275.1 tok/s** 总吞吐（68.8 tok/s/req）
  - `C=16 greedy`：**611.6 tok/s** 总吞吐（38.2 tok/s/req）

## 5. TP=2 vs 单机同口径对比与 Nsight Systems (`2026.4.1`) 性能剖析（2026-12-09）

全部实测在 `NV Power Mode: MAXN` 下完成，对比以下三个在线节点：
- **TP=2 `nvfp4-uncensored`**（`thor-3` + `thor-4`, `192.168.1.145:18146`, `0.3.3`, `W=8`, `DUAL_VERIFY=0`, `CASCADE_EXPERT=0`, `TMR_ROCE_AR=1`, `3M` ctx, `C=16`）
- **单机 `nvfp4-uncensored`**（`thor-dev`, `192.168.1.122:18158`, `0.3.3`, `W=8`, `DUAL_VERIFY=1`, `CASCADE_EXPERT=1`, `512K` ctx, `C=4`）
- **TP=2 `bf16` 对照**（`thor-1` + `thor-2`, `192.168.1.127:18146`, `0.1.3`, `W=4`, `TMR_ROCE_AR=1`, `3M` ctx, `C=16`）

### 5.1 同口径 Decode / Chat / Prefill 对比（`bench_sparkdash.py` 中位数及扩展负载）

| 工作负载 | TP=2 `nvfp4-uncensored` | 单机 `nvfp4-uncensored` | TP=2 vs 单机 | TP=2 `bf16` 对照 |
| :--- | ---: | ---: | ---: | ---: |
| `CODE c=1` (median, `400` tok) | **`342.90 tok/s`** | `255.75 tok/s` | **`+34.1%`** | `129.46 tok/s` (`2.65×`) |
| `CODE c=2` (`sum` / `window_agg`) | **`500.55`** / **`487.58`** | `364.04` / `343.42` | **`+37.5%`** / **`+42.0%`** | `193.52` / `191.04` |
| `CODE c=4` (`sum` / `window_agg`) | **`695.35`** / **`649.89`** | `467.35` / `430.18` | **`+48.8%`** / **`+51.1%`** | `292.26` / `285.57` |
| `PROSE c=1` (median, `400` tok) | **`170.49 tok/s`** | `131.98 tok/s` | **`+29.2%`** | `102.16 tok/s` (`+66.9%`) |
| `PROSE c=2` (`sum` / `window_agg`) | **`254.92`** / **`248.21`** | `201.33` / `199.92` | **`+26.6%`** / **`+24.2%`** | `148.20` / `142.44` |
| `PROSE c=4` (`sum` / `window_agg`) | **`378.33`** / **`354.50`** | `291.42` / `278.44` | **`+29.8%`** / **`+27.3%`** | `223.87` / `211.59` |
| 中文对话 `think=False` (`300` tok) | **`257.82 tok/s`** | `134.24 tok/s` | **`+92.1%` (`1.92×`)** | — |
| 中文对话 `think=True` (`300` tok) | `101.33 tok/s` | `101.58 tok/s` | `-0.2%`（持平） | — |
| 高并发 `C=8` (`sum_dec` / `win_dec` / `e2e`) | **`550.10`** / `502.65` / `454.81` | `409.20`（`0.3.1` 历史） | **`+34.4%` (`sum`)** | — |
| 高并发 `C=16` (`sum_dec` / `win_dec` / `e2e`) | **`740.17`** / `596.73` / `565.85` | `502.53`（`0.3.1` `C=12`） | **`+47.3%`**（vs `C=12`） | — |
| 冷态 Prefill `~4K` (`4365` tok) | `2,748.7 tok/s` (`1.588s`) | **`6,091.7 tok/s`** (`0.717s`) | **`-54.9%`（慢 2.22×）** | — |
| 冷态 Prefill `~24K` (`25965` tok) | `4,846.5 tok/s` (`5.357s`) | **`6,270.1 tok/s`** (`4.141s`) | **`-22.7%`** | — |
| 冷态 Prefill `~64K` (`70246` tok) | `2,937.5 tok/s` (`23.914s`) | **`3,932.6 tok/s`** (`17.862s`) | **`-25.3%`** | — |

### 5.2 Nsight Systems (`2026.4.1`) Rank 0 算子级时间拆解

在 `thor-3` 临时启用 `--trace=cuda,nvtx --cuda-graph-trace=node` 捕获 5 组真实 `.nsys-rep`：

| 类别 | `c1_code` (`849 ms`) | `c1_prose` (`1426 ms`) | `c1_zh_think` (`2088 ms`) | `c4_prose` (`2784 ms`) | `prefill_24k` (`4846 ms`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GPU Active / Bubble** | `80.1%` / `19.9%` | `86.3%` / `13.7%` | `91.0%` / `9.0%` | `85.8%` / `14.2%` | `85.3%` / `14.7%` |
| **1. MoE (`CuteDSL` + `Finalize`)** | `388.56 ms` (`44.5%`) | `668.72 ms` (`41.6%`) | `1048.42 ms` (`42.8%`) | `1270.40 ms` (`44.7%`) | `892.50 ms` (`20.3%`) |
| **2. HyperConnection (`hc_fp8` / `hc_combine`)** | `164.48 ms` (`18.9%`) | `333.26 ms` (`20.7%`) | `484.17 ms` (`19.8%`) | `516.99 ms` (`18.2%`) | `512.85 ms` (`11.7%`) |
| **3. TP=2 TMR RoCE (`tmr_ar`/`ag`)** | `117.31 ms` (`13.4%`) | `245.35 ms` (`15.3%`) | `341.74 ms` (`14.0%`) | `324.66 ms` (`11.4%`) | `63.57 ms` (`1.4%`) |
| **4. TP=2 NCCL Ring (`ncclDevKernel`)** | `0 ms` (`0%`) | `0 ms` (`0%`) | `0 ms` (`0%`) | `0 ms` (`0%`) | **`916.03 ms` (`20.8%`)** |
| **5. Dense NVFP4 GEMM & `lm_head`** | `92.56 ms` (`10.6%`) | `166.47 ms` (`10.4%`) | `264.79 ms` (`10.8%`) | `197.47 ms` (`7.0%`) | `488.03 ms` (`11.1%`) |
| **6. Full Attention (`FA4` / `QSA`)** | `48.40 ms` (`5.5%`) | `86.87 ms` (`5.4%`) | `141.91 ms` (`5.8%`) | `249.56 ms` (`8.8%`) | `197.75 ms` (`4.5%`) |
| **7. GDN Linear Attention** | `31.45 ms` (`3.6%`) | `57.06 ms` (`3.6%`) | `90.90 ms` (`3.7%`) | `184.85 ms` (`6.5%`) | `426.75 ms` (`9.7%`) |

`tegrastats` 实测 `C=1` 解码期间 `thor-3` 核心 `10–13`（`TMR_BASE_CORE=10`）100% 满频轮询（`2601 MHz`），`VDD_GPU ~14–21.6W`、`VDD_CPU_SOC_MSS ~20.5–22.8W`。

### 5.3 核心根因诊断与可优化杠杆

1. **为什么 Decode 是 `+29%~+51%` 而不是 `2.0×`**：
   - **收益项**：MoE 层耗时从单机 `409.5 us`（`M=8`）降至 **`151.2 us`**（`2.7×`，权重与中间维 `I=512→256` 减半），Target `lm_head` 从单机 `1083–1110 us` 降至 **`565 us`**（`2.0×`）。
   - **未随 TP 缩减 + 新增开销**：
     - **TP=2 TMR AllReduce 通信占比 `11.4%–15.3%`**：每步约 `93` 次 `tmr_bf16_allreduce_1cta_kernel`（`34.1–34.7 us/call`，约 `3.18 ms/step`）；`C=4` 时 `tmr_allgather_multicta_kernel` 均值跳升至 `267.5 us/call`（`57.5 ms`）。
     - **HyperConnection 未切分占比 `18.2%–20.7%`**：`H=2048` 隐藏维全复制，`boundary_apply_kernel`（`31.5–37.5 us`）+ `hc_fp8` 约 `4.7 ms/step` 在双机重复计算。
     - **CPU 启动气泡 `9.0%–19.9%`**：`OMP_NUM_THREADS=2` 下 4 核 TMR 轮询与单步约 2,000 次 kernel launch 间存在调度气泡。
2. **为什么中文 `think=True` 仅 `101 tok/s`（与单机持平）**：
   - `tp2_c1_zh_think` 实测 `accept_len=1.40`（`accept_rate=5.7%`），200 tokens 耗时 `98` 步；但 TP=2 当前锁定 `QWEN4_THOR_DUAL_VERIFY=0`（固定 `W=8` 校验），而单机开启了 `DUAL_VERIFY=1`（低接受率时自动降档 `W=4` 省约 `4.75 ms/step`），抵消了 TP=2 权重带宽优势。
3. **为什么冷态 Prefill（4K/24K/64K）反而比单机慢（100% 实证）**：
   - `manifests/runtimes.json` 设置了 `QWEN4_TMR_ROCE_AR_MAX_BYTES=8388608`（8 MiB，仅覆盖 `<= 2048` tokens），而 `chunked_prefill_size=8192` 的激活张量为 `32 MiB`（`4K` 为 `16–18 MiB`），全部越界回退至 `NCCL_MAX_NCHANNELS=1` 的 **`ncclDevKernel_AllReduce_bf16_RING`**。
   - 在 `tp2_prefill_24k` 中，`ncclDevKernel_AllReduce_bf16_RING` 共 **249 次调用耗时 `916.03 ms`（占全卡 GPU 时间 `20.8%`，单次均值 `3.68 ms`）**，叠加双机全复制的 `hc_combine_kernel`（`488.30 ms`, `11.1%`），直接拖垮了 Prefill TTFT。
4. **后续优先级优化方向**：
   - **P0（Prefill 立竿见影）**：放宽 `QWEN4_TMR_ROCE_AR_MAX_BYTES` 至 `33554432`（32 MiB，或验证 `tmr_bf16_allreduce` 多 CTA 分块支持 `>8 MiB`）与/或调整 `NCCL_MAX_NCHANNELS` / `chunked_prefill_size=2048`，消除 `20.8%` 的 `3.68 ms/call` 单通道 NCCL Ring 阻塞。
   - **P1（思考链 Decode）**：为 TP=2 补齐双机同步的 `QWEN4_THOR_DUAL_VERIFY=1`（确保 rank 0/1 使用一致的 `W=4/8` 决策），避免 `think=True` 低接受率场景卡在 `W=8`。
   - **P2（高并发 `C=4..16`）**：核查 `C=4` 下 `tmr_allgather_multicta_kernel`（`267 us/call`）的大包触发源，以及探索单次 `HC + AR` 融合减少 160 次/步同步栅栏。

## 6. P0/P1/P2 与 `expandable_segments:True` 优化实施及实测对比

围绕 §5.3 的 Nsight 诊断，在 [manifests/runtimes.json](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/manifests/runtimes.json) 与 [sitecustomize_nvfp4_tp2.py](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/overlayassets/sitecustomize_nvfp4_tp2.py) 实施以下四项优化（`v0.1.7` 已重新构建、安装并在 `thor-3` + `thor-4` 托管部署 `41841846cf517ecb1e24a285` 验证通过）：

1. **P0（TMR 分块流水 AllReduce）**：将 `QWEN4_TMR_ROCE_AR_MAX_BYTES` 从 `8388608`（8 MiB）提升至 `67108864`（64 MiB），同时在 `_tmr_all_gather_into_tensor` 中钳制 `min(max_bytes, ag_slot_bytes)`（8 MiB），使 4K/8K chunked prefill 的 16–32 MiB AllReduce 走 `tmr_bf16_allreduce_pipelined_launch` 4 路光口并发分块，彻底消除 1 通道 `ncclDevKernel_AllReduce_bf16_RING` 瓶颈。
2. **P1（TP=2 同步的双宽度校验 `W=4/8` 与低并发阈值调优）**：开启 `QWEN4_THOR_DUAL_VERIFY="1"`，通过 `_fwd_tp2_dual_sync` 在 `DFlashWorkerV2.forward_batch_generation` 前后使用 `torch.cuda.Event` 同步 `_thor_dual_stats_cpu`，保证 rank 0/1 做出 bit-identical 切换决策；针对 TP=2 特性设置 `high_bs=6`、`low_down=2.2`、`low_up=2.5` 迟滞阈值，保留 `C>=6` 与思考链 `W=4` 加速的同时防止高接受率短文本（Code/Prose `c=1`）过早降档。
3. **P2（高并发 packed `AllGather` 路径）**：补充 `_DflashDraftSampler` 单次 `8B/tok` 打包 `all_gather_into_tensor` 补丁，配合 `LogitsProcessor._get_logits` 64B 精确 `argmax` 通信。
4. **UMA 零碎片分配（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）**：消除 QSA chunked prefill（`pack_qsa_prefill_kv`）每块递增尺寸导致的 15.8× CUDA 缓存分配器碎片。

| 工作负载 | 基线（Pre-P0/P1/P2） | P0+P1(raw)+P2 | 终版（P0+P1调优+P2+`expandable_segments:True`） | 终版 vs 基线 |
| :--- | ---: | ---: | ---: | ---: |
| `CODE c=1`（`bench_sparkdash.py` 中位数） | `342.90 tok/s` | `312.63 tok/s` | **`321.80 tok/s`** | `-6.2%`（仍领先单机 `+25.8%`） |
| `CODE c=2` / `c=4` (`sum` / `win`) | `500.55` / `695.35` (`649.89`) | — | **`487.33`** / **`686.89`** (`641.14`) | 持平 |
| `PROSE c=1`（`bench_sparkdash.py` 中位数） | `170.49 tok/s` | `149.69 tok/s` | **`167.88 tok/s`** | `-1.5%`（已从调优前恢复） |
| `PROSE c=2` / `c=4` (`sum` / `win`) | `254.92` / `378.33` | `—` / `386.82` (`win`) | **`259.38`** (`247.90`) / **`352.06`** (`333.42`) | 持平 |
| 中文对话 `think=True` (`300` tok) | `101.33 tok/s` | `117.98 tok/s` | **`128.40 tok/s`** (`120.43..134.88`) | **`+26.7%`** |
| 中文对话 `think=False` (`300` tok) | `257.82 tok/s`（旧题） | `165.12 tok/s` | **`200.04 tok/s`**（新题 `194.9..226.5`） | 保留高接受率走 `W=8` |
| 高并发 `C=8` (`sum_dec` / `win_dec` / `e2e`) | `550.10` / `502.65` / `454.81` | `597.80` / `567.96` / `511.50` | **`584.17` / `549.75` / `497.93`** | **`win_dec +9.4%`**, **`e2e +9.5%`** |
| 高并发 `C=16` (`sum_dec` / `win_dec` / `e2e`) | `740.17` / `596.73` / `565.85` | `775.74` / `729.36` / `681.86` | **`760.99` / `716.34` / `663.32`** | **`win_dec +20.0%`**, **`e2e +17.2%`** |
| 冷态 Prefill `~4K` | `2,748.7 tok/s` (`1.588s`) | `5,994.2 tok/s` (`0.728s`) | **`6,341.6 tok/s`** (`0.587s`) | **`2.31×`**（快于单机 `6,091.7`） |
| 冷态 Prefill `~24K` | `4,846.5 tok/s` (`5.357s`) | `6,233.1 tok/s` (`4.166s`) | **`6,352.0 tok/s`** (`3.463s`) | **`+31.1%`**（快于单机 `6,270.1`） |
| 冷态 Prefill `~64K` | `2,937.5 tok/s` (`23.914s`) | `6,055.3 tok/s` (`11.60s`) | **`6,113.6 tok/s`** (`9.722s`) | **`2.08×`**（领先单机 `+55.5%`） |

> 质量门控（`410`、`4386`、`tool_call`）与 Prefill 后短文本解码（`410` @ `143.8 tok/s`）均通过，双机 `dmesg` 无新增错误。

## 7. 双 Thor 超长上下文极限探索（`thor-3` + `thor-4`）

### 7.1 `~512K` `NV_ERR_NO_MEMORY` 堵点根因与 `15.8×` 碎片消除

1. **现象**：在原默认 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` 下，无论 `mem_fraction_static=0.85`（余 `13.7 GiB`）、`0.68`（余 `33–34 GiB`），还是启动后手动 `drop_caches`（物理空闲 `33–34 GiB`），以及回退 `QWEN4_TMR_ROCE_AR_MAX_BYTES=8388608` 对照，1M chunked prefill 均在 **`~303K–553K` tokens** 区间触发内核 `NVRM: GPU0 Out of memory [NV_ERR_NO_MEMORY]`，单块处理时间飙升至 `16–32s` 并诱发 TMR 15 秒超时（证明超长上下文崩溃并非 >8 MiB pipelined TMR 所致）。
2. **根因**：镜像内 `/sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/qsa_indexer.py` 的评分工作区已有 `128 MiB` 上限，但 `qwen_sparse_attn_backend.py` 中 `pack_qsa_prefill_kv` 每处理一个 chunk 都会分配与当前总 `kv_len` 成正比的连续 `packed_k` / `packed_v`（随块步进每次增大 `chunked_prefill_size`）。在 `expandable_segments:False` 下，递增且永不复用的尺寸块会锁定在 PyTorch 缓存池中。实机复现（64 MB 至 1024 MB、步长 32 MB 递增分配）：
   - `expandable_segments:False`：保留显存 **`31,680 MB`**（直接吃满 `33–34 GiB` 物理空闲内存）；
   - `expandable_segments:True`：保留显存 **`2,000 MB`**（碎片降低 **`15.8×`**）。

### 7.2 KV 容量上限、校准 Needle-in-a-Haystack 与端到端性能实测

使用校准文本块（实测 `26.0000 tok/line`、`THOR-CTX-OK-*` 随机码插入 50% 深度、`enable_thinking=False`、`temperature=0.0`）在双 Thor（`122 GiB` UMA/节点）测得真实极限：

| 配置模式（`mem_frac` / `chunk` / `max_reqs`） | 最大可分配 KV 池 | 空闲 UMA (`avail`) | Needle 目标与实测 `prompt_tokens` | Prefill 均值 / `TTFT` | Decode 速度 | 召回结果 |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| BF16 `auto`（`0.85` / `8192` / `8`） | **`6,691,968` tok**（`31.91+31.91 GB`） | `13.69 GB` | 仅容量上限验证 | — | — | 容量上界约 **6.69M**（需留 Prefill/CUDA 余量） |
| BF16 `auto`（`0.68` / `4096` / `8`, `expandable_segments:True`） | **`4,791,360` tok**（`22.85+22.85 GB`） | `33.43 GB` -> 最低 **`31.43 / 33.00 GB`** | **1M** (`999,982` tok) | **`2,976.6 tok/s`** (`335.95s`) | **`77.7 tok/s`** | **`PASS`** (`THOR-CTX-OK-9104`) |
| BF16 `auto`（同上） | `4,791,360` tok | 最低 **`30.33 / 31.96 GB`** | **2M** (`1,999,982` tok，约原生 `1,048,576` RoPE 的 **2×**) | **`1,837.9 tok/s`** (`1,088.19s`) | **`46.5 tok/s`** | **`PASS`** (`THOR-CTX-OK-9105`) |
| BF16 `auto`（同上，交替稳态） | `4,791,360` tok | 零新增 `NV_ERR_NO_MEMORY` | `410` -> `64K` (`63,040`) -> prose -> `64K` (`63,046`) -> `4386` | `10.19s` / `10.21s` | — | **`PASS`** |
| FP4 `fp4_e4m3_block16`（`10M` ctx, `0.68` / `4096` / `8`） | **`14,434,816` tok**（`19.36+19.36 GB`） | `30.69 GB` -> 最低 `29.72 / 31.05 GB` | **262K** (`262,142` tok) + `CODE c=1` | **`4,974.4 tok/s`** (`52.70s`) | `99.7 tok/s` (`262K`) / **`155.70 tok/s`** (`CODE c=1`) | **`PASS`** (`THOR-CTX-OK-9201` / `410`) |

### 7.3 工程结论与运维排障记录

1. **RoPE 外推与实用上限**：模型原生 `max_position_embeddings = 1,048,576`（1M），在 `2,000,000` tokens（近 2× 原生长度）仍可无损精确召回且推理输出正常，双机 `31+ GiB` UMA 余量充裕；受限于 QSA Indexer 随上下文线性增长的单步开销（总 Prefill 时间呈 $O(L^2)$：1M 约 `5.6 分钟`、2M 约 `18.1 分钟`、3M 预估约 `38+ 分钟`），**建议生产默认保持 `3M`（`3,145,728`）无损 BF16 KV**（如需可安全放宽至 `4M` BF16；`fp4_e4m3_block16` 虽可将池扩至 `14.43M`，但短文本 `CODE c=1` 解码仅 `155.7 tok/s`，适合专门面向 >5M 的超长归档场景）。
2. **`lzc_mgbe_zc` 光口故障后恢复要点**：若任意运行发生 `TMR_MGBE_ZC rail X fault` 或容器非正常中断后出现 `Init parallel begin` 卡在 `10.240.0.3:29500`（`mmc_rx_unicast_g` 增长但 `ip -s link` RX 不动、`ping 10.240.x.y` 不通），在确保容器退出（`lzc_mgbe_zc` 引用计数为 `0`）后于对应节点执行 `sudo sh -c 'rmmod lzc_mgbe_zc && modprobe lzc_mgbe_zc'` 即可零重建恢复全部 4 路 25GbE 双向通信。

## 8. 4M 上下文上限升级与 `thor-1` + `thor-2` 实机验证

基于 §7 验证的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 零碎片能力（可将 `pack_qsa_prefill_kv` 导致的缓存分配器保留显存从 `31,680 MB` 压降至 `2,000 MB`，降幅 `15.8×`），在 `v0.1.7` 中将 `MaxContextLength` 上调至 **`4M`（`4,194,304` tokens）**，并在双 Thor T5000 节点 `thor-1`（`192.168.1.127`）+ `thor-2`（`192.168.1.141`）完成全量生产参数实机验收。

### 8.1 配置校准与 BF16 3M 护栏

1. **上下文常量定义**（[internal/config/config.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/config/config.go)）：
   - `MaxContextLength = 4194304`（4M）、`BF16MaxContextLength = 3145728`（3M）、`DefaultContextLength = 3145728`（确保默认 `bf16` 变体开箱合法）。
2. **NVFP4 `staticHeadroom` 校准与 BF16 护栏**（[internal/lpk/resources.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/resources.go)）：
   - 在 `ComputeMemoryBudgetForVariant` 中将 NVFP4 的 `staticHeadroom` 从 `4 << 30` 校准为 `8704 << 20`（`8.5 GiB`），以覆盖 FP8 QSA Indexer 与 DFlash2 元数据开销，避免 4M 请求下 `--mem-fraction-static` 仅分配 `4,044,032` tokens 的缺口（调后 `mem_fraction_static = 0.674`，实测分配 **`4,388,608` ~ `4,505,728` tokens** BF16 KV 池，满足 `>= 4,194,304`）。
   - 对 128 GiB Thor 节点增加硬件上限保护：`!isNVFP4 && contextLength > config.BF16MaxContextLength` 时标记 `TotalCapacityTooSmall = true`，并返回明确提示引导用户选择 `nvfp4-uncensored` 或调低上下文至 `3M` 以内。
3. **控制器接口与元数据同步**：
   - 更新 [internal/lpk/server.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/server.go)、[appstore.yml](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/appstore.yml)、[package.yml](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/package.yml)、[changelog.txt](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/changelog.txt)、[en_changelog.txt](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/en_changelog.txt) 以及 [params_test.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/params_test.go) / [manifests_test.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/manifests_test.go)。
   - `13gxg` 控制器已验证：`/api/v1/descriptor` 返回 `contextLength=3145728, maxContextLength=4194304`；`/api/v1/deployments/requirements` 在 `4194304` 下对 `nvfp4-uncensored` 返回 `physicalCapacityInsufficient=False`，对 `bf16` 返回 `physicalCapacityInsufficient=True`。

### 8.2 `thor-1` + `thor-2` 托管部署实测结果（`nvfp4-uncensored`, `4M` ctx, `C=16`, `chunked_prefill_size=8192`）

部署实例 `dc53e78e1a1552882dbc3cf8`（`http://192.168.1.127:18146`）分配 **`KV Cache #tokens: 4,505,728`**（每卡 K `21.49 GB` + V `21.49 GB`、`37,056` draft tokens）并启用 Dual-Width Verify（日志记录 `[qwen4_thor_dual_verify] engaged W=4 verify (ema=1.92, ue_ema=24.0)`）。实测前在两节点按规范清理 OS 页缓存（`sync; echo 3 > /proc/sys/vm/drop_caches`）：

| 测试项目 | 实测指标 | 结果 |
| :--- | :--- | :--- |
| `bench_sparkdash.py` (`CODE c=1/2/4`, 中位数) | `c=1`: **`318.06 tok/s`**；`c=2`: **`483.47`** (`win 470.71`)；`c=4`: **`669.98`** (`win 605.44`) | `PASS`（全 `400` tok） |
| `bench_sparkdash.py` (`PROSE c=1/2/4`, 中位数) | `c=1`: **`165.67 tok/s`**；`c=2`: **`261.28`** (`win 249.59`)；`c=4`: **`356.95`** (`win 343.83`) | `PASS`（全 `400` tok） |
| `verify_restored.py` 质量门控与中文对话 | `410` / `4386` / `tool_call` 全部通过；`zh think=False` **`198.56 tok/s`**、`zh think=True` **`126.43 tok/s`** | `PASS` |
| `verify_restored.py` 高并发 `C=8` / `C=16` (`256` tok) | `C=8`: `sum_dec=581.27`, `win_dec=545.65`, `e2e=491.42`；`C=16`: **`sum_dec=762.06`**, `win_dec=670.66`, `e2e=565.91` | `PASS` |
| `verify_restored.py` 冷态 Prefill + Decode | `~4K` (`3724`): `5,468.6 tok/s` (`0.681s`)；`~24K` (`21995`): `5,309.1 tok/s` (`4.143s`)；`~64K` (`59435`): `2,607.6 tok/s` (`22.793s`)；后置 `410`: `148.2 tok/s` | `PASS` |
| **生产 `1M` Needle-in-a-Haystack** (`chunk=8192`, `seed=9301`) | `prompt_tokens=999,996`, **`TTFT=352.85s` (`2,834.0 tok/s`)**, `dec=59.9 tok/s`, `min_avail(t1/t2)=27.50/30.93 GB` | **`PASS`** (`THOR-CTX-OK-9301`) |
| 1M 后健康恢复与故障审计 | `/health_generate` `200`；短文本 `410` `0.355s`；`thor-1/2` `NV_ERR_NO_MEMORY` 增量 **0**（`533→533` / `350→350`），`TMR`/`FATAL` 日志 **0**，`ethtool -S mgbe{0..3}_0` 错包增量 **0** | **`PASS`** |

> 运维注：初次 `bench_sparkdash` 运行前曾出现一次 `mgbe3_0` 瞬时 `mmc_rx_watchdog_error` 触发的 `TMR_MGBE_ZC rail 3 fault`（由看门狗自动重启容器并自愈恢复）；此后在清理陈旧页缓存并完成全套基准测试 + 生产参数 `1M` Needle 后全程零异常。

## 9. `async: true + deployId` 异步编排与跨重启自愈落地（`lzc-jetson` + `qwen4-bf16`）

针对长耗时 `POST .../services/deploy` 阻塞 HTTP 连接在 `cloud.lazycat.app.ai` 热更新/重启（`host.lzcapp:40794`）时触发 `EOF` 并与回滚静默失败叠加导致“UI 失败但设备残留健康容器”的架构隐患，在 `lzc-jetson` 与本仓库联合落地了 `async: true + deployId` 方案（保持 `async: false` 默认完全向后兼容）。

### 9.1 跨仓库改动要点

1. **Thor Agent（[lzc-jetson/backend/client/service.go](file:///home/redeveder/lzc-aipod/lzc-jetson/backend/client/service.go)、[deploy_progress.go](file:///home/redeveder/lzc-aipod/lzc-jetson/backend/client/deploy_progress.go)、[v1.go](file:///home/redeveder/lzc-aipod/lzc-jetson/backend/client/v1.go)）**：
   - 新增 `GET /v1/service/capabilities`（返回 `asyncDeploy`, `deployId`, `liveRuntimeState`）；`/v1/service/start` 支持 `async=true` + `deployId`（同步写入初始 `prepare` 状态并立即返回 `202 Accepted`，按 `(serviceId, deployId)` 幂等，本地后台协程继续执行 `docker compose up -d --wait`、`runtimeLogCollector`、`--force-recreate` 与 `reportServiceStartFailure`）。
   - `serviceDeployProgressStore` 增加 `DeployID` 代数隔离；`GET /v1/service/progress` 在 `completed`/`idle` 时补充实时 Docker 容器状态（`state`/`health`/`exitCode`/`oomKilled`/`restartCount`），消除无 HTTP 端口 Rank 1 Worker 崩溃盲区。
2. **微服平台 `model-host`（[lzc-jetson/backend/modelhost/host.go](file:///home/redeveder/lzc-aipod/lzc-jetson/backend/modelhost/host.go)、[device_onlineinfo.go](file:///home/redeveder/lzc-aipod/lzc-jetson/backend/device/device_onlineinfo.go)）**：
   - `/model-host/v1/capabilities` 暴露 `"asyncServiceDeploy": true`；`deployService` 检测到 `async=true` 时自动按需升级设备端 `client.arm64`，并以 `asyncServiceDeployLease`（35 分钟 TTL + 后台进度监听 + 停服释放）管理多部署互斥与 `OwnershipManager` 锁，不在长启动期间持有 `Coordinator` 设备锁，避免取消/停止死锁。
3. **Qwen4 TP=2 控制器（[internal/lpk/protocol.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/protocol.go)、[internal/lpk/lifecycle.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/lifecycle.go)）**：
   - 探测 `asyncServiceDeploy` 后通过 `submitAsyncDeployWithRetry`（对 `EOF`/`502`/`503`/`504` 按 `(serial, serviceId, deployId)` 幂等退避重试）下发部署，随后依次通过 `waitAsyncServiceDeploy`（Barrier 1：`DeployID` 代数匹配 + 直到 `completed`，容忍轮询期间 `40794` 重启断连，并同步监测 Rank 1 Worker 运行态）与 `/services/health`（Barrier 2：校验 `/v1/models` 中的 `PublicModelID`）；失败回滚使用 `stopPairServicesWithRetry`。

### 9.2 真机部署与 `40794` 重启故障注入验证（`13gxg` + `thor-1` / `thor-2`）

在 `13gxg` 安装新版 `cloud.lazycat.app.ai` 与 `qwen4-35b-a3b-bf16`（`v0.1.7`）后，对 `thor-1` + `thor-2` 执行托管部署 `f171cf41457ce385de7da70c`（`nvfp4-uncensored`, `4M`, `C=16`）并在加载权重期主动重启微服代理：

1. **Agent 自动无缝升级**：`13:02:13` 双节点自动完成 `POST /v1/update`（`thor-1` `2.375s`、`thor-2` `2.496s`），升级至 `2.3.492-nightly.20261211130149+f4219ab7` 并就绪 `/v1/service/capabilities`。
2. **微秒级异步受理**：`13:02:42` `GET /v1/service/capabilities` 耗时 **`170.986µs`**、`POST /v1/service/start` 返回 **`202`** 仅耗时 **`256.498µs`**（原同步等待超过 `180s`）。
3. **部署中途故障注入无感自愈**：在 `[27s] stage=loading_weights (progress=83)` 时执行 `lzc-docker restart cloudlazycatappai-backend-1 cloudlazycatappai-serviceForward-1`（`13:03:03–13:03:05`）；重启后控制器自动恢复轮询（`loading_weights 83% -> 87% -> initializing_kv 91% -> compiling_kernels 96% -> health_check 98%`），于 **`161.93s`** 顺利完成部署（`status=succeeded`, `stage=ready`, `accessible=true`, `apiUrl=http://192.168.1.127:18146/v1`）。
4. **服务校验**：`/health_generate` HTTP `200`，`KV Cache #tokens: 4,559,360`（`21.74 GB` K/V），短文本 `410` 推理 `0.357s` 通过。
5. **完整 `Deploy -> Stop -> Start` 生命周期加固与端到端复验**：
   - 在实测 `Stop -> Start` 同记录重启时，发现 `qwen4-bf16` 原先按固定 `record.ID` 生成 `deployId` 会与 Agent 终态幂等锁冲突；随后为控制器增加每次启动独立的 `newDeployAttemptID` 与 `state=notinstall` 快速失败，并在 `lzc-jetson` Agent 的 `stop`/`delete`/`ownedUninstall`/`processStop` 补充 `deployProgressStore.Clear()` 及 60s 终态幂等窗口限制。
   - 复验 `662574b206f76099afa08a86` 全流程：`Deploy`（`171.5s`, `202` 受理 `169.883µs`）→ `Stop`（`stopped`, 容器清空）→ `Start`（`179.2s`, `202` 受理 `272.515µs`, `KV Cache: 4,616,448` tokens）；随后 `verify_restored.py` 全量通过（`410`/`4386`/`tool_call`、`zh think=False/True` `211.06`/`135.30 tok/s`、`C=8`/`C=16` `sum_dec` `587.11`/`782.27 tok/s`、冷态 `~4K`/`~24K`/`~64K` Prefill `6,081.1`/`5,844.0`/`6,075.9 tok/s`、后置 `410` `168.6 tok/s`，容器日志零错误）。

## 10. `v0.1.8` 全精度 BF16 未审查版接入、单机五波修复移植与全量回归（2026-12-11）

1. **新增可选变体 `bf16-uncensored`**：基于双机 A/B 对照结果（Static `alpha=1.42, taper=0.18` + TP 分片 `lm_head` 多语 LoRA vs `TP2-Attn-CAST seq_latch`），正式集成全精度零量化未审查变体（复用原版 `bf16` 权重/轻量 19.2 MB 适配器与 `cold-thor-c851c1553862-3145728-16` 预热缓存，`0.825` 显存预算分配 `3.32M+` KV tokens）。
2. **`nvfp4-uncensored` & `bf16` 统一加固**：合入 `fp8_no_gdn_in`、`qwen4_think_guard` 统一死循环/工具重复截断、K31 Watchdog 风险标志强制置零、`qsa_opt` `int32` 强转与取消 `--limit-mm-data-per-request` 4 图限制。
3. **完整数据与 A/B 分析见**：[docs/tp2-uncensored-exploration-and-regression-20261211.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/docs/tp2-uncensored-exploration-and-regression-20261211.md) 与 [docs/tp2-uncensored-regression-20261211.json](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/docs/tp2-uncensored-regression-20261211.json)。
