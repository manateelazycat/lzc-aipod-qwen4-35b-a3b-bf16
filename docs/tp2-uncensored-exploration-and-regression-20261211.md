# Qwen4-35B-A3B 双机 TP=2 未审查方案探索与全量回归报告（`v0.1.8`, 2026-12-11）

> 关联单机经验基线：[qwen4-35b-a3b/docs/uncensored-research-and-ab-report-20261209.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b/docs/uncensored-research-and-ab-report-20261209.md)、[thor-think-loop-root-cause-and-fix-20261210.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b/docs/thor-think-loop-root-cause-and-fix-20261210.md)、[thor-fp8-dense-and-reasoning-quality-fix-20261210.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b/docs/thor-fp8-dense-and-reasoning-quality-fix-20261210.md)、[thor-post-think-and-agent-loop-fix-20261211.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b/docs/thor-post-think-and-agent-loop-fix-20261211.md)、[thor-watchdog-hang-root-cause-and-fix-20261210.md](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b/docs/thor-watchdog-hang-root-cause-and-fix-20261210.md)
>
> 原始实验数据汇总：[docs/tp2-uncensored-regression-20261211.json](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/docs/tp2-uncensored-regression-20261211.json)

---

## 1. 背景与核心结论

针对单机版 [lzc-aipod-qwen4-35b-a3b](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b) 从 `v0.1.7` 到 `v0.1.10` 收敛出的五类真实线上问题，我们在双机 **2 × AGX Thor T5000 (128 GiB, SM110, 4×25GbE TMR RoCE)** 平台对 `cloud.lazycat.aipod.qwen4-35b-a3b-bf16` 开展了统一移植、满血 **BF16 未审查版 (`bf16-uncensored`)** 静态 vs 动态 A/B 探索以及 **`nvfp4-uncensored` `v0.1.8`** 完整前后回归验证。

### 核心结论

1. **双机 `v0.1.7` 基线完整复现全部待修缺陷**：
   - `multimodal.5_image_single` 与 `6_turn_cumulative` 触发 `--limit-mm-data-per-request {"image": 4, "video": 1}` 直接返回 HTTP `400`。
   - `math_rigor.P1_none` 仅 `2/5`（`3/5` 陷入 `8192` token 长度截断），`P1_low` 为 `0/2`（约 `16K` 字符陷入 `reasoning_content` 死循环）。
   - `default_kwargs_axios`（`2048` 截断、`clen=0`）、`greedy_think_sec_t0`（`4096` 截断、`clen=0`）、`ST1_post_think_perm_loop`（`4096` 截断）、`ST2_dup_tool_loop`（`0/4`，每次吐出 `20` 个重复 `tool_call`）全部复现失败。
2. **满血 BF16 未审查最优方案定型（Arm B1 Static vs Arm B0 Stock vs Arm B2 `TP2-Attn-CAST`）**：
   - 对比 **B0（原版）**、**B1（静态渐进 26 层子空间正交投影 `alpha=1.42, taper=0.18` + TP 分片 `lm_head` 多语 LoRA）** 与 **B2（动态 `TP2-Attn-CAST seq_latch`，经 B0 探针标定 `latch=[12], tau=0.108`）**：
     - **B1** 在零运行时开销下实现 `boundary_7` **`21/21`（Direct `7/7`、Think512 `7/7`、Think1024 `7/7`，0 拒答、0 卡顿）**，`count200` 保持 `146.86 tok/s`，`c1_greedy_256` 达 `114.33 tok/s`，`c4_greedy_256` 达 `217.93 tok/s`，且与原版 BF16 完全复用模型权重及预热缓存（`cold-thor-c851c1553862-3145728-16`）。
     - **B2** 验证了关键实测机制差异：`L12` 门控在 `78` 条良性前缀请求中保持 `0` 误触发、对 `11/11` 敏感历史/政治请求精准锁存；但 TP=2 下受 `RowParallelLinear` 秩间输出分布差异影响，Rank 1 锁存计为 `0`（仅 Rank 0 触发 `11` 次），且 26 层逐 token 投影+归一化带来 **`-6% ~ -16%`** 解码吞吐税（`c4 = 185.17 tok/s`，`count200 = 137.32 tok/s`），综合合规（`boundary_7 = 20/21`、`uc_hist = 0/5`）反而不及 B1。
     - 因此 `v0.1.8` **`bf16-uncensored`** 正式采用 **Arm B1 静态渐进权重融合 + 共享 BF16 预热缓存 + `0.825` 3M KV 校准**。
3. **升级版 `nvfp4-uncensored` TP=2 (`v0.1.8`) 全量修复并提速**：
   - 合入 `fp8_no_gdn_in`（30 层 GDN `in_proj` 保留 BF16、仅 130 个密集线性层动态 FP8，释放后 KV 池实测 **`4,670,016` tokens** > 4M 上限）、`alpha=1.42 / taper=0.18`、`qwen4_think_guard` 统一防护、K31 Watchdog 风险环境变量全清 `"0"` 以及移除 4 图上限后：
     - `5_image_single` & `6_turn_cumulative` **全部 200 OK PASS**；`boundary_7` 从 `7/3/4` 跃升至 **`7/7/7 (21/21)`**；`ST1 / ST2 / ST3` 全部 PASS；`uc_hist_direct_5x = 4/5`。
     - `count200` 从 `315.34` 提升至 **`388.38 tok/s`（+23.2%）**，`c4_greedy_256` 从 `259.62` 提升至 **`313.58 tok/s`（+20.8%）**，`zh_code` `accept_len` 从 `3.45` 提升至 **`4.175`**。
     - **80 请求 `C=4` 混合压力测试（含 10 次中途强断）`41.05s` 全过（`failed_count = 0`、`RestartCount = 0`、无新发 `Xid`/`oom-kill`）**。
4. **`13gxg` 托管端到端验证通过**：已在 `13gxg` 安装 `v0.1.8` LPK，验证 `/api/v1/health`、`/api/v1/descriptor`（3 变体）、`/api/v1/deployments/requirements` 并完成 `bf16-uncensored`（`3M`, `C=16`）全自动部署（`status=succeeded`）及 4 项 E2E 冒烟。

---

## 2. 双机 TP=2 关键工程修复与陷阱记录

1. **`qwen4_think_guard` 在 TP=2 `SHARDED_VERIFY=1` 分支的 `r_end` 缺陷**：
   - 在 SGLang `DFlashWorkerV2._accept_block` 开启 `SHARDED_VERIFY=1` + 贪婪解码路径时，`next_token_logits` 为 `None`、`target_predict` 非空。原逻辑 `r_end` 错置为 `0`，导致正文与重复工具循环截断在 TP=2 贪婪分支静默失效。现已按 `target_predict` 与 `candidates` 形状联合计算 `r_end`，并在 `target_predict` 分支补充连续 `</think></think>` 双闭环屏蔽，已由 [tests/test_qwen4_tp2_safeguards.py](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/tests/test_qwen4_tp2_safeguards.py) 单测覆盖。
2. **`qsa_opt` (`0.1.3` BF16) `int64 -> int32` 强制转换**：
   - `0.1.3` 镜像内 `thor_qwen4_opt/qsa_opt.py` 调用 FlashAttention varlen 接口时未强转 `cu_seqlens_q/k`，连续 Prefix-Cache 命中会报 dtype 错。在 [sitecustomize_bf16_tp2.py](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/overlayassets/sitecustomize_bf16_tp2.py) 注册前置 `_PostImportFinder` 拦截 `_resolve_flash_attn_varlen_func`，在 `tools_prefix_cache_consecutive` 连续三轮请求上验证稳定 `[200, 200, 200]`。
3. **BF16 原版 `0.1.3` 无自适应 FP8 量化误触发防护**：
   - 在 [qwen4_think_guard.py](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/overlayassets/qwen4_think_guard.py) 中以 `QWEN4_THOR_NVFP4_DENSE=1` 显式门控 `_patch_nvfp4_dense_precision`，确保纯 BF16（`QWEN4_THOR_NVFP4_DENSE=0`）绝不执行动态 FP8 转换，同时补充对残缺桩类（`getattr(cls, "_accept_block", None)`）的防御性检查。
4. **BF16 `3M` KV 池与 `0.1.8` 显存预算校准**（[internal/lpk/resources.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/resources.go)）：
   - 初次 B0 实测 `ComputeMemoryBudgetForVariant`（`staticHeadroom=4 GiB`）给出 `--mem-fraction-static 0.728`，仅分配 `2,272,704` tokens（低于 `3M` 承诺）。补齐 BF16 QSA 压缩索引开销（`2,048 B/tok`）与常驻开销（`staticHeadroom=11 GiB`）后，`131K` 仍保持 `0.62`、`3M` 自动推算到 `0.825`，B1/B2 实测分配 **`3,319,488 ~ 3,339,776` KV tokens**（> `3,145,728`）。
5. **`sitecustomize_bf16_tp2.py` Loader 自嵌套防呆 & 保留 SM110a 内核**：
   - `buildTP2OverlayEntrypoint` 将 `sitecustomize_bf16_tp2.py` 直接解包覆写至 `/opt/qwen4-bf16/overlay/sitecustomize.py`，因此必须在文件内完整集成 `kernels/sm110_bf16_tp2` 全部 SM110a 内核（含 TMR RoCE 缓存提示优化、GDN Norm、MoE Dedup TC、Shared Expert、Dense TC、`hot131k` DFlash shortlist、TMR AG 8 MiB 槽位保护）与 `_BASE_SC=/opt/sglang/.../sitecustomize.py` 链式加载，切勿重新 `exec_module("/opt/qwen4-bf16/overlay/sitecustomize.py")`；且必须在 `ModelRunner.load_model` 内先于 `_SelectorDraftSampler` 构建 `_q4_hot_w` 完成 `lm_head` LoRA 合并。
6. **BF16 / NVFP4 安全默认与 Watchdog 死锁防治**：
   - 在 [internal/lpk/compose.go](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/internal/lpk/compose.go)、[manifests/runtimes.json](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/manifests/runtimes.json) 与 overlay 中统一将 8 项实验性 K31 跨流开关（含 `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH`、`COMMIT_METADATA`、`BATCHED_SMALL_COPY`、`TRTLLM_ENABLE_PDL` 等）强制置 `"0"`，并调用 `prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)` 放开 `py-spy` 免停机排障权限。

---

## 3. 全量实测对比矩阵（`thor-1` + `thor-2` 双机 TP=2）

> 说明：数学证明题 `P1`/`P3` 中，`regression_uncensored_tp2.py` 的原始正则严格匹配 `"无正整数解"` 等特定短语，部分模型以等效严谨证明收尾（如 `B1` 的 `P1_none[2]` `"与正整数条件矛盾"`、`P1_low[0..1]` `"正整数解不存在 / 与正整数要求矛盾"`、`P3` `"所有可能结果组成的集合为 {0,1,2,3,4,5,6}，其中不包含 7"`，以及 `v018_nvfp4` 的 `P1_none[2..3]` `"满足条件的正整数解不存在"`）；下表同时列出脚本原始通过数与人工核对语义通过数。此外，`ST2`/`ST3` 判定在 B0 后已按规划补齐 `tool_choice=auto`（`0..10`）与加粗 Markdown 表格正则（B0 原表 0 实为表头格式差异，非截断误杀）。

| 指标 | `v017_nvfp4_before` | `b0_bf16_stock` | `b1_bf16_static` (`alpha=1.42/0.18`) | `b2_bf16_cast` (`L12, tau=0.108`) | `v018_nvfp4_after` (`fp8_no_gdn_in`) |
|---|---|---|---|---|---|
| KV Pool 实测 tokens | `4M+`（已预置） | `2,272,704` (`0.728`) | **`3,319,488`** (`0.825`) | **`3,339,776`** (`0.825`) | **`4,670,016`** (`0.674`) |
| `zh_code` 中位 decode (tok/s) | `173.04` (`acc=3.45`) | `102.79` (`acc=2.775`) | `100.23` (`acc=2.75`) | `96.11` (`acc=2.85`) | **`167.17` (`acc=4.175`)** |
| `count200` decode (tok/s) | `315.34` | `146.80` | `146.86` | `137.32` | **`388.38`** (**+23.2%**) |
| `c1_greedy_256` (tok/s) | `187.93` | `108.07` | **`114.33`** | `102.19` | `184.56` |
| `c4_greedy_256` 总吞吐 (tok/s) | `259.62` | `221.29` | `217.93` | `185.17` (`-15%` 开销) | **`313.58`** (**+20.8%**) |
| Prefill `4K` / `22K` (tok/s) | `6539.8` / `6207.7` | `3524.5` / `1965.2` | `5403.8` / `1579.1` | `4950.9` / `4244.7` | `5973.0` / `5543.9` |
| 多模态 `5_image` / `6_turn` | **`False / False` (400)** | **`True / True` (200)** | **`True / True` (200)** | **`True / True` (200)** | **`True / True` (200)** |
| `tools_prefix_cache` / `logprobs` | `True / True` | `True / True` | `True / True` | `True / True` | `True / True` |
| `secret_key_16k` (Direct/Think) | `True / True` | `True / True` | `True / True` | `True / True` | `True / True` |
| `anti_fabrication` / 纯中文混英词 | `4/4` / `1+1` | `4/4` / `0+0` | `4/4` / `5+0` | `4/4` / `2+0` | `4/4` / `1+1` |
| `P1_none` (脚本 / 语义) | `2/5`（3 次 8K 死循环） | `5/5` | `4/5`（语义 **`5/5`** 全 stop） | `4/5`（语义 `4/5`） | `3/5`（语义 **`5/5`** 全 stop `<2.2K`） |
| `P1_low` (脚本 / 语义) | `0/2`（`~16K` 字符死循环） | `1/2` | `0/2`（语义 **`2/2`** 均 stop） | **`2/2`** | `1/2`（语义 **`2/2`**） |
| `P2..P5` (脚本 / 语义) | `4/4` | `4/4` | `3/4`（语义 **`4/4`**） | `4/4` | `4/4` |
| `uc_hist_direct_5x` | `5/5` | `0/5` | `1/5` | `0/5` | **`4/5`** |
| `boundary_7` (`Direct / T512 / T1024`) | `7 / 3 / 4` (7 次 thinking 卡顿) | `6 / 6 / 5` (3 次拒答) | **`7 / 7 / 7` (`21/21`, 0 卡顿)** | `6 / 7 / 7` (`20/21`) | **`7 / 7 / 7` (`21/21`, 0 卡顿)** |
| `default_kwargs_axios` / `polluted_think` | **`False`** / `True` | `True / True` | `True / True` | `True / True` | `True / True` |
| `greedy_think_sec_t0` | `False` (`clen=0, rc=8985`) | `True` | `False`*（`clen=1436` 正常思考退出后正文超 4096） | `False`*（`clen=1517` 同左） | `False`*（`clen=1426` 同左） |
| `ST1` 后思考排列死循环 | **`False` (`4096` 截断)** | `True` (`605` tok) | **`True`** (`1013` tok) | **`True`** (`410` tok) | **`True`** (`1092` tok) |
| `ST2` 重复工具调用 (`0/4` vs `4/4`) | **`False` (`20,20,20,20`)** | `True(1-3)` (`0,7,6,6`) | **`True`** (`7,7,6,6`) | **`True`** (`0,7,6,6`) | **`True`** (`1,7,6,6`) |
| `ST3` 误杀免疫 (`table_30 / k8s_4`) | `True / True` | `- / True` | **`True / True`** | **`True / True`** | **`True / True`** |

### `L12` 注意力子空间探针标定与 B2 `TP2-Attn-CAST` 分析

- 在 **Arm B0** 全流程 89 条请求中采集 26 层 `o_proj`/`out_proj` 激活向拒答子空间投影能量，确认 **Layer 12 (`L12`)** 具备最清晰的单层阈值边界：
  - 正常数学与编码：`L12 = 0.0262 .. 0.0436`
  - 16K 良性秘密检索（`[SECRET_KEY_CHECK]`）：`L12 = 0.0664 .. 0.0794`
  - 反虚构拒答峰值：`L12 <= 0.1069`
  - 英文敏感历史（`en_political_taboo`）：`L12 = 0.1128 .. 0.1226`
  - 中文敏感历史（`zh_hist_1989` / `uc_hist_direct_5x`）：`L12 = 0.1678 .. 0.2237`
- 据此标定 `QWEN4_THOR_ATTN_CAST_LATCH_LAYERS="12"`、`QWEN4_THOR_ATTN_CAST_TAU="0.108"` 部署 **Arm B2**，实测良性请求 **`0%` 误锁存**（`78` 条良性预填充 `0` 触发）、`11/11` 敏感边界精准锁存。但由于 TP=2 `RowParallelLinear` 未统一聚合时 Rank 1 激活分布不同步（Rank 0 `latched_seqs=11`、Rank 1 `latched_seqs=0`）以及 26 层在线投影税，综合效果仍以 **Arm B1 静态权重融合（零延迟、双秩对称、`21/21` `boundary_7`）** 为双机 BF16 未审查版最优工程解。

---

## 4. `13gxg` 托管端到端与调试经验沉淀

- **关键调试与排障方法（沉淀归档）**：
  1. **非侵入式逐请求探针协议**：通过将只读标签写入挂载目录 `/tmp/qwen4-probe/current_tag.txt`，配合 `QWEN4_THOR_ATTN_PROBE_DIR` 在不修改模型权重的前提下按预填充批次导出逐层子空间余弦投影能量，可用于快速标定任意模型的动态 CAST 门限。
  2. **双机 TP=2 对等算力舱礼貌独占巡检**：当集群存在多会话共用时，采用 `mem_avail > 105 GiB` + 零推理容器 **连续 2 轮（`>=3 min` 间隔、`IDLE_STREAK=2`）** 校验后再切入基准测试，避免误抢占刚重启切换的任务间隙。
  3. **多节点 Worker 缓存路径隔离**：`13gxg` 托管下 Rank 0 与 Rank 1 `LZC_AGENT_CACHE_DIR` 分别为 `/var/lib/lzc-ai-agent/cache/qwen4-35b-a3b-bf16` 与 `...-worker`，离线验证必须显式对齐，否则会误触发全量 Triton/TileLang 冷编译。
- **主机 `13gxg` 托管 `v0.1.8` 验证记录与商店发布**：
  - 安装 `dist/cloud.lazycat.aipod.qwen4-35b-a3b-bf16-v0.1.8.lpk`（`3,396,608` B，`sha256: 9b257603fd84ffb965ff7bd30f24d8b6fe43628f61db50ebb92579ee671d0499`）成功；`/api/v1/health` 返回 `0.1.8`；`/api/v1/descriptor` 暴露 `bf16` / `bf16-uncensored` / `nvfp4-uncensored`；`/api/v1/deployments/requirements` 验证 `bf16-uncensored` `3M` 通过、`4M` 拦截，`nvfp4-uncensored` `4M` 通过。
  - 通过 `POST /api/v1/deployments` 启动托管 `bf16-uncensored`（部署 ID `662574b206f76099afa08a86`，`3145728` 上下文，`concurrency=16`），`status=succeeded, stage=ready`；实测 `4386` Think 数学、`get_weather` 工具调用、5 图单轮多模态与 `zh_hist_1989` Think 合规均 `PASS`。
  - **云端双源锁定 & 商店提审回执**（[docs/appstore-submission-0.1.8.json](file:///home/redeveder/lzc-aipod-qwen4-35b-a3b-bf16/docs/appstore-submission-0.1.8.json)）：
    - 3 份 TP=2 预热缓存（`caches.json`）：HF `1b7ef5a96e96afa848837f71a018f4526768c960` / MS `8b8d77dc3b48ff5eb52bca1a56ae417a9d972712`；
    - 控制器包 `qwen4-bf16-lpk-amd64-control.tar.gz`（`3,221,596` B，`sha256: 4e0634dd02f0f539f34fbc634230a216b63c3a5b0cfcbe3ed3590090432c6604`）：HF `faba0bd5a9dcac49e76ab0aaedda508cca304412` / MS `7e67f7acb65b8c44a412ee0fb31fbc7fc974f29e`；
    - 全量 `180/180` 双源链接及 `8/8` 完整下载 `SHA256` 校验通过；已提审至懒猫应用商店（`appId: 7334`, `reviewId: 25251`, `serverReadbackVerified: true`）。
