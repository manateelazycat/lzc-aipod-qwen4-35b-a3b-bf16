#!/usr/bin/env bash
set -euo pipefail

NODE_RANK="${NODE_RANK:?NODE_RANK (0 or 1) required}"
DIST_INIT_ADDR="${DIST_INIT_ADDR:-10.199.0.1:29500}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-bf16-tp2}"
PORT="${PORT:-30000}"
IMAGE="${IMAGE:-local/qwen4-35b-a3b-thor:0.3.0}"
MODEL_DIR="/data/work/qwen4-bf16/models/Qwen4-35B-A3B"
CACHE_DIR="/data/work/qwen4-bf16/cache"
mkdir -p "${CACHE_DIR}/cache" "${CACHE_DIR}/triton" "${CACHE_DIR}/nv" /data/work/qwen4-bf16/nsys

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

EXTRA_DOCKER_ARGS=()
if [ -n "${NSYS_SESSION:-}" ] && [ "${NODE_RANK}" = "0" ]; then
  EXTRA_DOCKER_ARGS+=(-v /usr/local/bin/nsys:/usr/local/bin/nsys:ro -v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro -v /data/work/qwen4-bf16/nsys:/nsys)
fi

DEFAULT_SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path /dflash2 --speculative-dflash-block-size 4 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification --speculative-draft-attention-backend fa4 --cuda-graph-max-bs-decode 16"
SPEC_ARGS="${EXTRA_SGLANG_ARGS:-$DEFAULT_SPEC_ARGS}"

CMD=(python3 -m sglang.launch_server
  --model-path /model
  --served-model-name qwen4-35b-a3b-bf16
  --trust-remote-code
  --tp 2
  --nnodes 2
  --node-rank "${NODE_RANK}"
  --dist-init-addr "${DIST_INIT_ADDR}"
  --dtype bfloat16
  --kv-cache-dtype "${KV_CACHE_DTYPE:-bfloat16}"
  --mem-fraction-static "${MEM_FRAC:-0.825}"
  --max-running-requests "${MAX_REQ:-16}"
  --context-length "${CTX_LEN:-3145728}"
  --chunked-prefill-size "${CHUNK_SIZE:-8192}"
  --disable-prefill-cuda-graph
  --max-mamba-cache-size "${MAX_MAMBA_CACHE:-128}"
  --no-ple-offload-embedding
  --qsa-indexer-dtype "${QSA_IDX_DTYPE:-bfloat16}"
  --linear-attn-prefill-backend "${LIN_PREFILL:-flashinfer}"
  --linear-attn-decode-backend "${LIN_DECODE:-flashinfer}"
  --mamba-ssm-dtype bfloat16
  --reasoning-parser qwen4
  --tool-call-parser qwen4
  --enable-metrics
  --host 0.0.0.0
  --port "${PORT}"
)

if [ -n "${SPEC_ARGS}" ]; then
  read -r -a _extra <<< "${SPEC_ARGS}"
  CMD+=("${_extra[@]}")
fi

if [ -n "${NSYS_SESSION:-}" ] && [ "${NODE_RANK}" = "0" ]; then
  CMD=(nsys launch --session-new=qwen4 --trace=cuda,nvtx,osrt --cuda-graph-trace=node "${CMD[@]}")
fi

docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc=host \
  --network=host \
  --shm-size 16gb \
  --cap-add IPC_LOCK \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --device /dev/mgbe_zc:/dev/mgbe_zc \
  -v "${MODEL_DIR}:/model:ro" \
  -v /data/work/qwen4-bf16/models/Qwen4-35B-A3B-Dflash2:/dflash2:ro \
  -v /opt/tmr:/opt/tmr:ro \
  -v /data/work/qwen4-bf16/hc_v3/qwen4_thor_hc.py:/opt/sglang/lib/python3.12/site-packages/kernels_opt_v2/qwen4_thor_hc.py:ro \
  -v /data/work/qwen4-bf16/hc_v3/build/hc_sm110.so:/opt/sglang/lib/python3.12/site-packages/kernels_opt_v2/build/hc_sm110.so:ro \
  -v /data/work/qwen4-bf16/moe_configs/E=256,N=256,device_name=NVIDIA_Thor.json:/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=256,N=256,device_name=NVIDIA_Thor.json:ro \
  -v /data/work/qwen4-bf16/moe_configs/E=256,N=256,device_name=NVIDIA_Thor_down.json:/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=256,N=256,device_name=NVIDIA_Thor_down.json:ro \
  -v /data/work/qwen4-bf16:/data/work/qwen4-bf16 \
  -v "${CACHE_DIR}/cache:/root/.cache" \
  -v "${CACHE_DIR}/triton:/root/.triton" \
  -v "${CACHE_DIR}/nv:/root/.nv" \
  -v /usr/local/cuda:/usr/local/cuda-host:ro \
  "${EXTRA_DOCKER_ARGS[@]}" \
  -e CUDA_HOME=/usr/local/cuda-host \
  -e PATH=/usr/local/cuda-host/bin:/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e LD_LIBRARY_PATH="/opt/tmr:/usr/local/cuda-host/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
  -e TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda-host/bin/ptxas \
  -e TRITON_PTXAS_PATH=/usr/local/cuda-host/bin/ptxas \
  -e GLOO_SOCKET_IFNAME=mgbe0_0 \
  -e NCCL_SOCKET_IFNAME=mgbe0_0 \
  -e NCCL_NET_PLUGIN=/opt/tmr/libnccl-net-tmr.so \
  -e NCCL_ALGO="${NCCL_ALGO:-Ring}" \
  -e NCCL_PROTO="${NCCL_PROTO:-Simple}" \
  -e NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-33554432}" \
  -e NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-1}" \
  -e NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-1}" \
  -e NCCL_DEBUG="${NCCL_DEBUG:-WARN}" \
  -e TMR_BASE_CORE="${TMR_BASE_CORE:-10}" \
  -e TMR_EXTREME="${TMR_EXTREME:-1}" \
  -e PYTHONPATH=/data/work/qwen4-bf16/overlay \
  -e QWEN4_TMR_ROCE_AR="${QWEN4_TMR_ROCE_AR:-1}" \
  -e QWEN4_TMR_ROCE_AR_MAX_BYTES="${QWEN4_TMR_ROCE_AR_MAX_BYTES:-8388608}" \
  -e QWEN4_THOR_SHARDED_VERIFY="${QWEN4_THOR_SHARDED_VERIFY:-1}" \
  -e QWEN4_THOR_SHARDED_DRAFT="${QWEN4_THOR_SHARDED_DRAFT:-1}" \
  -e SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION="${SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION:-1}" \
  -e SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND="${SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND:-0}" \
  -e SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED="${SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED:-1}" \
  -e QWEN4_THOR_GDN_NORM_SM110="${QWEN4_THOR_GDN_NORM_SM110:-1}" \
  -e QWEN4_THOR_BF16_MOE_SM110="${QWEN4_THOR_BF16_MOE_SM110:-1}" \
  -e QWEN4_THOR_BF16_MOE_MAX_M="${QWEN4_THOR_BF16_MOE_MAX_M:-32}" \
  -e QWEN4_THOR_SHARED_EXPERT_SM110="${QWEN4_THOR_SHARED_EXPERT_SM110:-1}" \
  -e QWEN4_THOR_DENSE_TC_SM110="${QWEN4_THOR_DENSE_TC_SM110:-1}" \
  -e QWEN4_THOR_DENSE_TC_MIN_N="${QWEN4_THOR_DENSE_TC_MIN_N:-256}" \
  -e QWEN4_THOR_LMHEAD_TC_SM110="${QWEN4_THOR_LMHEAD_TC_SM110:-1}" \
  -e TORCH_NCCL_AVOID_RECORD_STREAMS=1 \
  -e QWEN4_THOR_SM110="${QWEN4_THOR_SM110:-1}" \
  -e QWEN4_THOR_CUTEDSL_SM110="${QWEN4_THOR_CUTEDSL_SM110:-0}" \
  -e QWEN4_THOR_KERNELS_OPT="${QWEN4_THOR_KERNELS_OPT:-1}" \
  -e QWEN4_THOR_MOE_FINALIZE_SM110="${QWEN4_THOR_MOE_FINALIZE_SM110:-0}" \
  -e QWEN4_THOR_FUSED_GDN_NORM="${QWEN4_THOR_FUSED_GDN_NORM:-1}" \
  -e QWEN4_THOR_NVFP4_DENSE=0 \
  -e QWEN4_THOR_NVFP4_LMHEAD=0 \
  -e QWEN4_THOR_DFLASH_NVFP4=0 \
  -e QWEN4_THOR_DUAL_VERIFY="${QWEN4_THOR_DUAL_VERIFY:-0}" \
  -e SGLANG_ENABLE_DFLASH_DRAFT_KV_RING="${DFLASH_KV_RING:-1}" \
  -e SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER="${SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER:-1}" \
  -e SGLANG_OPT_DFLASH_AUX_GRAPH="${SGLANG_OPT_DFLASH_AUX_GRAPH:-0}" \
  -e SGLANG_OPT_DFLASH_AUX_OVERLAP="${SGLANG_OPT_DFLASH_AUX_OVERLAP:-0}" \
  -e SGLANG_OPT_DFLASH_COMMIT_METADATA="${SGLANG_OPT_DFLASH_COMMIT_METADATA:-1}" \
  -e SGLANG_OPT_DFLASH_TP_AUX_FC="${SGLANG_OPT_DFLASH_TP_AUX_FC:-1}" \
  -e SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY="${SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY:-1}" \
  -e SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH="${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-1}" \
  -e QWEN4_THOR_DFLASH_TC_SM110="${QWEN4_THOR_DFLASH_TC_SM110:-1}" \
  -e QWEN4_THOR_DFLASH_HOT_VOCAB="${QWEN4_THOR_DFLASH_HOT_VOCAB:-/data/work/qwen4-bf16/hot131k.json}" \
  -e QWEN4_THOR_HC_RDMA_PREFETCH="${QWEN4_THOR_HC_RDMA_PREFETCH:-0}" \
  -e QWEN4_THOR_HC_FP8=0 \
  -e THOR_QSA_PREFILL_FA4="${THOR_QSA_PREFILL_FA4:-1}" \
  -e THOR_QSA_TRITON_PREFILL_OPT="${THOR_QSA_TRITON_PREFILL_OPT:-1}" \
  -e THOR_HC_PREFILL_OPT="${THOR_HC_PREFILL_OPT:-1}" \
  -e QWEN4_THOR_QSA_TRTLLM_DECODE="${QWEN4_THOR_QSA_TRTLLM_DECODE:-0}" \
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang \
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${ALLOW_LONGER_CTX:-1}" \
  -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  -e SGLANG_DEEPGEMM_PDL=0 \
  -e TRITON_CACHE_DIR=/root/.triton \
  -e CUDA_CACHE_PATH=/root/.nv \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e CUBLASLT_WORKSPACE_SIZE="${CUBLASLT_WORKSPACE_SIZE:-33554432}" \
  -e OMP_NUM_THREADS="${OMP_THREADS:-2}" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  "${IMAGE}" \
  "${CMD[@]}"
