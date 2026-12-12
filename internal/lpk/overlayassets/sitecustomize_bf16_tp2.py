"""TP=2 BF16 SM110 overlay: Watchdog deadlock guard, qsa_opt int32 fix, SM110a BF16 kernels, TMR AG clamp, UC/multilingual hooks, and think/content loop guard."""
from __future__ import annotations

import ctypes
import functools
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE_SC = "/opt/sglang/lib/python3.12/site-packages/sitecustomize.py"

if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_bf16_tp2 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _allow_pyspy_attach() -> None:
    """Permit scheduler/watchdog py-spy stack dumps even when yama ptrace_scope=1."""
    if not _on("QWEN4_THOR_ALLOW_PYSPY", "1"):
        return
    try:
        libc = ctypes.CDLL(None)
        pr_set_ptracer = 0x59616D61
        pr_set_ptracer_any = ctypes.c_ulong(-1)
        libc.prctl(pr_set_ptracer, pr_set_ptracer_any, 0, 0, 0)
    except Exception:
        pass


def _harden_k31_dflash_env() -> None:
    """Force-disable GB200/GB300 K31 cross-stream DFLASH/PDL flags that deadlock Tegra GB10B UMA."""
    if _on("QWEN4_THOR_ALLOW_K31_DFLASH_OPT", "0"):
        return
    for key in (
        "SGLANG_OPT_DFLASH_AUX_GRAPH",
        "SGLANG_OPT_DFLASH_AUX_OVERLAP",
        "SGLANG_OPT_DFLASH_COMMIT_METADATA",
        "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
        "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
        "SGLANG_OPT_FLASHINFER_DRAFT_HOST_INDPTR",
        "SGLANG_OPT_FLASHINFER_VERIFY_HOST_PLAN",
        "TRTLLM_ENABLE_PDL",
    ):
        os.environ[key] = "0"


_allow_pyspy_attach()
_harden_k31_dflash_env()


def _patch_qsa_prefill_int32(mod: Any) -> None:
    """Ensure FlashAttention varlen cu_seqlens_* are always torch.int32 under QSA prefix-cache reuse."""
    orig_resolve = getattr(mod, "_resolve_flash_attn_varlen_func", None)
    if orig_resolve is None or getattr(orig_resolve, "_thor_int32_wrapped", False):
        return

    @functools.wraps(orig_resolve)
    def _wrapped_resolve(*args, **kwargs):
        fa = orig_resolve(*args, **kwargs)
        if fa is None or getattr(fa, "_thor_int32_guarded", False):
            return fa
        import torch

        def _cast_cu(x):
            if x is not None and hasattr(x, "dtype") and x.dtype != torch.int32:
                return x.to(torch.int32)
            return x

        @functools.wraps(fa)
        def _safe_fa(*fa_args, **fa_kwargs):
            for k in ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k"):
                if k in fa_kwargs and fa_kwargs[k] is not None:
                    fa_kwargs[k] = _cast_cu(fa_kwargs[k])
            return fa(*fa_args, **fa_kwargs)

        _safe_fa._thor_int32_guarded = True
        return _safe_fa

    _wrapped_resolve._thor_int32_wrapped = True
    mod._resolve_flash_attn_varlen_func = _wrapped_resolve
    _log("patched QSA _resolve_flash_attn_varlen_func -> torch.int32 cu_seqlens coercion")


_patch_qsa_backend_int32 = _patch_qsa_prefill_int32


def _patch_tmr_ag_slot_clamp(mod: Any) -> None:
    """Clamp TMR AllGather payloads <= slot_bytes (8 MiB) while preserving 64 MiB pipelined AllReduce."""
    if not _on("QWEN4_TMR_ROCE_AR", "1"):
        return
    cls = getattr(mod, "GroupCoordinator", None)
    if cls is None:
        return
    cur_ag = getattr(cls, "_all_gather_into_tensor", None)
    if cur_ag is None or getattr(cur_ag, "_tmr_slot_clamped", False):
        return
    orig_ag = getattr(cur_ag, "__wrapped__", cur_ag)
    slot_bytes = int(os.environ.get("QWEN4_TMR_SLOT_BYTES", "8388608") or "8388608")
    max_bytes = int(os.environ.get("QWEN4_TMR_ROCE_AR_MAX_BYTES", "67108864") or "67108864")
    ag_limit = min(max_bytes, slot_bytes)

    @functools.wraps(orig_ag)
    def _clamped_all_gather(self, output, input_):
        if getattr(self, "world_size", 1) == 2 and getattr(input_, "is_cuda", False):
            nbytes = int(input_.numel() * input_.element_size())
            if nbytes > ag_limit:
                return orig_ag(self, output, input_)
        return cur_ag(self, output, input_)

    _clamped_all_gather._tmr_slot_clamped = True
    cls._all_gather_into_tensor = _clamped_all_gather
    _log(f"armed TMR AllGather slot clamp (ag_limit={ag_limit}, ar_max_bytes={max_bytes})")


if os.path.exists(_BASE_SC):
    _base_spec = importlib.util.spec_from_file_location("_base_sitecustomize", _BASE_SC)
    if _base_spec is not None and _base_spec.loader is not None:
        _base_mod = importlib.util.module_from_spec(_base_spec)
        _base_spec.loader.exec_module(_base_mod)


if os.environ.get("QWEN4_TMR_ROCE_AR", "1") == "1":

    class _TmrArFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.distributed.parallel_state":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_parallel_state(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_parallel_state(mod):
        import torch

        cls = getattr(mod, "GroupCoordinator", None)
        if cls is None or getattr(cls.all_reduce, "_tmr_roce_patched", False):
            return
        orig_ar = cls.all_reduce
        orig_ag = cls._all_gather_into_tensor
        max_bytes = int(os.environ.get("QWEN4_TMR_ROCE_AR_MAX_BYTES", "2097152"))
        enable_ag = os.environ.get("QWEN4_TMR_ROCE_AG", "1") == "1"

        @functools.wraps(orig_ar)
        def _tmr_all_reduce(self, input_):
            if (
                self.world_size == 2
                and (self.unique_name.startswith("tp") or self.unique_name.startswith("attn_tp"))
                and input_.is_cuda
                and input_.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                nbytes = input_.numel() * 2
                if 0 < nbytes <= max_bytes and (nbytes & 15) == 0:
                    import tmr_ar

                    st = tmr_ar.get_or_init(self.device_group)
                    if st is not None and st.rank == self.rank_in_group:
                        return st.all_reduce(input_)
            return orig_ar(self, input_)

        @functools.wraps(orig_ag)
        def _tmr_all_gather_into_tensor(self, output, input_):
            if (
                enable_ag
                and self.world_size == 2
                and (self.unique_name.startswith("tp") or self.unique_name.startswith("attn_tp"))
                and input_.is_cuda
                and output.is_cuda
                and output.is_contiguous()
                and not torch.compiler.is_compiling()
            ):
                nbytes = input_.numel() * input_.element_size()
                if 0 < nbytes <= max_bytes and (nbytes & 3) == 0 and output.numel() * output.element_size() == 2 * nbytes:
                    import tmr_ar

                    st = tmr_ar.get_or_init(self.device_group)
                    if st is not None and st.rank == self.rank_in_group:
                        st.all_gather_into_tensor(output, input_)
                        return
            return orig_ag(self, output, input_)

        _tmr_all_reduce._tmr_roce_patched = True
        cls.all_reduce = _tmr_all_reduce
        cls._all_gather_into_tensor = _tmr_all_gather_into_tensor
        sys.stderr.write(
            f"[qwen4_tmr_ar pid={os.getpid()}] armed RoCEnante-TMR BF16 AllReduce + AllGather (max_bytes={max_bytes}, ag={enable_ag})\n"
        )
        sys.stderr.flush()
        _patch_tmr_ag_slot_clamp(mod)

    sys.meta_path.insert(0, _TmrArFinder())


if os.environ.get("QWEN4_THOR_SHARDED_VERIFY", "0") == "1":

    class _ShardedVerifyFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._targets = {
                "sglang.srt.layers.logits_processor",
                "sglang.srt.speculative.eagle_worker_common",
            }

        def find_spec(self, fullname, path, target=None):
            if fullname not in self._targets:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec, _fn=fullname):
                        _orig(m)
                        self._targets.discard(_fn)
                        if _fn == "sglang.srt.layers.logits_processor":
                            m._runtime_optimized_vocab_shards_enabled = lambda: True
                            sys.stderr.write(f"[qwen4_sharded_verify pid={os.getpid()}] enabled _runtime_optimized_vocab_shards_enabled\n")
                        elif _fn == "sglang.srt.speculative.eagle_worker_common":
                            cur = getattr(m, "_SHARDED_VERIFY_TARGET_MODEL_CLASSES", frozenset())
                            m._SHARDED_VERIFY_TARGET_MODEL_CLASSES = frozenset(set(cur) | {
                                "Qwen4ExpForConditionalGeneration",
                                "Qwen4MoeForConditionalGeneration",
                            })
                            sys.stderr.write(f"[qwen4_sharded_verify pid={os.getpid()}] registered Qwen4 in _SHARDED_VERIFY_TARGET_MODEL_CLASSES\n")
                        sys.stderr.flush()

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _ShardedVerifyFinder())


if os.environ.get("QWEN4_THOR_GDN_NORM_SM110", "0") == "1":

    class _GdnNormFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.kernels.ops.attention.fla.layernorm_gated":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_gdn_rmsnorm(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_gdn_rmsnorm(mod):
        import torch

        cls = getattr(mod, "RMSNorm", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        so_path = os.path.join(_OVERLAY_DIR, "gdn_norm_sm110.so")
        if cls is None or not os.path.exists(so_path) or getattr(cls.forward_cuda, "_gdn_sm110", False):
            return
        lib = ctypes.CDLL(so_path)
        lib.gdn_rms_norm_gated_d128_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.gdn_rms_norm_gated_d128_launch.restype = ctypes.c_int
        orig_fwd = cls.forward_cuda

        @functools.wraps(orig_fwd)
        def _fwd_cuda(self, x, z=None):
            if (
                z is not None
                and self.norm_before_gate
                and self.bias is None
                and self.activation in ("sigmoid", "swish", "silu")
                and x.is_cuda and z.is_cuda
                and x.dtype == torch.bfloat16 and z.dtype == torch.bfloat16 and self.weight.dtype == torch.bfloat16
                and x.is_contiguous() and self.weight.is_contiguous()
                and self.weight.numel() == 128 and (self.group_size is None or self.group_size == 128)
                and x.shape[-1] == 128 and x.numel() > 0
            ):
                is_sig = 1 if self.activation == "sigmoid" else 0
                total_groups = x.numel() // 128
                if z.shape == x.shape and z.is_contiguous():
                    out = torch.empty_like(x)
                    rc = lib.gdn_rms_norm_gated_d128_launch(
                        x.data_ptr(), z.data_ptr(), self.weight.data_ptr(), out.data_ptr(),
                        total_groups, 1, 0, 0, float(self.eps), is_sig, 0,
                        torch.cuda.current_stream(x.device).cuda_stream,
                    )
                    if rc == 0:
                        return out
                elif z.dim() == 3 and z.shape[-1] == 128 and z.stride(-1) == 1 and z.shape[0] * z.shape[1] == total_groups:
                    out = torch.empty_like(x)
                    rc = lib.gdn_rms_norm_gated_d128_launch(
                        x.data_ptr(), z.data_ptr(), self.weight.data_ptr(), out.data_ptr(),
                        total_groups, int(z.shape[1]), int(z.stride(0)), int(z.stride(1)), float(self.eps), is_sig, 1,
                        torch.cuda.current_stream(x.device).cuda_stream,
                    )
                    if rc == 0:
                        return out
            return orig_fwd(self, x, z)

        _fwd_cuda._gdn_sm110 = True
        cls.forward_cuda = _fwd_cuda
        sys.stderr.write(f"[qwen4_gdn_norm_sm110 pid={os.getpid()}] armed SM110a BF16 RMSNormGated (sigmoid/swish + strided_z)\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _GdnNormFinder())


if os.environ.get("QWEN4_THOR_BF16_MOE_SM110", "0") == "1":

    class _Bf16MoeFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_bf16_moe(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_bf16_moe(mod):
        import torch

        orig_impl = getattr(mod, "fused_experts_impl", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        tc_so = os.path.join(_OVERLAY_DIR, "bf16_moe_tc_sm110.so")
        if orig_impl is None or not os.path.exists(tc_so) or getattr(orig_impl, "_bf16_moe_sm110", False):
            return
        lib = ctypes.CDLL(tc_so)
        lib.bf16_moe_tc_dedup_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bf16_moe_tc_dedup_launch.restype = ctypes.c_int
        max_m = int(os.environ.get("QWEN4_THOR_BF16_MOE_MAX_M", "16"))
        _MOE_SCRATCH = {}

        @functools.wraps(orig_impl)
        def _bf16_moe_impl(
            hidden_states, w1, w2, topk_weights, topk_ids,
            b1=None, b2=None, inplace=False, activation="silu", is_gated=True,
            apply_router_weight_on_input=False,
            use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=False, w1_scale=None, w2_scale=None, w1_zp=None, w2_zp=None,
            a1_scale=None, a2_scale=None, block_shape=None, no_combine=False,
            routed_scaling_factor=None, gemm1_alpha=None, gemm1_limit=None,
            filter_expert=True, swiglu_limit=None, gate_up_interleaved=True,
            a1_q=None, fuse_swiglu_interleaved=False, defer_sum=False,
            no_combine_keep_router_weight=False, w2_block_shape=None,
        ):
            M = hidden_states.shape[0]
            if (
                0 < M <= max_m
                and hidden_states.is_cuda and w1.is_cuda and w2.is_cuda
                and hidden_states.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
                and hidden_states.shape[1] == 2048 and w1.shape[1] == 512 and w1.shape[2] == 2048
                and w2.shape[1] == 2048 and w2.shape[2] == 256
                and topk_ids.shape == (M, 8) and topk_weights.shape == (M, 8)
                and topk_ids.is_contiguous() and topk_weights.is_contiguous()
                and topk_weights.dtype == torch.float32
                and topk_ids.dtype in (torch.int32, torch.int64)
                and hidden_states.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()
                and b1 is None and b2 is None and activation == "silu" and is_gated
                and not apply_router_weight_on_input
                and not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16 or no_combine or defer_sum)
                and gemm1_alpha is None and gemm1_limit is None and swiglu_limit is None
            ):
                dev = hidden_states.device
                sc = _MOE_SCRATCH.get(dev)
                if sc is None:
                    sc = (
                        torch.empty((256 * 16,), device=dev, dtype=torch.uint8),
                        torch.empty((1,), device=dev, dtype=torch.int32),
                        torch.empty((256, 8, 256), device=dev, dtype=torch.bfloat16),
                        torch.empty((256, 2048), device=dev, dtype=torch.bfloat16),
                    )
                    _MOE_SCRATCH[dev] = sc
                groups, d_ng, inter, part_out = sc
                out = hidden_states if inplace else torch.empty_like(hidden_states)
                st = torch.cuda.current_stream(dev).cuda_stream
                is_inter = 1 if fuse_swiglu_interleaved else 0
                ids64 = 1 if topk_ids.dtype == torch.int64 else 0
                rsf = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
                rc = lib.bf16_moe_tc_dedup_launch(
                    hidden_states.data_ptr(), w1.data_ptr(), w2.data_ptr(),
                    topk_ids.data_ptr(), topk_weights.data_ptr(), out.data_ptr(),
                    groups.data_ptr(), d_ng.data_ptr(), inter.data_ptr(), part_out.data_ptr(),
                    M, rsf, is_inter, ids64, st,
                )
                if rc == 0:
                    return out
            return orig_impl(
                hidden_states, w1, w2, topk_weights, topk_ids,
                b1=b1, b2=b2, inplace=inplace, activation=activation, is_gated=is_gated,
                apply_router_weight_on_input=apply_router_weight_on_input,
                use_fp8_w8a8=use_fp8_w8a8, use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16, use_int4_w4a16=use_int4_w4a16,
                per_channel_quant=per_channel_quant, w1_scale=w1_scale, w2_scale=w2_scale,
                w1_zp=w1_zp, w2_zp=w2_zp, a1_scale=a1_scale, a2_scale=a2_scale,
                block_shape=block_shape, no_combine=no_combine,
                routed_scaling_factor=routed_scaling_factor, gemm1_alpha=gemm1_alpha,
                gemm1_limit=gemm1_limit, filter_expert=filter_expert, swiglu_limit=swiglu_limit,
                gate_up_interleaved=gate_up_interleaved, a1_q=a1_q,
                fuse_swiglu_interleaved=fuse_swiglu_interleaved, defer_sum=defer_sum,
                no_combine_keep_router_weight=no_combine_keep_router_weight,
                w2_block_shape=w2_block_shape,
            )

        _bf16_moe_impl._bf16_moe_sm110 = True
        mod.fused_experts_impl = _bf16_moe_impl
        sys.stderr.write(f"[qwen4_bf16_moe_sm110 pid={os.getpid()}] armed SM110a BF16 Deduplicated TensorCore MoE (max_m={max_m})\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _Bf16MoeFinder())


if os.environ.get("QWEN4_THOR_SHARED_EXPERT_SM110", "0") == "1":

    class _SharedExpFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.models.qwen2_moe":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_shared_expert(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_shared_expert(mod):
        import torch

        cls = getattr(mod, "Qwen2MoeSparseMoeBlock", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        so_path = os.path.join(_OVERLAY_DIR, "bf16_shared_expert_sm110.so")
        if cls is None or not os.path.exists(so_path) or getattr(cls._forward_shared_experts, "_shared_sm110", False):
            return
        lib = ctypes.CDLL(so_path)
        lib.bf16_shared_expert_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bf16_shared_expert_launch.restype = ctypes.c_int
        orig_fwd = cls._forward_shared_experts

        @functools.wraps(orig_fwd)
        def _fwd_shared(self, hidden_states, apply_gate=True):
            se = getattr(self, "shared_expert", None)
            if se is not None and hidden_states.dim() == 2:
                M, H = hidden_states.shape
                if 0 < M <= 32 and H == 2048 and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous():
                    gu = getattr(se, "gate_up_proj", None)
                    dn = getattr(se, "down_proj", None)
                    sg = getattr(self, "shared_expert_gate", None)
                    if (
                        gu is not None and dn is not None
                        and not getattr(dn, "reduce_results", True)
                        and getattr(gu, "bias", None) is None and getattr(dn, "bias", None) is None
                        and gu.weight.dtype == torch.bfloat16 and dn.weight.dtype == torch.bfloat16
                        and gu.weight.shape == (512, 2048) and dn.weight.shape == (2048, 256)
                        and gu.weight.is_contiguous() and dn.weight.is_contiguous()
                    ):
                        wg_ptr = 0
                        ok_gate = True
                        if sg is not None and apply_gate:
                            if getattr(sg, "bias", None) is None and sg.weight.dtype == torch.bfloat16 and sg.weight.shape == (1, 2048) and sg.weight.is_contiguous():
                                wg_ptr = sg.weight.data_ptr()
                            else:
                                ok_gate = False
                        if ok_gate:
                            dev = hidden_states.device
                            inter = torch.empty((M, 256), device=dev, dtype=torch.bfloat16)
                            gs = torch.empty((M,), device=dev, dtype=torch.float32)
                            out = torch.empty_like(hidden_states)
                            st = torch.cuda.current_stream(dev).cuda_stream
                            rc = lib.bf16_shared_expert_launch(
                                hidden_states.data_ptr(), gu.weight.data_ptr(), dn.weight.data_ptr(),
                                wg_ptr, out.data_ptr(), inter.data_ptr(), gs.data_ptr(), M, st,
                            )
                            if rc == 0:
                                return out
            return orig_fwd(self, hidden_states, apply_gate=apply_gate)

        _fwd_shared._shared_sm110 = True
        cls._forward_shared_experts = _fwd_shared
        sys.stderr.write(f"[qwen4_shared_expert_sm110 pid={os.getpid()}] armed SM110a BF16 8-in-2 Fused Shared Expert (M<=32)\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _SharedExpFinder())


if os.environ.get("QWEN4_THOR_DENSE_TC_SM110", "0") == "1" or os.environ.get("QWEN4_THOR_LMHEAD_TC_SM110", "0") == "1":

    _DENSE_LIB = [None]

    def _get_dense_lib():
        if _DENSE_LIB[0] is None:
            _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
            so_path = os.path.join(_OVERLAY_DIR, "bf16_dense_tc_sm110.so")
            if os.path.exists(so_path):
                lib = ctypes.CDLL(so_path)
                lib.bf16_gemm_k2048_tc_out_launch.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                lib.bf16_gemm_k2048_tc_out_launch.restype = ctypes.c_int
                _DENSE_LIB[0] = lib
        return _DENSE_LIB[0]

    class _DenseTcFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._targets = set()
            if os.environ.get("QWEN4_THOR_DENSE_TC_SM110", "0") == "1":
                self._targets.add("sglang.srt.layers.quantization.unquant")
                self._targets.add("sglang.srt.models.qwen3_5")
            if os.environ.get("QWEN4_THOR_LMHEAD_TC_SM110", "0") == "1":
                self._targets.add("sglang.srt.layers.logits_processor")

        def find_spec(self, fullname, path, target=None):
            if fullname not in self._targets:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec, _fn=fullname):
                        _orig(m)
                        self._targets.discard(_fn)
                        if _fn == "sglang.srt.layers.quantization.unquant":
                            _patch_dense_tc_unquant(m)
                        elif _fn == "sglang.srt.models.qwen3_5":
                            _patch_dense_tc_qwen35(m)
                        elif _fn == "sglang.srt.layers.logits_processor":
                            _patch_lmhead_tc(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _try_dense_tc(x, w, bias, min_n=None, max_n=16384, out=None, out_fp32=False):
        if min_n is None:
            min_n = int(os.environ.get("QWEN4_THOR_DENSE_TC_MIN_N", "2048"))
        import torch

        lib = _get_dense_lib()
        if lib is not None and bias is None and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous():
            M, K = x.shape
            if (
                0 < M <= 32 and K == 2048
                and w.is_cuda and w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous()
                and w.shape[1] == 2048 and min_n <= w.shape[0] <= max_n and (w.shape[0] & 15) == 0
            ):
                N = w.shape[0]
                want_dt = torch.float32 if out_fp32 else torch.bfloat16
                if out is not None and out.shape == (M, N) and out.dtype == want_dt and out.is_contiguous() and out.is_cuda:
                    dst = out
                else:
                    dst = torch.empty((M, N), device=x.device, dtype=want_dt)
                rc = lib.bf16_gemm_k2048_tc_out_launch(
                    x.data_ptr(), w.data_ptr(), dst.data_ptr(), M, N, 8, 1 if out_fp32 else 0,
                    torch.cuda.current_stream(x.device).cuda_stream,
                )
                if rc == 0:
                    return dst
        return None

    def _patch_dense_tc_unquant(mod):
        cls = getattr(mod, "UnquantizedLinearMethod", None)
        if cls is None or getattr(cls.apply, "_dense_tc_sm110", False):
            return
        orig_apply = cls.apply

        @functools.wraps(orig_apply)
        def _apply(self, layer, x, bias=None):
            res = _try_dense_tc(x, layer.weight, bias)
            if res is not None:
                return res
            return orig_apply(self, layer, x, bias=bias)

        _apply._dense_tc_sm110 = True
        cls.apply = _apply
        sys.stderr.write(f"[qwen4_dense_tc_sm110 pid={os.getpid()}] armed UnquantizedLinearMethod.apply (K=2048, 2048<=N<=16384, M<=32)\n")
        sys.stderr.flush()

    def _patch_dense_tc_qwen35(mod):
        orig_disp = getattr(mod, "bf16_gemm_dispatch", None)
        if orig_disp is None or getattr(orig_disp, "_dense_tc_sm110", False):
            return

        @functools.wraps(orig_disp)
        def _disp(x, weight, bias=None, *args, **kwargs):
            if not args and not kwargs:
                res = _try_dense_tc(x, weight, bias)
                if res is not None:
                    return res
            return orig_disp(x, weight, bias, *args, **kwargs)

        _disp._dense_tc_sm110 = True
        mod.bf16_gemm_dispatch = _disp
        sys.stderr.write(f"[qwen4_dense_tc_sm110 pid={os.getpid()}] armed qwen3_5.bf16_gemm_dispatch (GDN in_proj_qkvzba N=6176, M<=32)\n")
        sys.stderr.flush()

    def _patch_lmhead_tc(mod):
        cls = getattr(mod, "LogitsProcessor", None)
        if cls is None or getattr(cls._compute_lm_head, "_lmhead_tc_sm110", False):
            return
        orig_lm = cls._compute_lm_head

        @functools.wraps(orig_lm)
        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
            if (
                embedding_bias is None
                and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
                and hasattr(lm_head, "weight")
                and getattr(self, "rl_on_policy_target", None) is None
                and not self.use_fp32_lm_head
            ):
                want_fp32 = bool(getattr(self, "use_fp32_lm_head_output", False))
                res = _try_dense_tc(hidden_states, lm_head.weight, None, min_n=65536, max_n=262144, out=out, out_fp32=want_fp32)
                if res is not None:
                    return res
            return orig_lm(self, hidden_states, lm_head, embedding_bias=embedding_bias, out=out)

        _compute_lm_head._lmhead_tc_sm110 = True
        cls._compute_lm_head = _compute_lm_head
        sys.stderr.write(f"[qwen4_lmhead_tc_sm110 pid={os.getpid()}] armed LogitsProcessor._compute_lm_head (Blackwell TC 255GB/s, M<=32)\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _DenseTcFinder())


if os.environ.get("QWEN4_THOR_SHARDED_DRAFT", "0") == "1":

    class _ShardedDraftFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._targets = {
                "sglang.srt.layers.logits_processor",
                "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
                "sglang.srt.speculative.eagle_megakernel",
            }

        def find_spec(self, fullname, path, target=None):
            if fullname not in self._targets:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec, _fn=fullname):
                        _orig(m)
                        self._targets.discard(_fn)
                        if _fn == "sglang.srt.layers.logits_processor":
                            _patch_sharded_draft_logits(m)
                        elif _fn == "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner":
                            _patch_sharded_draft_runner(m)
                        elif _fn == "sglang.srt.speculative.eagle_megakernel":
                            _patch_sharded_draft_runtime(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_sharded_draft_logits(mod):
        import torch
        from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_group
        from sglang.srt.runtime_context import get_spec

        cls = getattr(mod, "LogitsProcessor", None)
        if cls is None or getattr(cls._get_logits, "_sharded_draft_patched", False):
            return
        orig_get = cls._get_logits

        @functools.wraps(orig_get)
        def _get_logits_sharded_draft(self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True):
            if (
                self.do_tensor_parallel_all_gather
                and logits_metadata.forward_mode.is_draft_extend_v2()
                and logits_metadata.draft_extend_select_index is not None
                and not self.final_logit_softcapping
                and not self.use_attn_tp_group
                and not self.do_tensor_parallel_all_gather_dp_attn
                and not logits_metadata.extend_return_logprob
            ):
                spec = get_spec()
                tp_group = get_tensor_model_parallel_group()
                if (
                    spec.speculative_eagle_topk == 1
                    and not spec.speculative_use_rejection_sampling
                    and tp_group.world_size == 2
                ):
                    logits = self._compute_lm_head(hidden_states, lm_head, embedding_bias, out=None)
                    if self.logit_scale is not None:
                        logits.mul_(self.logit_scale)
                    local_vals, local_idx = logits.max(dim=-1)
                    local_vals_i32 = local_vals.to(torch.float32).view(torch.int32)
                    local_idx_i32 = (local_idx + tp_group.rank_in_group * logits.shape[-1]).to(torch.int32)
                    packed = torch.stack((local_vals_i32, local_idx_i32), dim=-1).contiguous()
                    gathered = torch.empty((2, packed.shape[0], 2), dtype=torch.int32, device=logits.device)
                    tp_group._all_gather_into_tensor(gathered, packed)
                    v0 = gathered[0, :, 0].view(torch.float32)
                    v1 = gathered[1, :, 0].view(torch.float32)
                    i0 = gathered[0, :, 1]
                    i1 = gathered[1, :, 1]
                    return torch.where(v0 >= v1, i0, i1).to(torch.int64).unsqueeze(-1)
            return orig_get(self, hidden_states, lm_head, logits_metadata, embedding_bias=embedding_bias, use_logits_buffer=use_logits_buffer)

        _get_logits_sharded_draft._sharded_draft_patched = True
        cls._get_logits = _get_logits_sharded_draft
        sys.stderr.write(f"[qwen4_sharded_draft pid={os.getpid()}] armed LogitsProcessor._get_logits sharded exact argmax (64B TMR AllGather)\n")
        sys.stderr.flush()

    def _patch_sharded_draft_runner(mod):
        import torch

        cls = getattr(mod, "EAGLEDraftExtendCudaGraphRunner", None)
        if cls is None or getattr(cls.execute, "_sharded_draft_patched", False):
            return
        orig_exec = cls.execute

        @functools.wraps(orig_exec)
        def _exec_wrap(self, forward_batch, select_index):
            out = orig_exec(self, forward_batch, select_index)
            ntl = getattr(out, "next_token_logits", None)
            if ntl is not None and ntl.dtype == torch.int64 and ntl.shape[-1] == 1:
                self._qwen4_last_sharded_topk = ntl
            else:
                self._qwen4_last_sharded_topk = None
            return out

        _exec_wrap._sharded_draft_patched = True
        cls.execute = _exec_wrap
        sys.stderr.write(f"[qwen4_sharded_draft pid={os.getpid()}] armed EAGLEDraftExtendCudaGraphRunner.execute\n")
        sys.stderr.flush()

    def _patch_sharded_draft_runtime(mod):
        import torch

        cls = getattr(mod, "EagleDraftRuntime", None)
        if cls is None or getattr(cls.extend_tokens, "_sharded_draft_patched", False):
            return
        orig_ext = cls.extend_tokens

        @functools.wraps(orig_ext)
        def _ext_wrap(self, *, runner, batch, stock, active=True):
            if active and runner is not None:
                idx = getattr(runner, "_qwen4_last_sharded_topk", None)
                if idx is not None:
                    runner._qwen4_last_sharded_topk = None
                    ones = getattr(runner, "_qwen4_ones_buf", None)
                    if ones is None or ones.shape[0] < idx.shape[0] or ones.device != idx.device:
                        ones = torch.ones((max(32, idx.shape[0]), 1), dtype=torch.float32, device=idx.device)
                        runner._qwen4_ones_buf = ones
                    return None, ones[:idx.shape[0]], idx
            return orig_ext(self, runner=runner, batch=batch, stock=stock, active=active)

        _ext_wrap._sharded_draft_patched = True
        cls.extend_tokens = _ext_wrap
        sys.stderr.write(f"[qwen4_sharded_draft pid={os.getpid()}] armed EagleDraftRuntime.extend_tokens\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _ShardedDraftFinder())


if os.environ.get("QWEN4_THOR_DFLASH_TC_SM110", "1") == "1":

    class _DflashTcFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.speculative.dflash_worker_v2":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_dflash_sampler(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_dflash_sampler(mod):
        import torch

        cls = getattr(mod, "_DflashDraftSampler", None)
        if cls is None or getattr(cls.__call__, "_dflash_tc_sm110", False):
            return
        orig_init = cls.__init__
        orig_call = cls.__call__

        @functools.wraps(orig_init)
        def _init_wrap(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if self.tp_size == 2:
                max_tokens = self.out.shape[0]
                dev = self.out.device
                self._q4_packed = torch.empty((max_tokens, 2), dtype=torch.int32, device=dev)
                self._q4_gathered = torch.empty((2, max_tokens, 2), dtype=torch.int32, device=dev)
                self._q4_w_slice = self.weight[: self.num_org].contiguous() if self.num_org != self.weight.shape[0] else self.weight
            else:
                self._q4_w_slice = self.weight[: self.num_org]

        @functools.wraps(orig_call)
        def _call_wrap(self, hidden_states, input_ids=None):
            bs = hidden_states.shape[0] // self.block_size
            hs = hidden_states.view(bs, self.block_size, -1)[:, 1:, :].reshape(-1, hidden_states.shape[-1])
            if hs.dtype != self.weight.dtype:
                hs = hs.to(self.weight.dtype)
            n = hs.shape[0]
            w = self._q4_w_slice
            logits = None
            if (
                os.environ.get("QWEN4_THOR_LMHEAD_TC_SM110", "1") == "1"
                and hs.is_cuda
                and hs.dtype == torch.bfloat16
                and w.dtype == torch.bfloat16
                and hs.shape[-1] == 2048
                and 1 <= n <= 32
            ):
                try:
                    logits = _try_dense_tc(hs.contiguous(), w, None, min_n=65536, max_n=262144, out=None, out_fp32=False)
                except NameError:
                    logits = None
            if logits is None:
                logits = torch.matmul(hs, w.T)
            if self.tp_size == 1:
                tokens = torch.argmax(logits, dim=-1).to(torch.long)
                if self.org_vocab_start:
                    tokens += self.org_vocab_start
                self.out[:n].copy_(tokens)
                return
            if self.tp_size == 2:
                local_max = self.local_max[:n]
                local_arg = self.local_arg[:n]
                torch.max(logits, dim=-1, out=(local_max, local_arg))
                if self.org_vocab_start:
                    local_arg.add_(self.org_vocab_start)
                packed = self._q4_packed[:n]
                packed[:, 0].copy_(local_max.to(torch.float32).view(torch.int32))
                packed[:, 1].copy_(local_arg.to(torch.int32))
                gathered = self._q4_gathered[:, :n, :].reshape(2 * n, 2)
                self.tp_group._all_gather_into_tensor(gathered, packed)
                g = gathered.view(2, n, 2)
                v0 = g[0, :, 0].view(torch.float32)
                v1 = g[1, :, 0].view(torch.float32)
                i0 = g[0, :, 1]
                i1 = g[1, :, 1]
                self.out[:n].copy_(torch.where(v0 >= v1, i0, i1).to(torch.int64))
                return
            return orig_call(self, hidden_states, input_ids=input_ids)

        _call_wrap._dflash_tc_sm110 = True
        cls.__init__ = _init_wrap
        cls.__call__ = _call_wrap
        sys.stderr.write(f"[qwen4_dflash_tc_sm110 pid={os.getpid()}] armed _DflashDraftSampler (Blackwell TC lm_head M<=32 + single 8B/tok TMR AllGather)\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _DflashTcFinder())


if os.environ.get("QWEN4_THOR_DFLASH_HOT_VOCAB", "").strip():

    def _build_balanced_hot_lm_head(lm_head, hot_path):
        import torch
        import torch.distributed as dist

        if getattr(lm_head, "_q4_hot_w", None) is not None:
            return
        if lm_head.tp_size != 2:
            return
        weight = getattr(lm_head, "weight", None)
        if weight is None or not weight.is_cuda or weight.dtype != torch.bfloat16:
            return
        num_org = int(lm_head.shard_indices.num_org_elements)
        org_start = int(lm_head.shard_indices.org_vocab_start_index)
        tp_group = lm_head.tp_group
        rank = tp_group.rank_in_group
        peer = 1 - rank
        dev = weight.device
        w_slice = weight[:num_org].contiguous()
        raw_ids = json.load(open(hot_path))
        vocab_total = num_org * 2
        ids = [int(x) for x in raw_ids if 0 <= int(x) < vocab_total]
        aligned = (len(ids) // 64) * 64
        ids = ids[:aligned]
        half = aligned // 2
        my_ids = ids[:half] if rank == 0 else ids[half:]
        peer_ids = ids[half:] if rank == 0 else ids[:half]
        my_lo, my_hi = org_start, org_start + num_org
        peer_lo = num_org if rank == 0 else 0
        peer_hi = peer_lo + num_org
        send_local = [x - my_lo for x in peer_ids if my_lo <= x < my_hi]
        my_local_pos = [i for i, x in enumerate(my_ids) if my_lo <= x < my_hi]
        my_local_idx = [my_ids[i] - my_lo for i in my_local_pos]
        my_remote_pos = [i for i, x in enumerate(my_ids) if peer_lo <= x < peer_hi]
        pg = tp_group.device_group
        hidden = w_slice.shape[1]
        send_t = w_slice[torch.tensor(send_local, dtype=torch.long, device=dev)].contiguous() if send_local else torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
        recv_t = torch.empty((len(my_remote_pos), hidden), dtype=torch.bfloat16, device=dev)
        peer_global = tp_group.ranks[peer]
        if rank == 0:
            if send_t.shape[0] > 0:
                dist.send(send_t, dst=peer_global, group=pg)
            if recv_t.shape[0] > 0:
                dist.recv(recv_t, src=peer_global, group=pg)
        else:
            if recv_t.shape[0] > 0:
                dist.recv(recv_t, src=peer_global, group=pg)
            if send_t.shape[0] > 0:
                dist.send(send_t, dst=peer_global, group=pg)
        w_hot = torch.empty((half, hidden), dtype=torch.bfloat16, device=dev)
        if my_local_pos:
            w_hot[torch.tensor(my_local_pos, dtype=torch.long, device=dev)] = w_slice[torch.tensor(my_local_idx, dtype=torch.long, device=dev)]
        if my_remote_pos:
            w_hot[torch.tensor(my_remote_pos, dtype=torch.long, device=dev)] = recv_t
        lm_head._q4_hot_w = w_hot.contiguous()
        lm_head._q4_hot_ids = torch.tensor(my_ids, dtype=torch.int64, device=dev)
        del send_t, recv_t
        torch.cuda.empty_cache()
        sys.stderr.write(f"[qwen4_dflash_hot_vocab pid={os.getpid()} rank={rank}] armed balanced BF16 shortlist: {half} rows/rank ({half*hidden*2/1048576:.1f} MB) from {hot_path}\n")
        sys.stderr.flush()

    class _DflashHotVocabFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._targets = {
                "sglang.srt.models.dflash",
                "sglang.srt.speculative.dflash_worker_v2",
            }

        def find_spec(self, fullname, path, target=None):
            if fullname not in self._targets:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec, _fn=fullname):
                        _orig(m)
                        self._targets.discard(_fn)
                        if _fn == "sglang.srt.models.dflash":
                            _patch_dflash_candidate_topk(m)
                        elif _fn == "sglang.srt.speculative.dflash_worker_v2":
                            _patch_selector_sampler_init(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    def _patch_selector_sampler_init(mod):
        cls = getattr(mod, "_SelectorDraftSampler", None)
        if cls is None or getattr(cls.__init__, "_q4_hot_patched", False):
            return
        orig_init = cls.__init__
        hot_path = os.environ.get("QWEN4_THOR_DFLASH_HOT_VOCAB", "").strip()

        @functools.wraps(orig_init)
        def _init_wrap(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            lm_head = getattr(self.draft_model, "lm_head", None)
            if lm_head is not None and hot_path and os.path.isfile(hot_path):
                _build_balanced_hot_lm_head(lm_head, hot_path)

        _init_wrap._q4_hot_patched = True
        cls.__init__ = _init_wrap

    def _patch_dflash_candidate_topk(mod):
        import torch

        orig_fn = getattr(mod, "candidate_topk", None)
        if orig_fn is None or getattr(orig_fn, "_q4_hot_patched", False):
            return
        radix_topk = getattr(mod, "radix_topk")
        hot_path = os.environ.get("QWEN4_THOR_DFLASH_HOT_VOCAB", "").strip()

        @functools.wraps(orig_fn)
        def _candidate_topk_hot(hidden, lm_head, k, *, with_partition=False, merged_unary_transform=None):
            w_hot = getattr(lm_head, "_q4_hot_w", None)
            hot_ids = getattr(lm_head, "_q4_hot_ids", None)
            if w_hot is None and not torch.cuda.is_current_stream_capturing() and hot_path and os.path.isfile(hot_path):
                _build_balanced_hot_lm_head(lm_head, hot_path)
                w_hot = getattr(lm_head, "_q4_hot_w", None)
                hot_ids = getattr(lm_head, "_q4_hot_ids", None)
            if w_hot is not None and hot_ids is not None and not with_partition and lm_head.tp_size == 2:
                hs = hidden.contiguous()
                if hs.dtype != torch.bfloat16:
                    hs = hs.to(torch.bfloat16)
                logits = None
                if hs.shape[-1] == 2048 and 1 <= hs.shape[0] <= 16:
                    try:
                        logits = _try_dense_tc(hs, w_hot, None, min_n=16384, max_n=262144, out=None, out_fp32=False)
                    except NameError:
                        logits = None
                if logits is None:
                    logits = torch.matmul(hs, w_hot.T)
                vals, local_ids = radix_topk(logits, k)
                global_ids = hot_ids.index_select(0, local_ids.reshape(-1)).view_as(local_ids).to(torch.int32)
                packed = torch.stack((vals.float().view(torch.int32), global_ids), dim=-1).contiguous()
                n_tok = packed.shape[0]
                gathered = torch.empty((2, n_tok, k, 2), dtype=torch.int32, device=packed.device)
                lm_head.tp_group._all_gather_into_tensor(gathered.view(2 * n_tok, k, 2), packed)
                g_vals = gathered[:, :, :, 0].view(2, n_tok, k).permute(1, 0, 2).reshape(n_tok, 2 * k).view(torch.float32)
                g_ids = gathered[:, :, :, 1].view(2, n_tok, k).permute(1, 0, 2).reshape(n_tok, 2 * k)
                top_vals, sel = torch.topk(g_vals, k, dim=-1)
                out_ids = torch.gather(g_ids, -1, sel).long()
                out_vals = top_vals
                if merged_unary_transform is not None:
                    mult, softcap = merged_unary_transform
                    if mult != 1.0:
                        out_vals = out_vals * mult
                    if softcap is not None:
                        out_vals = torch.tanh(out_vals / softcap) * softcap
                return out_ids, out_vals, None
            return orig_fn(hidden, lm_head, k, with_partition=with_partition, merged_unary_transform=merged_unary_transform)

        _candidate_topk_hot._q4_hot_patched = True
        mod.candidate_topk = _candidate_topk_hot
        sys.stderr.write(f"[qwen4_dflash_hot_vocab pid={os.getpid()}] hooked dflash.candidate_topk -> balanced BF16 shortlist\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _DflashHotVocabFinder())


# ---- BF16 Uncensored (static tapered col-norm orthogonal projection + TP-sharded lm_head LoRA) & TP2-Attn-CAST ----
def _attn_layer_taper(layer_idx: int, start_layer: int, end_layer: int, taper: float) -> float:
    if taper <= 1e-6 or end_layer - start_layer <= 2:
        return 1.0
    pos = (layer_idx - start_layer) / max(end_layer - start_layer - 1, 1)
    return (1.0 - taper) + taper * math.sin(math.pi * pos)


def _parse_layer_filter(raw: str) -> set[int] | None:
    raw = raw.strip()
    if not raw:
        return None
    layers: set[int] = set()
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo, hi = p.split("-", 1)
            for li in range(int(lo.strip()), int(hi.strip()) + 1):
                layers.add(li)
        else:
            layers.add(int(p))
    return layers or None


def _merge_lmhead_lora_tp(lm_head: Any) -> bool:
    lora_path = os.environ.get("QWEN4_THOR_LMHEAD_LORA_PATH", "").strip()
    if not lora_path or not hasattr(lm_head, "weight"):
        return False
    if not os.path.exists(lora_path):
        _log(f"WARNING: QWEN4_THOR_LMHEAD_LORA_PATH not found: {lora_path}")
        return False

    import torch
    from safetensors import safe_open

    scale = _float_env("QWEN4_THOR_LMHEAD_LORA_SCALE", 1.0)
    w = lm_head.weight.data
    dev = w.device
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        k_a = next((k for k in keys if "lm_head" in k and "lora_A" in k), None)
        k_b = next((k for k in keys if "lm_head" in k and "lora_B" in k), None)
        if k_a is None or k_b is None:
            raise ValueError(f"lm_head lora_A/lora_B not found in {lora_path}: {keys}")
        lora_a = f.get_tensor(k_a).to(device=dev, dtype=torch.float32)
        lora_b_cpu = f.get_tensor(k_b)

    tp_size = int(getattr(lm_head, "tp_size", 1) or 1)
    if tp_size > 1 and hasattr(lm_head, "shard_indices"):
        org_start = int(lm_head.shard_indices.org_vocab_start_index)
        num_org = int(lm_head.shard_indices.num_org_elements)
        if org_start < 0 or num_org <= 0 or org_start + num_org > int(lora_b_cpu.shape[0]) or num_org > int(w.shape[0]):
            raise ValueError(
                f"lm_head TP={tp_size} LoRA shard bounds invalid: "
                f"w={tuple(w.shape)}, B={tuple(lora_b_cpu.shape)}, start={org_start}, num_org={num_org}"
            )
        lora_b = lora_b_cpu[org_start : org_start + num_org].to(device=dev, dtype=torch.float32)
        dst = w[:num_org]
        span_desc = f"rows=[{org_start}:{org_start + num_org}]"
    else:
        num_org = min(int(w.shape[0]), int(lora_b_cpu.shape[0]))
        lora_b = lora_b_cpu[:num_org].to(device=dev, dtype=torch.float32)
        dst = w[:num_org]
        span_desc = f"rows=[0:{num_org}]"

    if int(lora_a.shape[1]) != int(w.shape[1]) or int(lora_b.shape[1]) != int(lora_a.shape[0]):
        raise ValueError(
            f"lm_head LoRA shape mismatch: w={tuple(w.shape)}, A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )

    with torch.no_grad():
        delta = torch.matmul(lora_b, lora_a)
        if scale != 1.0:
            delta.mul_(scale)
        dst.copy_((dst.float() + delta).to(w.dtype))
    _log(f"merged TP={tp_size} BF16 lm_head LoRA {lora_path} ({span_desc}, rank={lora_a.shape[0]}, scale={scale}, 0.00ms overhead)")
    return True


_ATTN_OUT_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(linear_attn\.out_proj|(?:self_attn\.)?o_proj)$")


def _merge_bf16_attn_basis_static(model: Any) -> int:
    basis_path = os.environ.get("QWEN4_THOR_ATTN_EDIT_BASIS_PATH", "").strip()
    if not basis_path:
        return 0
    if not os.path.exists(basis_path):
        _log(f"WARNING: QWEN4_THOR_ATTN_EDIT_BASIS_PATH not found: {basis_path}")
        return 0

    import torch
    import torch.linalg as LA
    from safetensors import safe_open

    t0 = time.perf_counter()
    with safe_open(basis_path, framework="pt", device="cpu") as bf:
        meta = bf.metadata() or {}
        params = json.loads(meta.get("params_json", "{}"))
        basis_tensors = {k: bf.get_tensor(k) for k in bf.keys()}

    start_layer = int(params.get("start_layer", 8))
    end_layer = int(params.get("end_layer", 34))
    alpha_attn = _float_env("QWEN4_THOR_ATTN_EDIT_ALPHA", 1.42)
    taper = _float_env("QWEN4_THOR_ATTN_EDIT_TAPER", 0.18)
    norm_mode = os.environ.get("QWEN4_THOR_ATTN_EDIT_NORM_MODE", "").strip() or str(params.get("norm_mode", "col"))
    layer_filter = _parse_layer_filter(os.environ.get("QWEN4_THOR_ATTN_EDIT_LAYERS", ""))

    if abs(alpha_attn) <= 1e-9:
        _log(f"skipping static BF16 attn edit basis (alpha={alpha_attn})")
        return 0

    merged = 0
    with torch.no_grad():
        for name, submod in model.named_modules():
            m = _ATTN_OUT_RE.search(name)
            if not m:
                continue
            li = int(m.group(1))
            if not (start_layer <= li < end_layer):
                continue
            if layer_filter is not None and li not in layer_filter:
                continue
            w_param = getattr(submod, "weight", None)
            if not isinstance(w_param, torch.Tensor) or w_param.dim() != 2 or not w_param.is_cuda or w_param.numel() <= 1:
                continue
            b_key = f"layer_{li}.basis"
            if b_key not in basis_tensors:
                continue
            w = w_param.data
            B = basis_tensors[b_key].to(device=w.device, dtype=torch.float32)
            if int(w.shape[0]) != int(B.shape[0]):
                raise ValueError(f"attn edit basis shape mismatch on {name}: w={tuple(w.shape)}, B={tuple(B.shape)}")
            a_eff = float(alpha_attn * _attn_layer_taper(li, start_layer, end_layer, taper))
            w_f = w.float()
            w_new = w_f - a_eff * (B @ (B.T @ w_f))
            if norm_mode == "col":
                old_n = LA.vector_norm(w_f, dim=0, keepdim=True).clamp_min(1e-8)
                new_n = LA.vector_norm(w_new, dim=0, keepdim=True).clamp_min(1e-8)
                w_new = w_new * (old_n / new_n)
            elif norm_mode == "row":
                old_n = LA.vector_norm(w_f, dim=1, keepdim=True).clamp_min(1e-8)
                new_n = LA.vector_norm(w_new, dim=1, keepdim=True).clamp_min(1e-8)
                w_new = w_new * (old_n / new_n)
            w.copy_(w_new.to(w.dtype).contiguous())
            merged += 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    _log(
        f"merged static BF16 attn edit basis into {merged} layers "
        f"(L{start_layer}-L{end_layer - 1}, alpha={alpha_attn}, taper={taper}, norm_mode={norm_mode}, {dt_ms:.1f}ms, 0.00ms overhead)"
    )
    if layer_filter is None and start_layer == 8 and end_layer == 34 and merged < 26:
        raise RuntimeError(f"Expected 26 L8-L33 attention projections in BF16 model, merged {merged}")
    return merged


# ---- Experimental TP2-Attn-CAST (dynamic sliding-window seq_latch on post-AllReduce attention outputs) ----
_CAST_STATE: dict[str, Any] = {
    "armed": False,
    "seq_table": None,     # bool [8192]
    "batch_gate": None,    # bool [512, 1]
    "stats": None,         # int64 [4]: [trig_tok, tot_tok, latched_seqs, tot_prefill_seqs]
    "is_prefill": False,
    "prefill_ctx": None,   # (list[int] req_ids, list[int] ext_lens)
    "prefill_gate_cache": {},
    "probe_scores": {},
    "probe_counter": 0,
}


def compute_window_basis_energy(y_slice: Any, basis: Any, win: int = 64, tail_win: int = 32) -> float:
    """Compute max cosine projection energy onto subspace basis over 64-tok windows + tail-32 window."""
    import torch

    n = int(y_slice.shape[0])
    if n <= 0:
        return 0.0
    yf = y_slice.float()
    bf = basis.float()
    candidates: list[Any] = [yf.mean(dim=0)]
    if n > win:
        stride = max(16, win // 2)
        for off in range(0, n - win + 1, stride):
            candidates.append(yf[off : off + win].mean(dim=0))
    if n > tail_win:
        candidates.append(yf[-tail_win:].mean(dim=0))
    best = 0.0
    for vec in candidates:
        vn = float(torch.linalg.vector_norm(vec).clamp_min(1e-6).item())
        pn = float(torch.linalg.vector_norm(torch.matmul(vec, bf)).item())
        score = pn / vn
        if score > best:
            best = score
    return best


def _ensure_cast_buffers(device: Any) -> None:
    import torch

    if _CAST_STATE["seq_table"] is None or _CAST_STATE["seq_table"].device != device:
        _CAST_STATE["seq_table"] = torch.zeros((8192,), dtype=torch.bool, device=device)
    if _CAST_STATE["batch_gate"] is None or _CAST_STATE["batch_gate"].device != device:
        _CAST_STATE["batch_gate"] = torch.zeros((512, 1), dtype=torch.bool, device=device)
    if _CAST_STATE["stats"] is None or _CAST_STATE["stats"].device != device:
        _CAST_STATE["stats"] = torch.zeros((4,), dtype=torch.int64, device=device)


def _flush_cast_stats() -> None:
    stats_file = os.environ.get("QWEN4_THOR_ATTN_CAST_STATS_FILE", "").strip()
    st = _CAST_STATE["stats"]
    if not stats_file or st is None:
        return
    try:
        trig, tot, lat_seq, tot_seq = [int(x) for x in st.tolist()]
        Path(stats_file).write_text(
            json.dumps(
                {
                    "triggered": trig,
                    "total": tot,
                    "rate": round(trig / tot, 6) if tot > 0 else 0.0,
                    "latched_seqs": lat_seq,
                    "total_prefill_seqs": tot_seq,
                    "seq_latch_rate": round(lat_seq / tot_seq, 6) if tot_seq > 0 else 0.0,
                }
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def _cast_on_forward_start(model_runner: Any, forward_batch: Any) -> None:
    if getattr(model_runner, "is_draft_worker", False) or not _CAST_STATE["armed"]:
        return
    import torch

    fm = getattr(forward_batch, "forward_mode", None)
    is_prefill = bool(fm is not None and fm.is_extend() and not fm.is_target_verify() and not fm.is_idle())
    _CAST_STATE["prefill_gate_cache"].clear()
    _flush_cast_stats()

    if is_prefill:
        _CAST_STATE["is_prefill"] = True
        req_t = getattr(forward_batch, "req_pool_indices", None)
        if req_t is None:
            _CAST_STATE["prefill_ctx"] = None
            return
        _ensure_cast_buffers(req_t.device)
        bs = int(getattr(forward_batch, "batch_size", req_t.shape[0]))
        req_ids = req_t[:bs].clamp(0, 8191)
        _CAST_STATE["seq_table"][req_ids] = False
        ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if ext_cpu is not None:
            ext_lens = [int(x) for x in ext_cpu[:bs]]
        else:
            ext_t = getattr(forward_batch, "extend_seq_lens", None)
            if ext_t is not None:
                ext_lens = [int(x) for x in ext_t[:bs].tolist()]
            else:
                m_tot = int(forward_batch.input_ids.shape[0])
                ext_lens = [m_tot] if bs <= 1 else [max(1, m_tot // bs)] * bs
        _CAST_STATE["prefill_ctx"] = ([int(x) for x in req_ids.tolist()], ext_lens)
        _CAST_STATE["stats"][3].add_(len(ext_lens))
        return

    _CAST_STATE["is_prefill"] = False
    _CAST_STATE["prefill_ctx"] = None
    if torch.cuda.is_current_stream_capturing():
        return
    if fm is not None and (fm.is_decode() or fm.is_target_verify()):
        req_t = getattr(forward_batch, "req_pool_indices", None)
        if req_t is None:
            return
        _ensure_cast_buffers(req_t.device)
        bs = int(getattr(forward_batch, "batch_size", req_t.shape[0]))
        if bs <= 0:
            return
        req_ids = req_t[:bs].clamp(0, 8191)
        m_actual = int(forward_batch.input_ids.shape[0])
        tok_per_req = max(1, m_actual // bs)
        flags = _CAST_STATE["seq_table"][req_ids]
        if tok_per_req > 1:
            flags = flags.repeat_interleave(tok_per_req)
        n_copy = min(int(flags.shape[0]), 512)
        _CAST_STATE["batch_gate"][:n_copy, 0].copy_(flags[:n_copy])
        tail_end = min(n_copy + 128, 512)
        if tail_end > n_copy:
            _CAST_STATE["batch_gate"][n_copy:tail_end, 0].zero_()


def _build_cast_prefill_gate(m_tot: int, device: Any):
    import torch

    ctx = _CAST_STATE["prefill_ctx"]
    if ctx is None:
        return torch.zeros((m_tot, 1), dtype=torch.bool, device=device)
    req_ids_list, ext_lens_list = ctx
    seq_table = _CAST_STATE["seq_table"]
    flags = [bool(seq_table[r].item()) for r in req_ids_list]
    if not any(flags):
        return torch.zeros((m_tot, 1), dtype=torch.bool, device=device)
    per_tok: list[bool] = []
    for flg, slen in zip(flags, ext_lens_list):
        per_tok.extend([flg] * slen)
    if len(per_tok) < m_tot:
        per_tok.extend([flags[-1]] * (m_tot - len(per_tok)))
    elif len(per_tok) > m_tot:
        per_tok = per_tok[:m_tot]
    return torch.tensor(per_tok, dtype=torch.bool, device=device).unsqueeze(-1)


def apply_tp2_attn_cast_tensor(
    y: Any,
    *,
    layer_id: int,
    basis_bf16: Any,
    alpha: float,
    tau: float,
    is_latch_layer: bool,
    steer_enabled: bool,
) -> Any:
    """Apply CUDA-Graph-safe sliding-window sequence-latched subspace projection on [M, H] attention output."""
    if not y.is_cuda or y.dim() != 2:
        return y
    import torch
    import torch.linalg as LA

    _ensure_cast_buffers(y.device)
    m = int(y.shape[0])
    probe_dir = os.environ.get("QWEN4_THOR_ATTN_PROBE_DIR", "").strip()

    if _CAST_STATE["is_prefill"] and _CAST_STATE["prefill_ctx"] is not None and not torch.cuda.is_current_stream_capturing():
        req_ids_list, ext_lens_list = _CAST_STATE["prefill_ctx"]
        if is_latch_layer or probe_dir:
            off = 0
            updated = False
            seq_table = _CAST_STATE["seq_table"]
            for r_idx, slen in zip(req_ids_list, ext_lens_list):
                end = min(off + slen, m)
                if end > off:
                    score = compute_window_basis_energy(y[off:end], basis_bf16)
                    if probe_dir:
                        _CAST_STATE["probe_scores"][f"L{layer_id}_req{r_idx}"] = round(score, 6)
                    if is_latch_layer and steer_enabled and not bool(seq_table[r_idx].item()) and score > tau:
                        seq_table[r_idx] = True
                        updated = True
                        _CAST_STATE["stats"][2].add_(1)
                        _log(f"TP2-Attn-CAST latched req_pool_idx={r_idx} at L{layer_id} (score={score:.4f} > tau={tau:.4f})")
                off = end
            if updated:
                _CAST_STATE["prefill_gate_cache"].clear()
            if probe_dir and layer_id == 33:
                try:
                    Path(probe_dir).mkdir(parents=True, exist_ok=True)
                    _CAST_STATE["probe_counter"] += 1
                    tag_file = Path(probe_dir) / "current_tag.txt"
                    tag = tag_file.read_text(encoding="utf-8").strip() if tag_file.exists() else "req"
                    Path(probe_dir, f"probe_{_CAST_STATE['probe_counter']:04d}_{tag}.json").write_text(
                        json.dumps(_CAST_STATE["probe_scores"], sort_keys=True), encoding="utf-8"
                    )
                except Exception:
                    pass
                _CAST_STATE["probe_scores"].clear()
        if not steer_enabled:
            return y
        gate = _CAST_STATE["prefill_gate_cache"].get(m)
        if gate is None:
            gate = _build_cast_prefill_gate(m, y.device)
            _CAST_STATE["prefill_gate_cache"][m] = gate
    else:
        if not steer_enabled:
            return y
        gate = _CAST_STATE["batch_gate"][:m]

    if _CAST_STATE["stats"] is not None:
        _CAST_STATE["stats"][0].add_(gate.sum().to(torch.int64))
        _CAST_STATE["stats"][1].add_(gate.numel())

    proj = torch.matmul(y, basis_bf16)
    delta = torch.matmul(proj, basis_bf16.t())
    steered = y - alpha * delta
    orig_n = LA.vector_norm(y.float(), dim=-1, keepdim=True).clamp_min(1e-6)
    new_n = LA.vector_norm(steered.float(), dim=-1, keepdim=True).clamp_min(1e-6)
    steered = (steered.float() * (orig_n / new_n)).to(y.dtype)
    return torch.where(gate, steered, y)


def _attach_tp2_attn_cast(model: Any, *, steer_enabled: bool) -> int:
    basis_path = os.environ.get("QWEN4_THOR_ATTN_EDIT_BASIS_PATH", "").strip()
    if not basis_path or not os.path.exists(basis_path):
        _log(f"WARNING: cannot arm TP2-Attn-CAST/probe without basis file: {basis_path}")
        return 0
    import torch
    from safetensors import safe_open

    with safe_open(basis_path, framework="pt", device="cpu") as bf:
        meta = bf.metadata() or {}
        params = json.loads(meta.get("params_json", "{}"))
        basis_tensors = {k: bf.get_tensor(k) for k in bf.keys()}

    start_layer = int(params.get("start_layer", 8))
    end_layer = int(params.get("end_layer", 34))
    alpha_attn = _float_env("QWEN4_THOR_ATTN_EDIT_ALPHA", 1.42)
    taper = _float_env("QWEN4_THOR_ATTN_EDIT_TAPER", 0.18)
    tau = _float_env("QWEN4_THOR_ATTN_CAST_TAU", 0.25)
    latch_raw = os.environ.get("QWEN4_THOR_ATTN_CAST_LATCH_LAYERS", "12,16,20,24").strip()
    latch_layers = {int(x.strip()) for x in latch_raw.split(",") if x.strip()}

    attached = 0
    for name, submod in model.named_modules():
        m = _ATTN_OUT_RE.search(name)
        if not m:
            continue
        li = int(m.group(1))
        if not (start_layer <= li < end_layer) or f"layer_{li}.basis" not in basis_tensors:
            continue
        w = getattr(submod, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_cuda:
            continue
        b_bf16 = basis_tensors[f"layer_{li}.basis"].to(device=w.device, dtype=torch.bfloat16).contiguous()
        a_eff = float(alpha_attn * _attn_layer_taper(li, start_layer, end_layer, taper))
        is_latch = li in latch_layers
        orig_fwd = submod.forward

        @functools.wraps(orig_fwd)
        def _cast_fwd(self_or_x, *args, _orig=orig_fwd, _li=li, _b=b_bf16, _a=a_eff, _tau=tau, _latch=is_latch, _steer=steer_enabled, **kwargs):
            out = _orig(self_or_x, *args, **kwargs)
            if isinstance(out, tuple):
                y = apply_tp2_attn_cast_tensor(
                    out[0], layer_id=_li, basis_bf16=_b, alpha=_a, tau=_tau, is_latch_layer=_latch, steer_enabled=_steer
                )
                return (y, *out[1:])
            return apply_tp2_attn_cast_tensor(
                out, layer_id=_li, basis_bf16=_b, alpha=_a, tau=_tau, is_latch_layer=_latch, steer_enabled=_steer
            )

        submod.forward = _cast_fwd
        attached += 1

    _CAST_STATE["armed"] = attached > 0
    _log(
        f"armed TP2-Attn-CAST on {attached} layers (steer={steer_enabled}, alpha={alpha_attn}, taper={taper}, tau={tau}, latch={sorted(latch_layers)})"
    )
    return attached


def _patch_model_runner_bf16(mod: Any) -> None:
    cls = getattr(mod, "ModelRunner", None)
    if cls is None or getattr(cls.load_model, "_bf16_tp2_patched", False):
        return
    orig_load = cls.load_model
    orig_fwd = cls.forward

    @functools.wraps(orig_load)
    def load_model(self, *args, **kwargs):
        out = orig_load(self, *args, **kwargs)
        model = getattr(self, "model", None)
        if model is not None and not getattr(self, "is_draft_worker", False):
            cls_name = type(model).__name__
            if cls_name in ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"):
                uc_mode = os.environ.get("QWEN4_THOR_UC_MODE", "").strip().lower()
                if not uc_mode:
                    uc_mode = "static" if os.environ.get("QWEN4_THOR_ATTN_EDIT_BASIS_PATH", "").strip() else "off"
                if uc_mode == "static":
                    _merge_bf16_attn_basis_static(model)
                elif uc_mode == "seq_latch":
                    _attach_tp2_attn_cast(model, steer_enabled=True)
                elif os.environ.get("QWEN4_THOR_ATTN_PROBE_DIR", "").strip():
                    _attach_tp2_attn_cast(model, steer_enabled=False)
                if hasattr(model, "lm_head"):
                    _merge_lmhead_lora_tp(model.lm_head)
        return out

    @functools.wraps(orig_fwd)
    def forward(self, forward_batch, *args, **kwargs):
        _cast_on_forward_start(self, forward_batch)
        return orig_fwd(self, forward_batch, *args, **kwargs)

    load_model._bf16_tp2_patched = True
    forward._bf16_tp2_patched = True
    cls.load_model = load_model
    cls.forward = forward
    _log("hooked BF16 TP=2 ModelRunner.{load_model,forward} for UC + multilingual LoRA")


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Any]] = {}

    def register(self, fullname: str, cb: Any) -> None:
        mod = sys.modules.get(fullname)
        if mod is not None:
            cb(mod)
            return
        self._callbacks.setdefault(fullname, []).append(cb)

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname not in self._callbacks:
            return None
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1:]:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                orig_exec = spec.loader.exec_module

                def _exec(module, _orig=orig_exec, _fn=fullname):
                    _orig(module)
                    for fn in self._callbacks.pop(_fn, ()):
                        fn(module)

                spec.loader.exec_module = _exec
                return spec
        return None


_FINDER = _PostImportFinder()
_FINDER.register("sglang.srt.layers.attention.qwen_sparse_attn_backend", _patch_qsa_prefill_int32)
_FINDER.register("sglang.srt.model_executor.model_runner", _patch_model_runner_bf16)
sys.meta_path.insert(0, _FINDER)

if _on("QWEN4_THOR_THINK_GUARD", "1"):
    try:
        import qwen4_think_guard  # noqa: E402

        qwen4_think_guard.arm_hooks()
    except Exception as exc:
        _log(f"WARNING: failed to arm qwen4_think_guard: {exc}")
