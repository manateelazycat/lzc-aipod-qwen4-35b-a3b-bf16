import importlib.util
import os
import sys

os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "0"


def _patch_qsa_prefill_int32(mod):
    """Ensure FlashAttention varlen cu_seqlens_* are always torch.int32 under QSA prefix-cache reuse."""
    orig_resolve = getattr(mod, "_resolve_flash_attn_varlen_func", None)
    if orig_resolve is None or getattr(orig_resolve, "_thor_int32_wrapped", False):
        return
    import functools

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
    sys.stderr.write(f"[qwen4_tp2 pid={os.getpid()}] patched QSA _resolve_flash_attn_varlen_func -> torch.int32 cu_seqlens coercion\n")
    sys.stderr.flush()


_patch_qsa_backend_int32 = _patch_qsa_prefill_int32


if "sglang.srt.layers.attention.qwen_sparse_attn_backend" in sys.modules:
    _patch_qsa_prefill_int32(sys.modules["sglang.srt.layers.attention.qwen_sparse_attn_backend"])
else:
    import importlib.abc

    class _QsaInt32Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.layers.attention.qwen_sparse_attn_backend":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_qsa_prefill_int32(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _QsaInt32Finder())

_BASE_SC = "/opt/sglang/lib/python3.12/site-packages/sitecustomize.py"
if os.path.exists(_BASE_SC):
    spec = importlib.util.spec_from_file_location("_base_sitecustomize", _BASE_SC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

if os.environ.get("QWEN4_TMR_ROCE_AR", "1") == "1":
    import functools
    import importlib.abc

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
        sys.stderr.write(f"[qwen4_tmr_ar pid={os.getpid()}] armed RoCEnante-TMR BF16 AllReduce + AllGather (max_bytes={max_bytes}, ag={enable_ag})\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _TmrArFinder())

if os.environ.get("QWEN4_THOR_SHARDED_VERIFY", "0") == "1":
    import importlib.abc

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
    import importlib.abc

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
        import ctypes, functools, torch
        cls = getattr(mod, "RMSNorm", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        so_path = os.path.join(_OVERLAY_DIR, "gdn_norm_sm110.so")
        if cls is None or not os.path.exists(so_path) or getattr(cls.forward_cuda, "_gdn_sm110", False):
            return
        lib = ctypes.CDLL(so_path)
        lib.gdn_rms_norm_gated_d128_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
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
                        torch.cuda.current_stream(x.device).cuda_stream
                    )
                    if rc == 0:
                        return out
                elif z.dim() == 3 and z.shape[-1] == 128 and z.stride(-1) == 1 and z.shape[0] * z.shape[1] == total_groups:
                    out = torch.empty_like(x)
                    rc = lib.gdn_rms_norm_gated_d128_launch(
                        x.data_ptr(), z.data_ptr(), self.weight.data_ptr(), out.data_ptr(),
                        total_groups, int(z.shape[1]), int(z.stride(0)), int(z.stride(1)), float(self.eps), is_sig, 1,
                        torch.cuda.current_stream(x.device).cuda_stream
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
    import importlib.abc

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
        import ctypes, functools, torch
        orig_impl = getattr(mod, "fused_experts_impl", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        tc_so = os.path.join(_OVERLAY_DIR, "bf16_moe_tc_sm110.so")
        if orig_impl is None or not os.path.exists(tc_so) or getattr(orig_impl, "_bf16_moe_sm110", False):
            return
        lib = ctypes.CDLL(tc_so)
        lib.bf16_moe_tc_dedup_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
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
                    M, rsf, is_inter, ids64, st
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
    import importlib.abc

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
        import ctypes, functools, torch
        cls = getattr(mod, "Qwen2MoeSparseMoeBlock", None)
        _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
        so_path = os.path.join(_OVERLAY_DIR, "bf16_shared_expert_sm110.so")
        if cls is None or not os.path.exists(so_path) or getattr(cls._forward_shared_experts, "_shared_sm110", False):
            return
        lib = ctypes.CDLL(so_path)
        lib.bf16_shared_expert_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p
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
                                wg_ptr, out.data_ptr(), inter.data_ptr(), gs.data_ptr(), M, st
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
    import importlib.abc

    _DENSE_LIB = [None]
    def _get_dense_lib():
        if _DENSE_LIB[0] is None:
            import ctypes
            _OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-bf16/overlay")
            so_path = os.path.join(_OVERLAY_DIR, "bf16_dense_tc_sm110.so")
            if os.path.exists(so_path):
                lib = ctypes.CDLL(so_path)
                lib.bf16_gemm_k2048_tc_out_launch.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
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
                    torch.cuda.current_stream(x.device).cuda_stream
                )
                if rc == 0:
                    return dst
        return None

    def _patch_dense_tc_unquant(mod):
        import functools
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
        import functools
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
        import functools, torch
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
    import importlib.abc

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
        import functools, torch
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
        import functools, torch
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
        import functools, torch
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
    import importlib.abc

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
        import functools, torch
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
                logits = _try_dense_tc(hs.contiguous(), w, None, min_n=65536, max_n=262144, out=None, out_fp32=False)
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
    import importlib.abc

    def _build_balanced_hot_lm_head(lm_head, hot_path):
        import json, torch, torch.distributed as dist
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
        import functools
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
        import functools, torch
        orig_fn = getattr(mod, "candidate_topk", None)
        if orig_fn is None or getattr(orig_fn, "_q4_hot_patched", False):
            return
        radix_topk = getattr(mod, "radix_topk")
        fused_ag = getattr(mod, "_fused_candidate_all_gather")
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
