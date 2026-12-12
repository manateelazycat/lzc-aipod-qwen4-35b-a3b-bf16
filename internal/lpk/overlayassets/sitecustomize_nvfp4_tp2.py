"""TP=2 RoCE TMR + Sharded Verify/Draft + TP-sharded Uncensored LoRA overlay + W8A8-FP8/Think/Content guards for Qwen4-35B-A3B NVFP4 on Thor SM110."""
import ctypes
import functools
import importlib.abc
import importlib.util
import os
import sys

_OVERLAY_DIR = os.environ.get("QWEN4_BF16_OVERLAY_DIR", "/opt/qwen4-tp2/overlay")
if _OVERLAY_DIR not in sys.path:
    sys.path.insert(0, _OVERLAY_DIR)


def _allow_pyspy_attach() -> None:
    if os.environ.get("QWEN4_THOR_ALLOW_PYSPY", "1").strip().lower() in ("", "0", "off", "false", "no"):
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)
    except Exception:
        pass


def _harden_k31_dflash_env() -> None:
    if os.environ.get("QWEN4_THOR_ALLOW_K31_DFLASH_OPT", "0").strip().lower() not in ("", "0", "off", "false", "no"):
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


def _patch_qsa_backend_int32(mod) -> None:
    orig_resolve = getattr(mod, "_resolve_flash_attn_varlen_func", None)
    if orig_resolve is None or getattr(orig_resolve, "_qsa_int32_patched", False):
        return

    @functools.wraps(orig_resolve)
    def _wrapped_resolve(*args, **kwargs):
        fa = orig_resolve(*args, **kwargs)
        if fa is None or getattr(fa, "_qsa_int32_wrapped", False):
            return fa
        import torch

        @functools.wraps(fa)
        def _wrapped_fa(*fa_args, **fa_kwargs):
            cq = fa_kwargs.get("cu_seqlens_q")
            if cq is not None and getattr(cq, "dtype", None) != torch.int32:
                fa_kwargs["cu_seqlens_q"] = cq.to(torch.int32)
            ck = fa_kwargs.get("cu_seqlens_k")
            if ck is not None and getattr(ck, "dtype", None) != torch.int32:
                fa_kwargs["cu_seqlens_k"] = ck.to(torch.int32)
            return fa(*fa_args, **fa_kwargs)

        _wrapped_fa._qsa_int32_wrapped = True
        return _wrapped_fa

    _wrapped_resolve._qsa_int32_patched = True
    mod._resolve_flash_attn_varlen_func = _wrapped_resolve


if "sglang.srt.layers.attention.qwen_sparse_attn_backend" in sys.modules:
    _patch_qsa_backend_int32(sys.modules["sglang.srt.layers.attention.qwen_sparse_attn_backend"])
else:
    class _QsaInt32Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.layers.attention.qwen_sparse_attn_backend":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_qsa_backend_int32(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _QsaInt32Finder())

_BASE_SC = "/opt/sglang/lib/python3.12/site-packages/sitecustomize.py"
if os.path.exists(_BASE_SC):
    _spec = importlib.util.spec_from_file_location("_base_sitecustomize", _BASE_SC)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)


def _patch_nvfp4_lmhead_lora_tp(nvfp4_mod):
    orig_fn = getattr(nvfp4_mod, "_maybe_merge_lmhead_lora", None)
    if orig_fn is None or getattr(orig_fn, "_tp2_patched", False):
        return

    @functools.wraps(orig_fn)
    def _maybe_merge_lmhead_lora_tp(lm_head) -> bool:
        lora_path = os.environ.get("QWEN4_THOR_LMHEAD_LORA_PATH", "").strip()
        if not lora_path or not hasattr(lm_head, "weight"):
            return False
        if not os.path.exists(lora_path):
            nvfp4_mod._log(f"WARNING: QWEN4_THOR_LMHEAD_LORA_PATH not found: {lora_path}")
            return False

        tp_size = int(getattr(lm_head, "tp_size", 1) or 1)
        if tp_size <= 1 or not hasattr(lm_head, "shard_indices"):
            return orig_fn(lm_head)

        import torch
        from safetensors import safe_open

        scale = nvfp4_mod._float_env("QWEN4_THOR_LMHEAD_LORA_SCALE", 1.0)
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

        org_start = int(lm_head.shard_indices.org_vocab_start_index)
        num_org = int(lm_head.shard_indices.num_org_elements)
        if org_start < 0 or num_org <= 0 or org_start + num_org > int(lora_b_cpu.shape[0]) or num_org > int(w.shape[0]):
            raise ValueError(
                f"lm_head TP={tp_size} LoRA shard bounds invalid: "
                f"w={tuple(w.shape)}, B={tuple(lora_b_cpu.shape)}, start={org_start}, num_org={num_org}"
            )
        lora_b = lora_b_cpu[org_start : org_start + num_org].to(device=dev, dtype=torch.float32)
        if int(lora_a.shape[1]) != int(w.shape[1]) or int(lora_b.shape[1]) != int(lora_a.shape[0]):
            raise ValueError(
                f"lm_head TP={tp_size} LoRA shape mismatch: "
                f"w={tuple(w.shape)}, A={tuple(lora_a.shape)}, B_shard={tuple(lora_b.shape)}"
            )
        delta = torch.matmul(lora_b, lora_a)
        if scale != 1.0:
            delta.mul_(scale)
        merged = (w[:num_org].float() + delta).to(w.dtype)
        w[:num_org].copy_(merged)
        nvfp4_mod._log(
            f"merged TP={tp_size} sharded lm_head LoRA {lora_path} "
            f"(rows=[{org_start}:{org_start + num_org}], rank={lora_a.shape[0]}, scale={scale}, 0.00ms runtime overhead)"
        )
        return True

    _maybe_merge_lmhead_lora_tp._tp2_patched = True
    nvfp4_mod._maybe_merge_lmhead_lora = _maybe_merge_lmhead_lora_tp


if "nvfp4_dense" in sys.modules:
    _patch_nvfp4_lmhead_lora_tp(sys.modules["nvfp4_dense"])
else:
    class _Nvfp4LoraTpFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "nvfp4_dense":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_nvfp4_lmhead_lora_tp(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _Nvfp4LoraTpFinder())


if os.environ.get("QWEN4_TMR_ROCE_AR", "1") == "1":
    class _TmrArFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.distributed.parallel_state":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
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
        max_bytes = int(os.environ.get("QWEN4_TMR_ROCE_AR_MAX_BYTES", "67108864"))
        ag_slot_bytes = int(os.environ.get("QWEN4_TMR_SLOT_BYTES", "8388608"))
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
                ag_limit = min(max_bytes, ag_slot_bytes)
                if 0 < nbytes <= ag_limit and (nbytes & 3) == 0 and output.numel() * output.element_size() == 2 * nbytes:
                    import tmr_ar

                    st = tmr_ar.get_or_init(self.device_group)
                    if st is not None and st.rank == self.rank_in_group and nbytes <= st.slot_bytes:
                        st.all_gather_into_tensor(output, input_)
                        return
            return orig_ag(self, output, input_)

        _tmr_all_reduce._tmr_roce_patched = True
        cls.all_reduce = _tmr_all_reduce
        cls._all_gather_into_tensor = _tmr_all_gather_into_tensor
        sys.stderr.write(
            f"[qwen4_tmr_ar pid={os.getpid()}] armed RoCEnante-TMR BF16 AllReduce + AllGather (max_bytes={max_bytes}, ag={enable_ag}, ag_slot_bytes={ag_slot_bytes})\n"
        )
        sys.stderr.flush()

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
            for finder in sys.meta_path[idx + 1 :]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec, _fn=fullname):
                        _orig(m)
                        self._targets.discard(_fn)
                        if _fn == "sglang.srt.layers.logits_processor":
                            m._runtime_optimized_vocab_shards_enabled = lambda: True
                            sys.stderr.write(
                                f"[qwen4_sharded_verify pid={os.getpid()}] enabled _runtime_optimized_vocab_shards_enabled\n"
                            )
                        elif _fn == "sglang.srt.speculative.eagle_worker_common":
                            cur = getattr(m, "_SHARDED_VERIFY_TARGET_MODEL_CLASSES", frozenset())
                            m._SHARDED_VERIFY_TARGET_MODEL_CLASSES = frozenset(
                                set(cur)
                                | {
                                    "Qwen4ExpForConditionalGeneration",
                                    "Qwen4MoeForConditionalGeneration",
                                }
                            )
                            sys.stderr.write(
                                f"[qwen4_sharded_verify pid={os.getpid()}] registered Qwen4 in _SHARDED_VERIFY_TARGET_MODEL_CLASSES\n"
                            )
                        sys.stderr.flush()

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _ShardedVerifyFinder())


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
            for finder in sys.meta_path[idx + 1 :]:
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
        sys.stderr.write(
            f"[qwen4_sharded_draft pid={os.getpid()}] armed LogitsProcessor._get_logits sharded exact argmax (64B TMR AllGather)\n"
        )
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
                    return None, ones[: idx.shape[0]], idx
            return orig_ext(self, runner=runner, batch=batch, stock=stock, active=active)

        _ext_wrap._sharded_draft_patched = True
        cls.extend_tokens = _ext_wrap
        sys.stderr.write(f"[qwen4_sharded_draft pid={os.getpid()}] armed EagleDraftRuntime.extend_tokens\n")
        sys.stderr.flush()

    sys.meta_path.insert(0, _ShardedDraftFinder())


def _patch_dflash_worker_tp2(mod):
    import torch

    if os.environ.get("QWEN4_THOR_DUAL_VERIFY", "0") == "1":
        worker_cls = getattr(mod, "DFlashWorkerV2", None)
        orig_fwd = getattr(worker_cls, "forward_batch_generation", None) if worker_cls is not None else None
        if (
            orig_fwd is not None
            and getattr(orig_fwd, "_thor_dual_verify", False)
            and not getattr(orig_fwd, "_tp2_dual_sync_patched", False)
        ):
            high_bs = int(os.environ.get("QWEN4_THOR_DUAL_VERIFY_HIGH_BS", "6") or "6")
            low_down = float(os.environ.get("QWEN4_THOR_DUAL_VERIFY_TP2_LOW_DOWN", "2.2") or "2.2")
            low_up = float(os.environ.get("QWEN4_THOR_DUAL_VERIFY_TP2_LOW_UP", "2.5") or "2.5")

            @functools.wraps(orig_fwd)
            def _fwd_tp2_dual_sync(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
                if getattr(self, "_thor_dual_has_prev", False):
                    ev = getattr(self, "_thor_dual_stats_ev", None)
                    if ev is not None:
                        ev.synchronize()
                if batch is not None:
                    bs_attr = getattr(batch, "batch_size", None)
                    cur_bs = int(
                        bs_attr()
                        if callable(bs_attr)
                        else (bs_attr if bs_attr is not None else len(getattr(batch, "reqs", ())))
                    )
                    if high_bs > 0 and cur_bs >= high_bs:
                        self._thor_force_w8 = False
                    elif cur_bs > 0:
                        ema = float(getattr(self, "_thor_dual_ema", 3.6))
                        prev_w = int(getattr(self, "_thor_dual_prev_w", 8))
                        if getattr(self, "_thor_dual_has_prev", False):
                            stats_cpu = getattr(self, "_thor_dual_stats_cpu", None)
                            if stats_cpu is not None:
                                prev_bs = max(int(getattr(self, "_thor_dual_prev_bs", 1)), 1)
                                prev_mean = int(stats_cpu[0]) / prev_bs
                                ema = 0.7 * ema + 0.3 * prev_mean
                                if (
                                    prev_w == 4
                                    and int(stats_cpu[1]) >= 4
                                    and prev_mean >= 3.7
                                    and int(getattr(self, "_thor_dual_cap_hits", 0)) + 1 >= 3
                                ):
                                    ema = 3.6
                        low_thresh = low_up if prev_w == 4 else low_down
                        self._thor_force_w8 = ema >= low_thresh
                force_lp_w8 = bool(batch is not None and getattr(batch, "return_logprob", False))
                prev_lp_w8 = getattr(self, "_thor_force_w8", False)
                if force_lp_w8:
                    self._thor_force_w8 = True
                try:
                    res = orig_fwd(
                        self,
                        batch,
                        on_publish=on_publish,
                        grammar_barrier=grammar_barrier,
                        pp_proxy_tensors=pp_proxy_tensors,
                    )
                finally:
                    if force_lp_w8:
                        self._thor_force_w8 = prev_lp_w8
                if getattr(self, "_thor_dual_has_prev", False):
                    ev = getattr(self, "_thor_dual_stats_ev", None)
                    if ev is None:
                        ev = torch.cuda.Event()
                        self._thor_dual_stats_ev = ev
                    ev.record(torch.cuda.current_stream(self.device))
                return res

            _fwd_tp2_dual_sync._thor_dual_verify = True
            _fwd_tp2_dual_sync._tp2_dual_sync_patched = True
            worker_cls.forward_batch_generation = _fwd_tp2_dual_sync
            sys.stderr.write(
                f"[qwen4_tp2_dual_verify pid={os.getpid()}] armed CUDA event sync for DFlashWorkerV2 Dual-Width W=4/8 "
                f"(high_bs={high_bs}, low_down={low_down}, low_up={low_up})\n"
            )
            sys.stderr.flush()

    if os.environ.get("QWEN4_THOR_SHARDED_DRAFT", "0") == "1":
        sampler_cls = getattr(mod, "_DflashDraftSampler", None)
        if sampler_cls is not None and not getattr(sampler_cls.__call__, "_tp2_packed_ag_patched", False):
            orig_init = sampler_cls.__init__
            orig_call = sampler_cls.__call__

            @functools.wraps(orig_init)
            def _init_packed(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                if getattr(self, "tp_size", 1) == 2 and hasattr(self, "out"):
                    max_tokens = int(self.out.shape[0])
                    dev = self.out.device
                    self._tp2_packed = torch.empty((max_tokens, 2), dtype=torch.int32, device=dev)
                    self._tp2_gathered = torch.empty((2, max_tokens, 2), dtype=torch.int32, device=dev)

            @functools.wraps(orig_call)
            def _call_packed(self, hidden_states, input_ids=None):
                if getattr(self, "tp_size", 1) != 2 or not hasattr(self, "_tp2_packed"):
                    return orig_call(self, hidden_states, input_ids=input_ids)
                bs = hidden_states.shape[0] // self.block_size
                hs = hidden_states.view(bs, self.block_size, -1)[:, 1:, :].reshape(-1, hidden_states.shape[-1])
                if hs.dtype != self.weight.dtype:
                    hs = hs.to(self.weight.dtype)
                n = hs.shape[0]
                logits = torch.matmul(hs, self.weight[: self.num_org].T)
                local_max = self.local_max[:n]
                local_arg = self.local_arg[:n]
                torch.max(logits, dim=-1, out=(local_max, local_arg))
                if self.org_vocab_start:
                    local_arg.add_(self.org_vocab_start)
                packed = self._tp2_packed[:n]
                packed[:, 0].copy_(local_max.to(torch.float32).view(torch.int32))
                packed[:, 1].copy_(local_arg.to(torch.int32))
                gathered = self._tp2_gathered[:, :n, :].reshape(2 * n, 2)
                self.tp_group.all_gather_into_tensor(gathered, packed)
                g = gathered.view(2, n, 2)
                v0 = g[0, :, 0].view(torch.float32)
                v1 = g[1, :, 0].view(torch.float32)
                i0 = g[0, :, 1]
                i1 = g[1, :, 1]
                self.out[:n].copy_(torch.where(v0 >= v1, i0, i1).to(torch.int64))

            _call_packed._tp2_packed_ag_patched = True
            sampler_cls.__init__ = _init_packed
            sampler_cls.__call__ = _call_packed
            sys.stderr.write(
                f"[qwen4_sharded_draft pid={os.getpid()}] armed _DflashDraftSampler single 8B/tok packed AllGather\n"
            )
            sys.stderr.flush()


if "sglang.srt.speculative.dflash_worker_v2" in sys.modules:
    _patch_dflash_worker_tp2(sys.modules["sglang.srt.speculative.dflash_worker_v2"])
elif os.environ.get("QWEN4_THOR_DUAL_VERIFY", "0") == "1" or os.environ.get("QWEN4_THOR_SHARDED_DRAFT", "0") == "1":
    class _DflashWorkerTp2Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._done = False

        def find_spec(self, fullname, path, target=None):
            if self._done or fullname != "sglang.srt.speculative.dflash_worker_v2":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
                sp = finder.find_spec(fullname, path, target)
                if sp is not None and sp.loader is not None:
                    orig_exec = sp.loader.exec_module

                    def _exec(m, _orig=orig_exec):
                        _orig(m)
                        self._done = True
                        _patch_dflash_worker_tp2(m)

                    sp.loader.exec_module = _exec
                    return sp
            return None

    sys.meta_path.insert(0, _DflashWorkerTp2Finder())


try:
    import qwen4_think_guard

    qwen4_think_guard.arm_hooks()
except Exception as exc:
    sys.stderr.write(f"[qwen4_tp2 pid={os.getpid()}] WARNING: failed to arm qwen4_think_guard: {exc}\n")
    sys.stderr.flush()
