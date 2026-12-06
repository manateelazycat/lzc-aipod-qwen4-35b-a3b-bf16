"""Lossless Adaptive Dual-Width Target Verify (W=4 vs W=8) for Qwen4-35B-A3B + DFlash2 on Thor SM110.

Draft forward always produces 8-token DFlash blocks cleanly, while Target Verify captures
both W=8 (attention_variant=None) and W=4 (attention_variant="thor_w4") CUDA graphs and
dynamically selects W=4 when running acceptance is low (casual chat / prose) and W=8 when
acceptance is high (code / structured generation), using a sync-free 1-step-delayed pinned
CPU metric buffer.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys

_ACTIVE_WORKER = None


def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")


def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_thor_dual_verify pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _short_width() -> int:
    try:
        v = int(os.environ.get("QWEN4_THOR_DUAL_VERIFY_SHORT", "4"))
        return v if v in (4,) else 4
    except ValueError:
        return 4


def _is_target_verify_w4(forward_batch, runner) -> bool:
    if not getattr(runner, "_thor_dual_w4_captured", False):
        return False
    spec_info = getattr(forward_batch, "spec_info", None)
    return spec_info is not None and int(getattr(spec_info, "draft_token_num", 8) or 8) == _short_width()


def patch_decode_cuda_graph_runner(mod) -> None:
    if not _on("QWEN4_THOR_DUAL_VERIFY", "1"):
        return
    cls = getattr(mod, "DecodeCudaGraphRunner", None)
    if cls is None or getattr(cls._capture_one_stream, "_thor_dual_verify", False):
        return

    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        _set_capture_attention_variant,
        get_parallel,
    )

    short_w = _short_width()
    orig_capture_one_stream = cls._capture_one_stream
    orig_resolve_attn = cls._resolve_attention_variant
    orig_attn_varies = cls._attention_varies_at
    orig_glue_key = cls._glue_key
    orig_can_run = cls.can_run_graph
    orig_load_batch = cls.load_batch
    orig_execute = cls.execute

    @contextlib.contextmanager
    def _width_scope(self, width: int):
        prev = self.captured_req_width
        self.captured_req_width = width
        try:
            yield
        finally:
            self.captured_req_width = prev

    @functools.wraps(orig_capture_one_stream)
    def _capture_one_stream(self):
        orig_capture_one_stream(self)
        if (
            self.model_runner.is_draft_worker
            or not self.capture_forward_mode.is_target_verify()
            or self.captured_req_width != 8
            or self.ragged_verify_mode
        ):
            return

        lora_variants = ("lora", "nolora") if self.record_nolora_graph else (None,)
        self._thor_dual_w4_captured = False
        _log(f"capturing secondary target-verify CUDA graphs for W={short_w} across bs={list(self.capture_bs)}")
        self.buffers.seq_lens.fill_(self.seq_len_fill_value)
        self.buffers.seq_lens_cpu.fill_(self.seq_len_fill_value)
        with _width_scope(self, short_w):
            attention_variant = f"thor_w{short_w}"
            _set_capture_attention_variant(attention_variant)
            try:
                for bs in reversed(self.capture_bs):
                    for variant_label in lora_variants:
                        with mod.capture_lora_variant(variant_label):
                            for logits_variant in self.logits_graph_variants:
                                self._set_profile_trace_tag(
                                    bs, variant_label, attention_variant, logits_variant
                                )
                                with (
                                    mod.capture_logits_variant(logits_variant),
                                    self.backend.prepare_capture_forward(
                                        self.model_runner.model,
                                        enable_compile=bs in self.compile_bs,
                                        num_tokens=bs * short_w,
                                        tp_group=get_parallel().tp_group,
                                    ) as forward,
                                ):
                                    self.capture_one_shape(
                                        bs, forward, variant_label, attention_variant
                                    )
            finally:
                _set_capture_attention_variant(None)
        self._thor_dual_w4_captured = True
        _log(f"captured target-verify W={short_w} CUDA graphs successfully")

    @functools.wraps(orig_attn_varies)
    def _attention_varies_at(self, bs: int) -> bool:
        if getattr(self, "_thor_dual_w4_captured", False):
            return True
        return orig_attn_varies(self, bs)

    @functools.wraps(orig_resolve_attn)
    def _resolve_attention_variant(self, forward_batch, capture_batch_size: int):
        if _is_target_verify_w4(forward_batch, self):
            return f"thor_w{short_w}"
        if self.attention_graph_variants is None:
            return None
        return orig_resolve_attn(self, forward_batch, capture_batch_size)

    @functools.wraps(orig_glue_key)
    def _glue_key(self, bs: int, actual_mode: str, attention_variant):
        key = orig_glue_key(self, bs, actual_mode, attention_variant)
        if attention_variant == f"thor_w{short_w}" and attention_variant not in key:
            return key + (attention_variant,)
        return key

    @functools.wraps(orig_can_run)
    def can_run_graph(self, forward_batch):
        if _is_target_verify_w4(forward_batch, self):
            with _width_scope(self, short_w):
                return orig_can_run(self, forward_batch)
        return orig_can_run(self, forward_batch)

    @functools.wraps(orig_load_batch)
    def load_batch(self, forward_batch, pp_proxy_tensors=None):
        if _is_target_verify_w4(forward_batch, self):
            with _width_scope(self, short_w):
                return orig_load_batch(self, forward_batch, pp_proxy_tensors)
        return orig_load_batch(self, forward_batch, pp_proxy_tensors)

    @functools.wraps(orig_execute)
    def execute(self, forward_batch, pp_proxy_tensors=None):
        if _is_target_verify_w4(forward_batch, self):
            with _width_scope(self, short_w):
                return orig_execute(self, forward_batch, pp_proxy_tensors)
        return orig_execute(self, forward_batch, pp_proxy_tensors)

    _capture_one_stream._thor_dual_verify = True
    cls._capture_one_stream = _capture_one_stream
    cls._attention_varies_at = _attention_varies_at
    cls._resolve_attention_variant = _resolve_attention_variant
    cls._glue_key = _glue_key
    cls.can_run_graph = can_run_graph
    cls.load_batch = load_batch
    cls.execute = execute
    _log("patched DecodeCudaGraphRunner for Dual-Width Target Verify (W=4/8)")


def patch_qsa_backend(mod) -> None:
    if not _on("QWEN4_THOR_DUAL_VERIFY", "1"):
        return
    cls = getattr(mod, "QwenSparseAttnBackend", None)
    if cls is None or getattr(cls._capture_cuda_graph_metadata, "_thor_dual_verify", False):
        return

    orig_cap = cls._capture_cuda_graph_metadata
    orig_rep = cls._replay_cuda_graph_metadata

    @functools.wraps(orig_cap)
    def _capture_cuda_graph_metadata(
        self, *, bs, num_tokens, req_pool_indices, seq_lens, forward_mode, spec_info
    ):
        orig_cap(
            self,
            bs=bs,
            num_tokens=num_tokens,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=forward_mode,
            spec_info=spec_info,
        )
        if forward_mode.is_target_verify() and spec_info is not None:
            width = int(getattr(spec_info, "draft_token_num", 8) or 8)
            md = self._cuda_graph_metadata.get((forward_mode, bs))
            if md is not None:
                self._cuda_graph_metadata[(forward_mode, bs, width)] = md

    @functools.wraps(orig_rep)
    def _replay_cuda_graph_metadata(
        self, *, bs, req_pool_indices, seq_lens, forward_mode, spec_info, seq_lens_cpu, num_padding=0
    ):
        if forward_mode.is_target_verify() and spec_info is not None:
            width = int(getattr(spec_info, "draft_token_num", 8) or 8)
            typed_md = self._cuda_graph_metadata.get((forward_mode, bs, width))
            if typed_md is not None:
                prev_md = self._cuda_graph_metadata.get((forward_mode, bs))
                self._cuda_graph_metadata[(forward_mode, bs)] = typed_md
                try:
                    return orig_rep(
                        self,
                        bs=bs,
                        req_pool_indices=req_pool_indices,
                        seq_lens=seq_lens,
                        forward_mode=forward_mode,
                        spec_info=spec_info,
                        seq_lens_cpu=seq_lens_cpu,
                        num_padding=num_padding,
                    )
                finally:
                    if prev_md is not None:
                        self._cuda_graph_metadata[(forward_mode, bs)] = prev_md
        return orig_rep(
            self,
            bs=bs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=forward_mode,
            spec_info=spec_info,
            seq_lens_cpu=seq_lens_cpu,
            num_padding=num_padding,
        )

    _capture_cuda_graph_metadata._thor_dual_verify = True
    cls._capture_cuda_graph_metadata = _capture_cuda_graph_metadata
    cls._replay_cuda_graph_metadata = _replay_cuda_graph_metadata
    _log("patched QwenSparseAttnBackend CUDA graph metadata keying by (mode, bs, width)")


def patch_hybrid_linear_attn(mod) -> None:
    if not _on("QWEN4_THOR_DUAL_VERIFY", "1"):
        return
    base_cls = getattr(mod, "MambaAttnBackendBase", None)
    m2_cls = getattr(mod, "Mamba2AttnBackend", None)
    if base_cls is None or m2_cls is None or getattr(base_cls.init_cuda_graph_state, "_thor_dual_verify", False):
        return

    import torch

    short_w = _short_width()
    orig_init_cg = base_cls.init_cuda_graph_state
    orig_init_out = m2_cls.init_forward_metadata_out_graph

    @functools.wraps(orig_init_cg)
    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        orig_init_cg(self, max_bs, max_num_tokens)
        self.cached_cuda_graph_verify_query_start_loc_w4 = torch.arange(
            0,
            max_bs * short_w + 1,
            step=short_w,
            dtype=torch.int32,
            device=self.device,
        )

    @functools.wraps(orig_init_out)
    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        spec_info = getattr(forward_batch, "spec_info", None)
        if (
            forward_batch.forward_mode.is_target_verify()
            and spec_info is not None
            and int(getattr(spec_info, "draft_token_num", 8) or 8) == short_w
            and hasattr(self, "cached_cuda_graph_verify_query_start_loc_w4")
        ):
            orig_qsl = self.cached_cuda_graph_verify_query_start_loc
            self.cached_cuda_graph_verify_query_start_loc = self.cached_cuda_graph_verify_query_start_loc_w4
            try:
                return orig_init_out(self, forward_batch, in_capture=in_capture)
            finally:
                self.cached_cuda_graph_verify_query_start_loc = orig_qsl
        return orig_init_out(self, forward_batch, in_capture=in_capture)

    init_cuda_graph_state._thor_dual_verify = True
    base_cls.init_cuda_graph_state = init_cuda_graph_state
    m2_cls.init_forward_metadata_out_graph = init_forward_metadata_out_graph
    _log(f"patched MambaAttnBackendBase/Mamba2AttnBackend query_start_loc for Dual-Width W={short_w}/8")


def patch_dflash_worker_dual_verify(mod) -> None:
    if not _on("QWEN4_THOR_DUAL_VERIFY", "1"):
        return
    cls = getattr(mod, "DFlashWorkerV2", None)
    if cls is None or getattr(cls.forward_batch_generation, "_thor_dual_verify", False):
        return

    import torch
    from sglang.srt.speculative import target_verify as tv_mod

    short_w = _short_width()
    try:
        high_bs = int(os.environ.get("QWEN4_THOR_DUAL_VERIFY_HIGH_BS", "6"))
    except ValueError:
        high_bs = 6
    try:
        high_down = float(os.environ.get("QWEN4_THOR_DUAL_VERIFY_HIGH_BS_DOWN", "4.2"))
    except ValueError:
        high_down = 4.2
    try:
        high_up = float(os.environ.get("QWEN4_THOR_DUAL_VERIFY_HIGH_BS_UP", "4.6"))
    except ValueError:
        high_up = 4.6
    orig_init = cls.__init__
    orig_note_non_decode = cls._note_non_decode_step
    orig_selector_accept = cls._selector_sampling_accept
    orig_accept_block = cls._accept_block
    orig_append_decode = cls._append_target_hidden_decode
    orig_forward = cls.forward_batch_generation
    orig_prepare_verify = mod.DFlashVerifyInput.prepare_for_verify
    orig_adjust_logits = mod.adjust_verify_logits

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._thor_dual_stats_cpu = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self._thor_dual_ema = 3.6
        self._thor_dual_prev_w = int(self.block_size)
        self._thor_dual_prev_bs = 0
        self._thor_dual_has_prev = False
        self._thor_dual_cap_hits = 0
        self._thor_in_w4_verify = False
        self._thor_w4_active = False

    @functools.wraps(orig_note_non_decode)
    def _note_non_decode_step(self):
        orig_note_non_decode(self)
        self._thor_dual_has_prev = False
        self._thor_dual_prev_w = int(self.block_size)
        self._thor_dual_ema = 3.6
        self._thor_dual_cap_hits = 0

    @functools.wraps(orig_selector_accept)
    def _selector_sampling_accept(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        cutoff_verify_lens=None,
    ):
        bs, block = candidates.shape
        gamma = block - 1
        vocab = int(next_token_logits.shape[-1])
        if candidate_ids.shape[1] > gamma:
            candidate_ids = candidate_ids[:, :gamma]
            q_rows = q_rows[:, :gamma]
        max_gamma = max(gamma, int(getattr(self, "_thor_full_block_size", self.block_size)) - 1)
        buffer = self._draft_probs_buf
        if buffer is None or buffer.shape[0] < bs or buffer.shape[1] < max_gamma or buffer.shape[2] != vocab:
            cap = bs if buffer is None else max(bs, buffer.shape[0] * 2)
            buffer = torch.zeros((cap, max_gamma, vocab), dtype=torch.float32, device=candidates.device)
            self._draft_probs_buf = buffer
        draft_probs = buffer[:bs, :gamma]
        try:
            draft_probs.scatter_(-1, candidate_ids, q_rows.float())
            accept_len, bonus, cap_trim_lens = mod.accept_sampling(
                candidates=candidates,
                target_logits=next_token_logits,
                draft_probs=draft_probs,
                sampling_info=sampling_info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=block,
                cutoff_verify_lens=cutoff_verify_lens,
                block_verification=self._block_verification,
            )
        finally:
            draft_probs.scatter_(-1, candidate_ids, 0.0)
        return accept_len.to(torch.int32), bonus.to(torch.int64), cap_trim_lens

    @functools.wraps(orig_prepare_verify)
    def prepare_for_verify_hook(verify_self, batch, target_worker, **kwargs):
        w = _ACTIVE_WORKER
        if (
            w is not None
            and getattr(w, "_thor_in_w4_verify", False)
            and int(verify_self.draft_token_num) == 8
            and verify_self.draft_token is not None
            and verify_self.draft_token.numel() > 0
        ):
            bs = verify_self.draft_token.numel() // 8
            verify_self.draft_token = verify_self.draft_token.view(bs, 8)[:, :short_w].reshape(-1).contiguous()
            verify_self.positions = verify_self.positions.view(bs, 8)[:, :short_w].reshape(-1).contiguous()
            verify_self.draft_token_num = short_w
            verify_self.num_tokens_per_req = short_w
            verify_self.num_tokens_for_logprob_per_req = short_w
            verify_self.iteration_ids = None
            verify_self.iteration_cols = None
            orig_ocl = batch.out_cache_loc
            batch.out_cache_loc = orig_ocl.view(bs, 8)[:, :short_w].reshape(-1).contiguous()
            if batch.seq_lens_cpu is not None:
                batch.seq_lens_cpu = batch.seq_lens_cpu - (8 - short_w)
                batch.seq_lens_sum = int(batch.seq_lens_sum) - (8 - short_w) * bs
            try:
                res = orig_prepare_verify(verify_self, batch, target_worker, **kwargs)
            finally:
                batch.out_cache_loc = orig_ocl
            w._thor_w4_active = True
            w._thor_w4_saved_triton = w._use_triton_accept_bonus
            w._use_triton_accept_bonus = False
            w.block_size = short_w
            return res
        return orig_prepare_verify(verify_self, batch, target_worker, **kwargs)

    @functools.wraps(orig_adjust_logits)
    def adjust_verify_logits_hook(logits, *, sampling_info, grammar_mask, draft_tokens, **kwargs):
        w = _ACTIVE_WORKER
        if w is not None and getattr(w, "_thor_w4_active", False) and draft_tokens.shape[1] == 8:
            draft_tokens = draft_tokens[:, :short_w].contiguous()
        return orig_adjust_logits(
            logits,
            sampling_info=sampling_info,
            grammar_mask=grammar_mask,
            draft_tokens=draft_tokens,
            **kwargs,
        )

    @functools.wraps(orig_accept_block)
    def _accept_block(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
        target_predict=None,
        cutoff_verify_lens=None,
    ):
        if getattr(self, "_thor_w4_active", False) and candidates.shape[1] == 8:
            cand_w = candidates[:, :short_w].contiguous()
            accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens = orig_accept_block(
                self,
                candidates=cand_w,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
                cutoff_verify_lens=cutoff_verify_lens,
            )
            padded = torch.zeros((bs, 8), dtype=out_tokens.dtype, device=out_tokens.device)
            padded[:, :short_w].copy_(out_tokens)
            return accept_len, commit_lens, bonus, padded, new_seq_lens, cap_trim_lens
        return orig_accept_block(
            self,
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=bs,
            target_predict=target_predict,
            cutoff_verify_lens=cutoff_verify_lens,
        )

    @functools.wraps(orig_append_decode)
    def _append_target_hidden_decode(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        swa_cache_loc=None,
    ):
        if getattr(self, "_thor_w4_active", False) and cache_loc_2d.shape[1] == 8:
            bs = cache_loc_2d.shape[0]
            cache_loc_2d_s = cache_loc_2d[:, :short_w].contiguous()
            cache_loc_s = cache_loc_2d_s.reshape(-1)
            positions_s = positions.view(bs, 8)[:, :short_w].reshape(-1).contiguous()
            swa_s = (
                swa_cache_loc.view(bs, 8)[:, :short_w].reshape(-1).contiguous()
                if swa_cache_loc is not None
                else None
            )
            return orig_append_decode(
                self,
                target_hidden=target_hidden,
                cache_loc=cache_loc_s,
                positions=positions_s,
                cache_loc_2d=cache_loc_2d_s,
                commit_lens=commit_lens,
                swa_cache_loc=swa_s,
            )
        return orig_append_decode(
            self,
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            swa_cache_loc=swa_cache_loc,
        )

    @functools.wraps(orig_forward)
    def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
        global _ACTIVE_WORKER
        if (
            not self._hosts_draft
            or batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
        ):
            return orig_forward(
                self, batch, on_publish=on_publish, grammar_barrier=grammar_barrier, pp_proxy_tensors=pp_proxy_tensors
            )

        bs_attr = getattr(batch, "batch_size", None)
        cur_bs = int(bs_attr() if callable(bs_attr) else (bs_attr if bs_attr is not None else len(getattr(batch, "reqs", ()))))
        if self._thor_dual_has_prev:
            prev_sum = int(self._thor_dual_stats_cpu[0])
            prev_max = int(self._thor_dual_stats_cpu[1])
            prev_mean = prev_sum / max(self._thor_dual_prev_bs, 1)
            prev_high_bs = high_bs > 0 and self._thor_dual_prev_bs >= high_bs
            self._thor_dual_ema = 0.7 * self._thor_dual_ema + 0.3 * prev_mean
            if self._thor_dual_prev_w == short_w and prev_max >= short_w and prev_mean >= 3.7:
                self._thor_dual_cap_hits += 1
                if self._thor_dual_cap_hits >= 3:
                    self._thor_dual_ema = (high_up + 0.05) if prev_high_bs else 3.6
                    self._thor_dual_cap_hits = 0
            else:
                self._thor_dual_cap_hits = 0

        mr = self.target_worker.model_runner
        target_gr = getattr(mr, "decode_cuda_graph_runner", None) or getattr(mr, "graph_runner", None)
        can_w4 = (
            int(self.block_size) == 8
            and not getattr(batch, "has_grammar", False)
            and self._verify_planner is None
            and getattr(target_gr, "_thor_dual_w4_captured", False)
        )
        if high_bs > 0 and cur_bs >= high_bs:
            thresh = high_up if self._thor_dual_prev_w == short_w else high_down
        else:
            thresh = 3.45 if self._thor_dual_prev_w == short_w else 3.15
        active_w = short_w if (can_w4 and self._thor_dual_ema < thresh) else 8
        if active_w == short_w and not getattr(self, "_thor_dual_logged_w4", False):
            self._thor_dual_logged_w4 = True
            _log(f"engaged W={short_w} verify (ema={self._thor_dual_ema:.2f})")

        self._thor_full_block_size = 8
        self._thor_in_w4_verify = active_w == short_w
        self._thor_w4_active = False
        saved_triton = self._use_triton_accept_bonus
        _ACTIVE_WORKER = self
        try:
            res = orig_forward(
                self, batch, on_publish=on_publish, grammar_barrier=grammar_barrier, pp_proxy_tensors=pp_proxy_tensors
            )
        finally:
            self.block_size = 8
            self._use_triton_accept_bonus = saved_triton
            self._thor_in_w4_verify = False
            self._thor_w4_active = False
            _ACTIVE_WORKER = None

        if res is not None and res.accept_lens is not None and res.accept_lens.numel() > 0:
            res.speculative_num_draft_tokens = 8
            stats = torch.stack([res.accept_lens.sum(), res.accept_lens.max()]).to(torch.int32)
            self._thor_dual_stats_cpu.copy_(stats, non_blocking=True)
            self._thor_dual_prev_w = active_w
            self._thor_dual_prev_bs = int(res.accept_lens.numel())
            self._thor_dual_has_prev = True
        return res

    mod.DFlashVerifyInput.prepare_for_verify = prepare_for_verify_hook
    mod.adjust_verify_logits = adjust_verify_logits_hook
    tv_mod.adjust_verify_logits = adjust_verify_logits_hook
    cls.__init__ = __init__
    cls._note_non_decode_step = _note_non_decode_step
    cls._selector_sampling_accept = _selector_sampling_accept
    cls._accept_block = _accept_block
    cls._append_target_hidden_decode = _append_target_hidden_decode
    forward_batch_generation._thor_dual_verify = True
    cls.forward_batch_generation = forward_batch_generation
    _log(f"patched DFlashWorkerV2 adaptive Dual-Width Verify (W={short_w}/8, ema_thresh=3.3)")
