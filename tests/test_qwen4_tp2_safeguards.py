"""Unit tests for TP=2 qwen4_think_guard, sitecustomize_bf16_tp2, and sitecustomize_nvfp4_tp2."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types
import unittest
from types import SimpleNamespace

import numpy as np

OVERLAY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "internal", "lpk", "overlayassets"))
if OVERLAY_DIR not in sys.path:
    sys.path.insert(0, OVERLAY_DIR)

import qwen4_think_guard as tg  # noqa: E402


class TestSanitizeAssistantThinkMessages(unittest.TestCase):
    def test_closed_and_unclosed_think_stripped_from_assistant_only(self) -> None:
        msgs = [
            {"role": "system", "content": "Explain <think> tag semantics."},
            {"role": "user", "content": "Why did <think>loop</think> happen?"},
            {
                "role": "assistant",
                "content": "<think>\nstep 1\nWait check\n</think>\nFinal Answer 1",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "<think>truncated loop without close"},
                    {"type": "image_url", "image_url": {"url": "file://x.png"}},
                    {"type": "text", "text": "<think>ok</think>\nFinal Answer 2"},
                ],
            },
            {"role": "tool", "content": "<think>tool raw</think>"},
        ]

        changed = tg.sanitize_assistant_think_messages(msgs)
        self.assertEqual(changed, 2)
        self.assertEqual(msgs[0]["content"], "Explain <think> tag semantics.")
        self.assertEqual(msgs[1]["content"], "Why did <think>loop</think> happen?")
        self.assertEqual(msgs[2]["content"], "Final Answer 1")
        self.assertEqual(msgs[2]["reasoning_content"], "step 1\nWait check")
        self.assertEqual(msgs[3]["content"][0]["text"], "")
        self.assertEqual(msgs[3]["content"][2]["text"], "Final Answer 2")
        self.assertEqual(msgs[3]["reasoning_content"], "ok")
        self.assertEqual(msgs[4]["content"], "<think>tool raw</think>")


class TestSamplingAndBudget(unittest.TestCase):
    def test_thinking_mode_lifts_greedy_temp_without_touching_repetition_penalty(self) -> None:
        for t in (0.0, 0.1, 0.59):
            sp = {"temperature": t, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
            tg.adjust_chat_sampling_params(sp, thinking_on=True, reasoning_effort="low")
            self.assertEqual(sp["temperature"], 0.6)
            self.assertEqual(sp["top_p"], 0.90)
            self.assertEqual(sp["top_k"], 20)
            self.assertEqual(sp["repetition_penalty"], 1.0)
            self.assertTrue(sp["custom_params"]["__q4_think_on"])

    def test_non_thinking_mode_preserves_greedy_temp_zero(self) -> None:
        for effort in ("off", "none"):
            sp = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
            tg.adjust_chat_sampling_params(sp, thinking_on=False, reasoning_effort=effort)
            self.assertEqual(sp["temperature"], 0.0)
            self.assertFalse(sp["custom_params"]["__q4_think_on"])

    def test_adaptive_budget_cases(self) -> None:
        cases = [
            (256, "low", None, 128),
            (512, "low", None, 256),
            (1024, "low", None, 665),
            (4096, "low", None, 3072),
            (8192, "low", None, 6144),
            (None, "low", None, 16384),
            (8192, "low", 333, 333),
        ]
        for max_new, effort, explicit, want in cases:
            self.assertEqual(tg.compute_adaptive_think_budget(max_new, effort, explicit_budget=explicit), want)


class TestThinkAndContentLoopState(unittest.TestCase):
    def test_ngram32_enum20_and_zero_false_positives(self) -> None:
        st = tg.ThinkLoopState(think_active=True)
        prefix = [1000 + i for i in range(400)]
        phrase = [2000 + i for i in range(36)]
        seq = prefix + phrase * 5
        reason = None
        for step_end in range(8, len(seq) + 1, 8):
            reason = st.observe_tokens(seq[:step_end], budget=8192)
            if reason:
                break
        self.assertEqual(reason, "ngram32_loop")

        st_loop = tg.ThinkLoopState(think_active=True)
        seq_e = [100 + i for i in range(800)]
        for idx in range(2890, 2925):
            digits = [15 + int(ch) for ch in str(idx)]
            seq_e.extend([301, 302, *digits, *[310 + k for k in range(15)], 198])
        reason_e = None
        for step_end in range(800, len(seq_e) + 1, 8):
            reason_e = st_loop.observe_tokens(seq_e[:step_end], budget=8192)
            if reason_e:
                break
        self.assertEqual(reason_e, "enum20_loop")

    def test_post_think_handoff_and_workbuddy_permutation_loop(self) -> None:
        variants = [
            [109517, 100647, 97374, 98822, 113089, 104516, 101632, 1710],
            [109517, 100647, 97374, 98822, 104516, 101632, 113089, 1710],
            [109517, 100647, 97374, 98822, 113089, 101632, 1710],
            [109517, 100647, 97374, 100544, 98822, 104516, 101632, 1710],
        ]
        seq_enum = [tg.THINK_END_ID] + [3000 + i for i in range(40)]
        for idx in range(1, 220):
            digits = [15 + int(ch) for ch in str(idx)]
            seq_enum.extend([30100, *digits, 30101, *variants[idx % len(variants)], 198])
        st = tg.ThinkLoopState(think_active=True)
        reason = None
        for end in range(8, len(seq_enum) + 1, 8):
            chunk = seq_enum[:end]
            if not st.exited:
                st.observe_tokens(chunk, budget=8192)
            if st.exited:
                _, reason = st.observe_content_tokens(chunk, enable_doubt_guard=False)
                if reason is not None:
                    break
        self.assertEqual(reason, "content_enum_loop")
        self.assertLess(st.nonthink_tokens, 1400)

    def test_45_row_table_30_distinct_tools_and_k8s_yaml_exempt(self) -> None:
        st_tbl = tg.ThinkLoopState(think_active=False)
        seq_tbl = [91, 4100, 735, 4101, 735, 4102, 735, 4103, 91, 198, 91, 4277, 91, 198]
        for row in range(1, 46):
            d_row = [15 + int(ch) for ch in f"{row:02d}"]
            d_port = [15 + int(ch) for ch in str(8000 + row)]
            seq_tbl.extend([91, *d_row, 735, 5100 + (row % 9), 15 + (row % 10), 735, *d_port, 735, 5200 + (row % 2), 735, 5300 + (row % 5), 91, 198])
        self.assertIsNone(st_tbl.observe_content_tokens(seq_tbl, enable_doubt_guard=True)[1])

        st_tools = tg.ThinkLoopState(think_active=False)
        seq_tools = [500 + i for i in range(20)]
        for idx in range(30):
            seq_tools.extend([tg.TOOL_CALL_START_ID, 801, 802, 803, 15 + (idx // 10), 15 + (idx % 10), 804, 805, 806, tg.TOOL_CALL_END_ID, 198])
        self.assertIsNone(st_tools.observe_content_tokens(seq_tools, enable_doubt_guard=True)[1])

        st_k8s = tg.ThinkLoopState(think_active=False)
        shared = [6100 + i for i in range(90)]
        seq_k8s = [71093, 198]
        for idx in range(4):
            seq_k8s.extend([6500 + idx * 10 + k for k in range(15)])
            seq_k8s.extend(shared)
        seq_k8s.extend([71093, 198])
        self.assertIsNone(st_k8s.observe_content_tokens(seq_k8s, enable_doubt_guard=True)[1])

    def test_sharded_verify_target_predict_think_end_and_tool_call_guard(self) -> None:
        class _FakeFlat:
            def __init__(self, vals):
                self.vals = list(vals)

            def numel(self):
                return len(self.vals)

            def view(self, *shape):
                return self

            def __getitem__(self, idx):
                return SimpleNamespace(item=lambda v=self.vals[idx]: v)

            def __setitem__(self, idx, val):
                self.vals[idx] = int(val)

        class _FakeWorker:
            def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
                return "ok"

            def _accept_block(self, **kwargs):
                return "ok"

        fake_mod = types.SimpleNamespace(DFlashWorkerV2=_FakeWorker)
        fake_torch = types.ModuleType("torch")
        old_torch = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch
        try:
            tg._patch_dflash_worker_v2(fake_mod)
            worker = _FakeWorker()

            # 1) Thinking budget hit (max_new_tokens=160 -> budget=80) with target_predict != None injects THINK_END_ID at row and clears row+1 duplicate THINK_END_ID
            st = tg.ThinkLoopState(think_active=True)
            req = SimpleNamespace(
                rid="tp2-r1",
                output_ids=[300 + i for i in range(99)] + [198],
                sampling_params=SimpleNamespace(custom_params={"__q4_think_on": True}, max_new_tokens=160),
                _q4_think_guard_state=st,
            )
            worker._q4_guard_batch = SimpleNamespace(reqs=[req], has_grammar=False, enable_overlap=False)
            tp = _FakeFlat([500, tg.THINK_END_ID, 502, 503])
            worker._accept_block(
                candidates=types.SimpleNamespace(shape=(1, 4)),
                next_token_logits=None,
                sampling_info=None,
                draft_input=None,
                prefix_lens=None,
                bs=1,
                target_predict=tp,
            )
            self.assertTrue(st.forced_close)
            self.assertEqual(tp.vals[0], tg.THINK_END_ID)
            self.assertEqual(tp.vals[1], 198)

            # 2) Duplicate tool_call loop with target_predict != None clears TOOL_CALL_START_ID across [row, r_end)
            st2 = tg.ThinkLoopState(think_active=False)
            st2._ct_pending_reason = "content_dup_tool_loop"
            st2._ct_ready_eos = True
            req2 = SimpleNamespace(
                rid="tp2-r2",
                output_ids=[tg.TOOL_CALL_END_ID],
                sampling_params=SimpleNamespace(custom_params={"__q4_think_on": False}, max_new_tokens=4096),
                _q4_think_guard_state=st2,
            )
            st2.scanned = 1
            st2.nonthink_tokens = 1
            worker._q4_guard_batch = SimpleNamespace(reqs=[req2], has_grammar=False, enable_overlap=True)
            tp2 = _FakeFlat([tg.TOOL_CALL_START_ID, tg.TOOL_CALL_START_ID, 301, 302])
            # Step 1: 1-step overlap drain fence clears TOOL_CALL_START_ID without forcing EOS yet
            worker._accept_block(
                candidates=types.SimpleNamespace(shape=(1, 4)),
                next_token_logits=None,
                sampling_info=None,
                draft_input=None,
                prefix_lens=None,
                bs=1,
                target_predict=tp2,
            )
            self.assertFalse(st2.forced_eos)
            self.assertEqual(tp2.vals[:2], [198, 198])
            # Step 2: injects IM_END_ID cleanly
            tp2_next = _FakeFlat([501, 502, 503, 504])
            worker._accept_block(
                candidates=types.SimpleNamespace(shape=(1, 4)),
                next_token_logits=None,
                sampling_info=None,
                draft_input=None,
                prefix_lens=None,
                bs=1,
                target_predict=tp2_next,
            )
            self.assertTrue(st2.forced_eos)
            self.assertEqual(tp2_next.vals[0], tg.IM_END_ID)
        finally:
            if old_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_torch

    def test_nvfp4_dense_precision_skips_when_nvfp4_dense_disabled(self) -> None:
        old_env = os.environ.get("QWEN4_THOR_NVFP4_DENSE")
        os.environ["QWEN4_THOR_NVFP4_DENSE"] = "0"
        called = []
        orig_apply = lambda m: called.append(m)
        fake_mod = types.SimpleNamespace(
            _should_pack_target_dense=lambda name: True,
            _apply_to_model=orig_apply,
            _free_bf16_param=lambda l: 0,
        )
        try:
            tg._patch_nvfp4_dense_precision(fake_mod)
            self.assertIs(fake_mod._apply_to_model, orig_apply)
        finally:
            if old_env is None:
                os.environ.pop("QWEN4_THOR_NVFP4_DENSE", None)
            else:
                os.environ["QWEN4_THOR_NVFP4_DENSE"] = old_env


class TestBF16TP2Overlay(unittest.TestCase):
    def _load_bf16_sc(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.float32 = "float32"
        fake_torch.bfloat16 = "bfloat16"
        old_torch = sys.modules.get("torch")
        old_env = {k: os.environ.get(k) for k in ("QWEN4_THOR_ALLOW_K31_DFLASH_OPT", "QWEN4_THOR_THINK_GUARD")}
        sys.modules["torch"] = fake_torch
        os.environ["QWEN4_THOR_THINK_GUARD"] = "0"
        os.environ.pop("QWEN4_THOR_ALLOW_K31_DFLASH_OPT", None)
        try:
            sc_path = os.path.join(OVERLAY_DIR, "sitecustomize_bf16_tp2.py")
            spec = importlib.util.spec_from_file_location("_test_bf16_tp2_sc", sc_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            if old_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_torch
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_harden_k31_env_and_qsa_int32_wrapper(self) -> None:
        os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"] = "1"
        os.environ["TRTLLM_ENABLE_PDL"] = "1"
        mod = self._load_bf16_sc()
        self.assertEqual(os.environ["SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH"], "0")
        self.assertEqual(os.environ["TRTLLM_ENABLE_PDL"], "0")

        class _T:
            def __init__(self, dt):
                self.dtype = dt

            def to(self, target_dt):
                return _T(target_dt)

        fake_torch = types.SimpleNamespace(int32="int32")
        old_torch = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch
        try:
            seen = {}

            def _fa(**kwargs):
                seen.update(kwargs)
                return "fa-out"

            qsb = types.SimpleNamespace(_resolve_flash_attn_varlen_func=lambda: _fa)
            mod._patch_qsa_prefill_int32(qsb)
            wrapped_fa = qsb._resolve_flash_attn_varlen_func()
            out = wrapped_fa(
                q="q",
                cu_seqlens_q=_T("int64"),
                cu_seqlens_k=_T("int64"),
                seqused_q=None,
                seqused_k=_T("int32"),
            )
            self.assertEqual(out, "fa-out")
            self.assertEqual(seen["cu_seqlens_q"].dtype, "int32")
            self.assertEqual(seen["cu_seqlens_k"].dtype, "int32")
            self.assertIsNone(seen["seqused_q"])
            self.assertEqual(seen["seqused_k"].dtype, "int32")
        finally:
            if old_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_torch

    def test_tmr_ag_slot_clamp_routes_over_8mib_to_nccl(self) -> None:
        mod = self._load_bf16_sc()
        calls = []

        class _Coord:
            world_size = 2

            def _orig_ag(self, output, input_):
                calls.append(("nccl", input_.nbytes))

            _orig_ag.__name__ = "_all_gather_into_tensor"

            @classmethod
            def _wrap_tmr(cls):
                orig = cls._orig_ag

                def _tmr(self, output, input_):
                    calls.append(("tmr", input_.nbytes))

                _tmr.__wrapped__ = orig
                cls._all_gather_into_tensor = _tmr

        _Coord._wrap_tmr()
        mod._patch_tmr_ag_slot_clamp(_Coord_mod := types.SimpleNamespace(GroupCoordinator=_Coord))
        c = _Coord()

        class _Buf:
            is_cuda = True

            def __init__(self, nb):
                self.nbytes = nb

            def numel(self):
                return self.nbytes // 2

            def element_size(self):
                return 2

        c._all_gather_into_tensor(None, _Buf(4 << 20))
        c._all_gather_into_tensor(None, _Buf(16 << 20))
        self.assertEqual(calls, [("tmr", 4 << 20), ("nccl", 16 << 20)])

    def test_tp2_orthogonal_col_norm_invariance(self) -> None:
        rng = np.random.default_rng(7)
        h, k, r = 128, 256, 3
        w = rng.standard_normal((h, k), dtype=np.float32)
        q, _ = np.linalg.qr(rng.standard_normal((h, r), dtype=np.float32))
        x = rng.standard_normal((k,), dtype=np.float32)
        alpha = 1.42

        def ablate_col(wm):
            wn = wm - alpha * (q @ (q.T @ wm))
            on = np.linalg.norm(wm, axis=0, keepdims=True)
            nn = np.linalg.norm(wn, axis=0, keepdims=True)
            return wn * (on / np.maximum(nn, 1e-8))

        w_full = ablate_col(w)
        w0 = ablate_col(w[:, : k // 2])
        w1 = ablate_col(w[:, k // 2 :])
        y_full = w_full @ x
        y_tp2 = w0 @ x[: k // 2] + w1 @ x[k // 2 :]
        np.testing.assert_allclose(y_tp2, y_full, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(w0, axis=0), np.linalg.norm(w[:, : k // 2], axis=0), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
