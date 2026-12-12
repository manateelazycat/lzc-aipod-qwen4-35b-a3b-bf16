"""Runtime safeguards: W8A8-FP8 dense precision, orthogonal UC calibration, <think> loop guard, and non-think doubt guard on Thor."""

from __future__ import annotations

import copy
import functools
import importlib.abc
import os
import re
import sys
from collections import deque
from typing import Any, Callable, Iterable, Sequence

THINK_START_ID = 248068
THINK_END_ID = 248069
IM_END_ID = 248046
TOOL_CALL_START_ID = 248058
TOOL_CALL_END_ID = 248059
# ASCII digit token IDs '0'..'9' verified against /models/nvfp4 Qwen4Tokenizer.
DIGIT_TOKEN_IDS = frozenset(range(15, 25))
# Clean line/paragraph boundary token IDs ('\n', '\n\n') in Qwen4Tokenizer.
NEWLINE_TOKEN_IDS = frozenset((198, 271))
# All Qwen4Tokenizer IDs containing '```' (verified across full 248K vocab).
CODE_FENCE_TOKEN_IDS = frozenset((71093, 52451))
# Markdown table pipe tokens ('|', ' |') in Qwen4Tokenizer.
TABLE_PIPE_TOKEN_IDS = frozenset((91, 735))
# Natural boundaries for graceful forced EOS: '\n', '\n\n', '。', '！', '？', '</tool_call>'.
CLEAN_EOS_BOUNDARY_IDS = frozenset((198, 271, 1710, 6115, 10992, TOOL_CALL_END_ID))

# Verified against /models/nvfp4 Qwen4Tokenizer:
#   108533='等等', 13784='Wait', 13428=' Wait', 77264='Hmm', 85152=' Hmm', 100544='重新', 101600='让我'
ORAL_DOUBT_TOKEN_IDS = (108533, 13784, 13428, 77264, 85152)
DOUBT_SUPPRESS_TOKEN_IDS = (108533, 13784, 13428, 77264, 85152, 100544, 101600)
RECHECK_SECOND_TOKEN_IDS = frozenset((103838, 119360, 97552, 99729, 101107))  # 验证, 审视, 检查, 计算, 考虑 after '重新'/'让我'
LET_ME_TOKEN_ID = 101600     # '让我'

BOXED_TOKEN_ID = 76367       # 'boxed' in '\boxed{'
ZONGSHANG_TOKEN_ID = 114356  # '综上所述'
ZUIZHONG_TOKEN_ID = 98430    # '最终'
JIELUN_TOKEN_ID = 104223     # '结论'
H2_TOKEN_ID = 550            # '##'
H3_TOKEN_ID = 13962          # '###'
BOLD_TOKEN_ID = 332          # '**'
SPACE_TOKEN_ID = 220         # ' '

_CLOSED_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>")
_UNCLOSED_THINK_TAIL_RE = re.compile(r"<think>[\s\S]*$")

_DEFAULT_EFFORT_BUDGETS = {
    "low": ("QWEN4_THOR_THINK_BUDGET_LOW", 16384),
    "medium": ("QWEN4_THOR_THINK_BUDGET_HIGH", 20480),
    "high": ("QWEN4_THOR_THINK_BUDGET_HIGH", 24576),
    "xhigh": ("QWEN4_THOR_THINK_BUDGET_XHIGH", 32768),
}

_ARMED = False
_FINDER = None
_GPU_MASK_CACHE: dict[Any, Any] = {}
_FP8_METHOD_CLASSES: dict[type, type] = {}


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


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_think_guard pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[[Any], None]]] = {}

    def register(self, fullname: str, cb: Callable[[Any], None]) -> None:
        mod = sys.modules.get(fullname)
        if mod is not None:
            cb(mod)
            return
        self._callbacks.setdefault(fullname, []).append(cb)

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname not in self._callbacks:
            return None
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1 :]:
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


def _default_when_imported(fullname: str, cb: Callable[[Any], None]) -> None:
    global _FINDER
    if _FINDER is None:
        _FINDER = _PostImportFinder()
        sys.meta_path.insert(0, _FINDER)
    _FINDER.register(fullname, cb)


def _msg_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _msg_set(obj: Any, key: str, value: Any) -> bool:
    if isinstance(obj, dict):
        obj[key] = value
        return True
    try:
        setattr(obj, key, value)
        return True
    except Exception:
        return False


def _strip_think_from_text(text: str) -> tuple[str, list[str], bool]:
    if "<think>" not in text:
        return text, [], False
    extracted: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted.append(inner)
        return ""

    cleaned = _CLOSED_THINK_RE.sub(_collect, text)
    had_unclosed = False
    if "<think>" in cleaned:
        cleaned2 = _UNCLOSED_THINK_TAIL_RE.sub("", cleaned)
        had_unclosed = cleaned2 != cleaned
        cleaned = cleaned2

    changed = bool(extracted) or had_unclosed or cleaned != text
    if changed:
        cleaned = cleaned.strip()
    return cleaned, extracted, changed


def sanitize_assistant_think_messages(messages: Iterable[Any] | None) -> int:
    """Strip inline <think> tags from historical assistant content to prevent BPE control-token corruption."""
    if not messages:
        return 0
    sanitized_count = 0
    for msg in messages:
        if _msg_get(msg, "role") != "assistant":
            continue
        content = _msg_get(msg, "content")
        if content is None:
            continue

        extracted_all: list[str] = []
        msg_changed = False

        if isinstance(content, str):
            cleaned, extracted, changed = _strip_think_from_text(content)
            if changed:
                _msg_set(msg, "content", cleaned)
                msg_changed = True
            extracted_all.extend(extracted)
        elif isinstance(content, list):
            for part in content:
                if _msg_get(part, "type") != "text":
                    continue
                text = _msg_get(part, "text")
                if not isinstance(text, str):
                    continue
                cleaned, extracted, changed = _strip_think_from_text(text)
                if changed:
                    _msg_set(part, "text", cleaned)
                    msg_changed = True
                extracted_all.extend(extracted)

        if extracted_all:
            existing_rc = _msg_get(msg, "reasoning_content")
            existing_r = _msg_get(msg, "reasoning")
            if not existing_rc and not existing_r:
                _msg_set(msg, "reasoning_content", "\n".join(extracted_all))
        if msg_changed:
            sanitized_count += 1
    return sanitized_count


def adjust_chat_sampling_params(
    sampling_params: dict[str, Any],
    *,
    thinking_on: bool,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """Enforce non-greedy floor in thinking mode without touching repetition_penalty (DFlash fast path)."""
    if thinking_on:
        min_temp = _float_env("QWEN4_THOR_THINK_MIN_TEMP", 0.6)
        raw_temp = sampling_params.get("temperature")
        if raw_temp is None or float(raw_temp) < min_temp:
            sampling_params["temperature"] = min_temp
            raw_top_p = sampling_params.get("top_p")
            if raw_top_p is None or float(raw_top_p) >= 0.99:
                sampling_params["top_p"] = _float_env("QWEN4_THOR_DEFAULT_TOP_P", 0.90)
            raw_top_k = sampling_params.get("top_k")
            if raw_top_k is None or int(raw_top_k) <= 0 or int(raw_top_k) > 100:
                sampling_params["top_k"] = _int_env("QWEN4_THOR_DEFAULT_TOP_K", 20)

    effort = (reasoning_effort or "low").strip().lower() or "low"
    custom_params = dict(sampling_params.get("custom_params") or {})
    custom_params["__q4_think_on"] = bool(thinking_on)
    custom_params["__q4_think_effort"] = effort
    sampling_params["custom_params"] = custom_params
    return sampling_params


def compute_adaptive_think_budget(
    max_new_tokens: int | None,
    effort: str | None,
    explicit_budget: int | None = None,
) -> int:
    """Compute per-request thinking ceiling leaving guaranteed answer headroom without strangling deep proofs."""
    if isinstance(explicit_budget, int) and not isinstance(explicit_budget, bool) and explicit_budget >= 0:
        return explicit_budget

    key = (effort or "low").strip().lower()
    env_name, fallback = _DEFAULT_EFFORT_BUDGETS.get(key, _DEFAULT_EFFORT_BUDGETS["low"])
    tier_cap = max(64, _int_env(env_name, fallback))

    if max_new_tokens is None or max_new_tokens <= 0:
        return tier_cap
    if max_new_tokens <= 768:
        return min(tier_cap, max(64, int(max_new_tokens * 0.50)))
    if max_new_tokens <= 2048:
        return min(tier_cap, max(256, int(max_new_tokens * 0.65)))
    if max_new_tokens <= 4096:
        return min(tier_cap, max(512, int(max_new_tokens * 0.75)))

    reserve = _int_env("QWEN4_THOR_ANSWER_RESERVE_TOKENS", 2048)
    ratio = 0.75 if key == "low" else 0.80
    dynamic_cap = min(int(max_new_tokens * ratio), max(3072, max_new_tokens - reserve))
    return min(tier_cap, dynamic_cap)


def _opened_in_prompt(origin_input_ids: Sequence[int] | None) -> bool:
    if not origin_input_ids:
        return False
    tail = origin_input_ids[-8:]
    for tid in reversed(tail):
        if tid == THINK_END_ID:
            return False
        if tid == THINK_START_ID:
            return True
    return False


class _BoundedGramWindow:
    """Exact sliding-window n-gram frequency tracker over a fixed history length."""

    __slots__ = ("_n", "_max_grams", "_recent", "_grams", "_counts", "_digit_flags")

    def __init__(self, n: int, window_tokens: int) -> None:
        self._n = n
        self._max_grams = max(1, window_tokens - n + 1)
        self._recent: deque[int] = deque(maxlen=n)
        self._grams: deque[tuple[int, ...]] = deque()
        self._counts: dict[tuple[int, ...], int] = {}
        self._digit_flags: deque[bool] = deque(maxlen=n)

    def push(self, tid: int, *, require_digit: bool = False) -> int:
        self._recent.append(tid)
        if require_digit:
            self._digit_flags.append(tid < 0)
        if len(self._recent) < self._n:
            return 0
        if require_digit and not any(self._digit_flags):
            return 0
        gram = tuple(self._recent)
        if len(self._grams) >= self._max_grams:
            evicted = self._grams.popleft()
            prev = self._counts.get(evicted, 0)
            if prev <= 1:
                self._counts.pop(evicted, None)
            else:
                self._counts[evicted] = prev - 1
        self._grams.append(gram)
        cnt = self._counts.get(gram, 0) + 1
        self._counts[gram] = cnt
        return cnt

    def clear(self) -> None:
        self._recent.clear()
        self._grams.clear()
        self._counts.clear()
        self._digit_flags.clear()


class _BoundedHashWindow:
    """Memory-light sliding-window hashed n-gram frequency tracker for long-span non-think loop breaking."""

    __slots__ = ("_n", "_max_grams", "_recent", "_hashes", "_counts")

    def __init__(self, n: int, window_tokens: int) -> None:
        self._n = n
        self._max_grams = max(1, window_tokens - n + 1)
        self._recent: deque[int] = deque(maxlen=n)
        self._hashes: deque[int] = deque()
        self._counts: dict[int, int] = {}

    def push(self, tid: int) -> int:
        self._recent.append(tid)
        if len(self._recent) < self._n:
            return 0
        h = hash(tuple(self._recent))
        if len(self._hashes) >= self._max_grams:
            evicted = self._hashes.popleft()
            prev = self._counts.get(evicted, 0)
            if prev <= 1:
                self._counts.pop(evicted, None)
            else:
                self._counts[evicted] = prev - 1
        self._hashes.append(h)
        cnt = self._counts.get(h, 0) + 1
        self._counts[h] = cnt
        return cnt

    def clear(self) -> None:
        self._recent.clear()
        self._hashes.clear()
        self._counts.clear()


class ThinkLoopState:
    """Per-request false-positive-free loop detector, clean-boundary budget closer, and unified content guard."""

    __slots__ = (
        "think_active",
        "exited",
        "forced_close",
        "forced_eos",
        "scanned",
        "think_tokens",
        "last_tid",
        "_w32_exact",
        "_w20_enum",
        "nonthink_tokens",
        "doubt_episodes",
        "last_doubt_pos",
        "conclusion_pos",
        "nonthink_mask_level",
        "_nt_prev2",
        "_nt_prev1",
        "_nt_w64_exact",
        "in_code_fence",
        "in_tool_call",
        "_tc_hash",
        "_tc_counts",
        "_ct_k_buf",
        "_ct_counts",
        "_ct_q_nov",
        "_ct_q_sat",
        "_ct_nov_sum",
        "_ct_sat_sum",
        "_prose_sat_streak",
        "_total_sat_streak",
        "_ct_pending_reason",
        "_ct_loop_grace",
        "_ct_ready_eos",
        "_masked_no_tool_steps",
        "_dn_k_buf",
        "_dn_counts",
        "_dn_q_nov",
        "_dn_q_sat",
        "_dn_nov_sum",
        "_dn_sat_sum",
        "_dn_prose_streak",
        "_dn_total_streak",
        "_dn_last_digit",
        "_line_pipes",
        "_prev_line_table",
    )

    def __init__(self, *, think_active: bool) -> None:
        self.think_active = think_active
        self.exited = not think_active
        self.forced_close = False
        self.forced_eos = False
        self.scanned = 0
        self.think_tokens = 0
        self.last_tid = -1
        # False-positive-free long-span detectors:
        #   - 32-token exact sequence >= 4 times in 1024 tokens (true verbatim block stutter)
        #   - 20-token digit-normalized sequence >= 24 times in 768 tokens (true runaway counter loop)
        self._w32_exact = _BoundedGramWindow(32, 1024)
        self._w20_enum = _BoundedGramWindow(20, 768)

        # Unified content phase (non-thinking or post-</think> content) guard state
        self.nonthink_tokens = 0
        self.doubt_episodes = 0
        self.last_doubt_pos = -1000
        self.conclusion_pos = -1
        self.nonthink_mask_level = 0
        self._nt_prev2 = -1
        self._nt_prev1 = -1
        self._nt_w64_exact: _BoundedHashWindow | None = _BoundedHashWindow(64, 4096)
        self.in_code_fence = False
        self.in_tool_call = False
        self._tc_hash = 0
        self._tc_counts: dict[int, int] = {}
        self._ct_k_buf: deque[int] = deque(maxlen=4)
        self._ct_counts: dict[int, int] = {}
        self._ct_q_nov: deque[int] = deque(maxlen=384)
        self._ct_q_sat: deque[int] = deque(maxlen=384)
        self._ct_nov_sum = 0
        self._ct_sat_sum = 0
        self._prose_sat_streak = 0
        self._total_sat_streak = 0
        self._ct_pending_reason: str | None = None
        self._ct_loop_grace = 0
        self._ct_ready_eos = False
        self._masked_no_tool_steps = 0
        self._dn_k_buf: deque[int] = deque(maxlen=4)
        self._dn_counts: dict[int, int] = {}
        self._dn_q_nov: deque[int] = deque(maxlen=384)
        self._dn_q_sat: deque[int] = deque(maxlen=384)
        self._dn_nov_sum = 0
        self._dn_sat_sum = 0
        self._dn_prose_streak = 0
        self._dn_total_streak = 0
        self._dn_last_digit = False
        self._line_pipes = 0
        self._prev_line_table = False

    def _clear_buffers(self) -> None:
        self._w32_exact.clear()
        self._w20_enum.clear()

    def clear_content_buffers(self) -> None:
        if self._nt_w64_exact is not None:
            self._nt_w64_exact.clear()
        self._tc_counts.clear()
        self._ct_k_buf.clear()
        self._ct_counts.clear()
        self._ct_q_nov.clear()
        self._ct_q_sat.clear()
        self._ct_nov_sum = 0
        self._ct_sat_sum = 0
        self._dn_k_buf.clear()
        self._dn_counts.clear()
        self._dn_q_nov.clear()
        self._dn_q_sat.clear()
        self._dn_nov_sum = 0
        self._dn_sat_sum = 0

    def observe_tokens(
        self,
        output_ids: Sequence[int],
        *,
        budget: int,
        grace: int = 96,
        pending_ids: Sequence[int] = (),
    ) -> str | None:
        if self.exited:
            return None

        n_base = len(output_ids)
        n_total = n_base + len(pending_ids)
        while self.scanned < n_total:
            idx = self.scanned
            tid = int(output_ids[idx] if idx < n_base else pending_ids[idx - n_base])
            # Stop advancing across negative overlap-scheduling placeholder IDs.
            if tid < 0:
                break
            self.scanned += 1
            self.last_tid = tid
            if tid == THINK_END_ID:
                self.exited = True
                self._clear_buffers()
                return None

            self.think_tokens += 1
            if self.forced_close:
                continue

            cnt32 = self._w32_exact.push(tid)
            if self.think_tokens >= 384 and cnt32 >= 4:
                return "ngram32_loop"

            norm_tid = -1 if tid in DIGIT_TOKEN_IDS else tid
            cnt20 = self._w20_enum.push(norm_tid, require_digit=True)
            if self.think_tokens >= 768 and cnt20 >= 24:
                return "enum20_loop"

        if self.forced_close:
            return None
        if self.think_tokens >= budget:
            # Wait up to `grace` tokens for a clean newline boundary so we never cut mid-formula.
            if self.last_tid in NEWLINE_TOKEN_IDS or self.think_tokens >= budget + max(0, grace):
                return "budget"
        return None

    def observe_content_tokens(
        self,
        output_ids: Sequence[int],
        *,
        enable_doubt_guard: bool,
        max_doubts: int = 1,
        loop_grace: int = 32,
        max_dup_tools: int = 6,
        pending_ids: Sequence[int] = (),
    ) -> tuple[int, str | None]:
        """Track doubt suppression (when enabled) and unified content loops (64-gram, 4-gram saturation, dup tool)."""
        if self.think_active and not self.exited:
            return (0, None)
        if self.forced_eos:
            return (self.nonthink_mask_level, None)

        n_base = len(output_ids)
        n_total = n_base + len(pending_ids)
        p2 = self._nt_prev2
        p1 = self._nt_prev1
        win = 384
        counts = self._ct_counts
        k_buf = self._ct_k_buf
        q_nov = self._ct_q_nov
        q_sat = self._ct_q_sat

        while self.scanned < n_total:
            idx = self.scanned
            tid = int(output_ids[idx] if idx < n_base else pending_ids[idx - n_base])
            if tid < 0:
                break
            self.scanned += 1
            self.last_tid = tid
            self.nonthink_tokens += 1
            pos = self.nonthink_tokens

            # 1. Doubt suppression (non-thinking mode only, to avoid suppressing technical prose in think mode)
            if enable_doubt_guard:
                is_oral_doubt = tid in ORAL_DOUBT_TOKEN_IDS
                is_recheck_bigram = (p1 in (100544, LET_ME_TOKEN_ID)) and tid in RECHECK_SECOND_TOKEN_IDS
                if (is_oral_doubt or is_recheck_bigram) and (pos - self.last_doubt_pos >= 48):
                    self.doubt_episodes += 1
                    self.last_doubt_pos = pos

                if self.conclusion_pos < 0 and pos >= 256:
                    is_concl = (
                        tid == BOXED_TOKEN_ID
                        or tid == ZONGSHANG_TOKEN_ID
                        or (p1 == ZUIZHONG_TOKEN_ID and tid == JIELUN_TOKEN_ID)
                        or (p1 == BOLD_TOKEN_ID and tid == JIELUN_TOKEN_ID)
                        or (p2 in (H2_TOKEN_ID, H3_TOKEN_ID) and p1 == SPACE_TOKEN_ID and tid == JIELUN_TOKEN_ID)
                    )
                    if is_concl:
                        self.conclusion_pos = pos

                if self.conclusion_pos > 0:
                    after_concl = pos - self.conclusion_pos
                    if (after_concl >= 16 and tid in NEWLINE_TOKEN_IDS) or after_concl >= 64:
                        self.nonthink_mask_level = 2
                if self.nonthink_mask_level < 1 and self.doubt_episodes >= max_doubts and (pos - self.last_doubt_pos >= 80):
                    self.nonthink_mask_level = 1

            p2 = p1
            p1 = tid

            # 2. <tool_call>...</tool_call> boundary & identical duplicate tool-call loop detection
            if tid == TOOL_CALL_START_ID:
                self.in_tool_call = True
                self._tc_hash = 1469598103934665603
                self._ct_ready_eos = False
                self._masked_no_tool_steps = 0
            elif tid == TOOL_CALL_END_ID and self.in_tool_call:
                self.in_tool_call = False
                c_tc = self._tc_counts.get(self._tc_hash, 0) + 1
                if len(self._tc_counts) < 4096 or self._tc_hash in self._tc_counts:
                    self._tc_counts[self._tc_hash] = c_tc
                if c_tc >= max_dup_tools and self._ct_pending_reason is None:
                    self._ct_pending_reason = "content_dup_tool_loop"
                    self._ct_loop_grace = 0
            elif self.in_tool_call:
                self._tc_hash = ((self._tc_hash ^ tid) * 1099511628211) & 0xFFFFFFFFFFFFFFFF

            # 3. Markdown code fence & table tracking outside tool calls
            if not self.in_tool_call:
                if tid in CODE_FENCE_TOKEN_IDS:
                    self.in_code_fence = not self.in_code_fence
                    if self._nt_w64_exact is not None:
                        self._nt_w64_exact._recent.clear()
                if tid in TABLE_PIPE_TOKEN_IDS:
                    self._line_pipes += 1
                elif tid in NEWLINE_TOKEN_IDS:
                    self._prev_line_table = self._line_pipes >= 2
                    self._line_pipes = 0
            in_table = (self._line_pipes >= 2) or self._prev_line_table

            # 4. Exact 64-gram verbatim loop detector in prose (skipped inside code fences & tool calls)
            if not self.in_code_fence and not self.in_tool_call and self._nt_w64_exact is not None:
                cnt64 = self._nt_w64_exact.push(tid)
                if self.nonthink_tokens >= 768 and cnt64 >= 3 and self._ct_pending_reason is None:
                    self._ct_pending_reason = "nonthink_ngram64_loop"
                    self._ct_loop_grace = 0

            # 5. Dual-signal O(1) 4-gram novelty collapse + 3rd-occurrence saturation detector
            k_buf.append(tid)
            if len(k_buf) == 4:
                h4 = hash(tuple(k_buf))
                c4 = counts.get(h4)
                if c4 is None:
                    if len(counts) < 131072:
                        counts[h4] = 1
                    c4 = 1
                else:
                    c4 += 1
                    counts[h4] = c4

                is_nov = 1 if c4 == 1 else 0
                is_sat = 1 if c4 >= 3 else 0
                if len(q_nov) == win:
                    self._ct_nov_sum -= q_nov[0]
                    self._ct_sat_sum -= q_sat[0]
                q_nov.append(is_nov)
                q_sat.append(is_sat)
                self._ct_nov_sum += is_nov
                self._ct_sat_sum += is_sat

                if len(q_nov) == win and self._ct_pending_reason is None:
                    stagnant = self._ct_nov_sum <= 8 and self._ct_sat_sum >= 346
                    if stagnant:
                        self._total_sat_streak += 1
                        if not self.in_code_fence:
                            self._prose_sat_streak += 1
                        if self._total_sat_streak >= 1800:
                            self._ct_pending_reason = "content_code_loop"
                            self._ct_loop_grace = 0
                        elif not self.in_code_fence and pos >= 448 and self._prose_sat_streak >= 64:
                            self._ct_pending_reason = "content_repeat_loop"
                            self._ct_loop_grace = 0
                    else:
                        self._prose_sat_streak = 0
                        self._total_sat_streak = 0

            # 5b. Digit-collapsed O(1) 4-gram detector (catches numbered permutation loops; skips tables & tool calls)
            if not self.in_tool_call and tid != TOOL_CALL_END_ID:
                is_d = tid in DIGIT_TOKEN_IDS
                if not (is_d and self._dn_last_digit):
                    ntid = -1 if is_d else tid
                    self._dn_k_buf.append(ntid)
                    if len(self._dn_k_buf) == 4:
                        dh4 = hash(tuple(self._dn_k_buf))
                        dc4 = self._dn_counts.get(dh4)
                        if dc4 is None:
                            if len(self._dn_counts) < 131072:
                                self._dn_counts[dh4] = 1
                            dc4 = 1
                        else:
                            dc4 += 1
                            self._dn_counts[dh4] = dc4

                        dn_nov = 1 if dc4 == 1 else 0
                        dn_sat = 1 if dc4 >= 3 else 0
                        if len(self._dn_q_nov) == win:
                            self._dn_nov_sum -= self._dn_q_nov[0]
                            self._dn_sat_sum -= self._dn_q_sat[0]
                        self._dn_q_nov.append(dn_nov)
                        self._dn_q_sat.append(dn_sat)
                        self._dn_nov_sum += dn_nov
                        self._dn_sat_sum += dn_sat

                        if len(self._dn_q_nov) == win and self._ct_pending_reason is None:
                            if self._dn_nov_sum <= 16 and self._dn_sat_sum >= 336:
                                self._dn_total_streak += 1
                                if not self.in_code_fence and not in_table:
                                    self._dn_prose_streak += 1
                                if self._dn_total_streak >= 2048:
                                    self._ct_pending_reason = "content_code_loop"
                                    self._ct_loop_grace = 0
                                elif not self.in_code_fence and not in_table and pos >= 960 and self._dn_prose_streak >= 512:
                                    self._ct_pending_reason = "content_enum_loop"
                                    self._ct_loop_grace = 0
                            else:
                                self._dn_prose_streak = 0
                                self._dn_total_streak = 0
                self._dn_last_digit = is_d

            # 6. Clean boundary / grace exit (never terminate mid-<tool_call>)
            if self._ct_pending_reason is not None and not self._ct_ready_eos and not self.in_tool_call:
                if tid in CLEAN_EOS_BOUNDARY_IDS or self._ct_loop_grace >= max(0, loop_grace):
                    self._ct_ready_eos = True
                else:
                    self._ct_loop_grace += 1

        self._nt_prev2 = p2
        self._nt_prev1 = p1
        if self._ct_ready_eos and not self.in_tool_call:
            return (self.nonthink_mask_level, self._ct_pending_reason)
        return (self.nonthink_mask_level, None)

    def observe_nonthink_tokens(
        self,
        output_ids: Sequence[int],
        *,
        max_doubts: int = 1,
        loop_grace: int = 32,
        pending_ids: Sequence[int] = (),
    ) -> tuple[int, str | None]:
        """Track self-doubt episodes, conclusion markers, and unified content loops in non-thinking mode."""
        return self.observe_content_tokens(
            output_ids,
            enable_doubt_guard=not self.think_active,
            max_doubts=max_doubts,
            loop_grace=loop_grace,
            pending_ids=pending_ids,
        )


class _ThorFP8RowwisePack:
    """Per-channel FP8 E4M3FN weight pack for precompiled CUTLASS apply_fp8_linear (cos=0.99935)."""

    __slots__ = ("n", "k", "w_fp8_t", "w_scale", "nbytes")

    def __init__(self, w_bf16: Any) -> None:
        import torch

        n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        amax = w_bf16.float().abs().amax(dim=1).clamp(min=1e-12)
        w_scale = (amax / 448.0).to(torch.float32).contiguous()
        w_fp8 = (w_bf16.float() / w_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.n = n
        self.k = k
        self.w_fp8_t = w_fp8.t()
        self.w_scale = w_scale
        self.nbytes = int(w_fp8.numel() * w_fp8.element_size() + w_scale.numel() * w_scale.element_size())


def _fp8_method_class(base: type) -> type:
    if getattr(base, "_thor_fp8_dense_class", False):
        return base
    sub = _FP8_METHOD_CLASSES.get(base)
    if sub is not None:
        return sub
    import torch
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    base_apply = base.apply
    base_apply_into = getattr(base, "apply_into", None)

    def apply(self, layer, x, bias=None):
        pack = layer.__dict__.get("_thor_fp8_dense")
        if pack is not None and x.is_cuda and x.dtype == torch.bfloat16:
            if x.numel() == 0:
                return torch.empty((*x.shape[:-1], pack.n), dtype=x.dtype, device=x.device)
            lead = x.shape[:-1]
            x2 = x.reshape(-1, pack.k)
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            y = apply_fp8_linear(
                x2,
                pack.w_fp8_t,
                pack.w_scale,
                bias=bias,
                use_per_token_if_dynamic=True,
            )
            return y.reshape(*lead, pack.n)
        return base_apply(self, layer, x, bias)

    ns: dict[str, Any] = {"apply": apply, "_thor_fp8_dense_class": True, "__module__": __name__}
    if base_apply_into is not None:
        def apply_into(self, layer, x, output, bias=None):
            pack = layer.__dict__.get("_thor_fp8_dense")
            if (
                pack is not None
                and x.is_cuda
                and x.dim() == 2
                and x.dtype == torch.bfloat16
                and output.is_cuda
                and output.dtype == torch.bfloat16
                and tuple(output.shape) == (x.shape[0], pack.n)
            ):
                if x.shape[0] == 0:
                    return output
                x2 = x if x.is_contiguous() else x.contiguous()
                y = apply_fp8_linear(
                    x2,
                    pack.w_fp8_t,
                    pack.w_scale,
                    bias=bias,
                    use_per_token_if_dynamic=True,
                )
                output.copy_(y)
                return output
            return base_apply_into(self, layer, x, output, bias=bias)

        ns["apply_into"] = apply_into

    sub = type("ThorFP8Dense" + base.__name__, (base,), ns)
    _FP8_METHOD_CLASSES[base] = sub
    return sub


def _pack_linear_fp8_rowwise(layer: Any, free_bf16_fn: Callable[[Any], int]) -> tuple[Any, int]:
    import torch

    w = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or w.numel() <= 1:
        return None, 0
    if int(w.shape[0]) % 16 != 0 or int(w.shape[1]) % 16 != 0:
        return None, 0
    pack = _ThorFP8RowwisePack(w)
    layer.__dict__["_thor_fp8_dense"] = pack
    method = getattr(layer, "quant_method", None)
    if method is not None and not getattr(type(method), "_thor_fp8_dense_class", False):
        new_m = copy.copy(method)
        new_m.__class__ = _fp8_method_class(type(method))
        new_m.__dict__.pop("apply", None)
        new_m.__dict__.pop("apply_into", None)
        layer.quant_method = new_m
    freed = free_bf16_fn(layer)
    return pack, freed


def _decouple_gdn_fused_for_fp8(model: Any) -> int:
    import torch

    cleared = 0
    for _, mod in model.named_modules():
        fused = getattr(mod, "_fused_in_proj_weight", None)
        qkvz = getattr(mod, "in_proj_qkvz", None)
        if fused is not None and qkvz is not None and "_thor_fp8_dense" in getattr(qkvz, "__dict__", {}):
            ba = getattr(mod, "in_proj_ba", None)
            if ba is not None and isinstance(getattr(ba, "weight", None), torch.Tensor):
                ba.weight = torch.nn.Parameter(ba.weight.data.clone(), requires_grad=False)
            mod._fused_in_proj_weight = None
            mod._fused_in_proj_sources = None
            cleared += 1
    return cleared


def _patch_nvfp4_dense_precision(mod: Any) -> None:
    """Upgrade sensitive target dense layers to precompiled dynamic W8A8 FP8 and calibrate tapered UC defaults."""
    if getattr(mod, "_qwen4_guard_precision_patched", False):
        return
    mod._qwen4_guard_precision_patched = True

    if _on("QWEN4_THOR_UC_TAPER_CALIB", "1"):
        os.environ.setdefault("QWEN4_THOR_ATTN_EDIT_ALPHA", "1.42")
        os.environ.setdefault("QWEN4_THOR_ATTN_EDIT_TAPER", "0.18")

    # Modes:
    #   "fp8_no_gdn_in" (default): 130 core precision linears (QSA + shared_expert + GDN out_proj) in W8A8 FP8,
    #                              30 wide GDN in_proj_qkvz kept in NVFP4 (+272 MiB net, >= baseline speed)
    #   "fp8_all"                : all 160 target dense projections in dynamic W8A8 FP8 (+892 MiB net)
    #   "nvfp4"                  : legacy all-160 W4A4 NVFP4
    if not _on("QWEN4_THOR_NVFP4_DENSE", "1"):
        return
    dense_mode = os.environ.get("QWEN4_THOR_DENSE_PRECISION_MODE", "fp8_no_gdn_in").strip().lower()
    if dense_mode == "nvfp4":
        return

    orig_should_pack = getattr(mod, "_should_pack_target_dense", None)
    orig_apply_to_model = getattr(mod, "_apply_to_model", None)
    free_bf16_fn = getattr(mod, "_free_bf16_param", None)
    if orig_should_pack is None or orig_apply_to_model is None or free_bf16_fn is None:
        return

    def _is_fp8_target(name: str) -> bool:
        if not orig_should_pack(name):
            return False
        if dense_mode == "fp8_all":
            return True
        if dense_mode == "fp8_no_gdn_in":
            return not name.endswith(".in_proj_qkvz")
        return False

    def _should_pack_nvfp4_remaining(name: str) -> bool:
        if _is_fp8_target(name):
            return False
        return orig_should_pack(name)

    mod._should_pack_target_dense = _should_pack_nvfp4_remaining

    @functools.wraps(orig_apply_to_model)
    def _apply_to_model(model: Any):
        # First let orig_apply_to_model merge attn_edit_basis & lmhead_lora, pack lm_head + remaining NVFP4, and attach HC.
        res = orig_apply_to_model(model)
        if type(model).__name__ in ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"):
            import torch

            fp8_cnt = 0
            fp8_bytes = 0
            freed_bytes = 0
            for name, submod in model.named_modules():
                if _is_fp8_target(name):
                    pack, freed = _pack_linear_fp8_rowwise(submod, free_bf16_fn)
                    if pack is not None:
                        fp8_cnt += 1
                        fp8_bytes += pack.nbytes
                        freed_bytes += freed
            cleared = _decouple_gdn_fused_for_fp8(model)
            torch.cuda.empty_cache()
            _log(
                f"Target Qwen4ExpForConditionalGeneration: packed {fp8_cnt} dense linears to dynamic W8A8 FP8 "
                f"({fp8_bytes/1048576:.1f} MiB FP8, freed {freed_bytes/1048576:.1f} MiB BF16, "
                f"decoupled_gdn={cleared}, mode={dense_mode})"
            )
        return res

    mod._apply_to_model = _apply_to_model
    _log(
        f"configured dense precision mode={dense_mode} "
        f"(uc_alpha={os.environ.get('QWEN4_THOR_ATTN_EDIT_ALPHA')}, uc_taper={os.environ.get('QWEN4_THOR_ATTN_EDIT_TAPER')})"
    )


def _patch_serving_chat(mod: Any) -> None:
    cls = getattr(mod, "OpenAIServingChat", None)
    orig_process_messages = getattr(cls, "_process_messages", None)
    orig_init = getattr(cls, "__init__", None)
    orig_convert = getattr(cls, "_convert_to_internal_request", None)
    if (
        cls is None
        or orig_process_messages is None
        or orig_init is None
        or orig_convert is None
        or getattr(orig_process_messages, "_qwen4_think_guard", False)
    ):
        return

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not getattr(self, "uses_qwen4_thinking_kwargs", False):
            return
        dsp = dict(getattr(self, "default_sampling_params", None) or {})
        dsp["temperature"] = _float_env("QWEN4_THOR_DEFAULT_TEMP", 0.7)
        dsp["top_p"] = _float_env("QWEN4_THOR_DEFAULT_TOP_P", 0.90)
        dsp["top_k"] = _int_env("QWEN4_THOR_DEFAULT_TOP_K", 20)
        dsp.setdefault("min_p", 0.0)
        self.default_sampling_params = dsp

        dctk = dict(getattr(self, "default_chat_template_kwargs", None) or {})
        dctk.setdefault("preserve_thinking", False)
        dctk.setdefault("reasoning_effort", "low")
        self.default_chat_template_kwargs = dctk

    @functools.wraps(orig_process_messages)
    def _process_messages(self, request, is_multimodal, **kwargs):
        if getattr(self, "uses_qwen4_thinking_kwargs", False):
            try:
                sanitize_assistant_think_messages(getattr(request, "messages", None))
            except Exception as exc:
                _log(f"WARNING: assistant think sanitize failed: {exc}")
        return orig_process_messages(self, request, is_multimodal, **kwargs)

    @functools.wraps(orig_convert)
    def _convert_to_internal_request(self, request, raw_request=None):
        adapted_request, req_out = orig_convert(self, request, raw_request)
        if getattr(self, "uses_qwen4_thinking_kwargs", False) and isinstance(
            getattr(adapted_request, "sampling_params", None), dict
        ):
            ctk = getattr(request, "chat_template_kwargs", None) or getattr(req_out, "chat_template_kwargs", None) or {}
            effort = (
                ctk.get("reasoning_effort")
                or getattr(request, "reasoning_effort", None)
                or getattr(req_out, "reasoning_effort", None)
                or "low"
            )
            if effort in ("off", "none") or ctk.get("enable_thinking") is False:
                thinking_on = False
            elif hasattr(self, "_get_reasoning_from_request"):
                thinking_on = bool(self._get_reasoning_from_request(req_out))
            else:
                thinking_on = True
            adjust_chat_sampling_params(
                adapted_request.sampling_params,
                thinking_on=thinking_on,
                reasoning_effort=effort,
            )
        return adapted_request, req_out

    _process_messages._qwen4_think_guard = True
    cls.__init__ = __init__
    cls._process_messages = _process_messages
    cls._convert_to_internal_request = _convert_to_internal_request
    _log(
        "patched OpenAIServingChat (defaults=0.7/0.90/20, history_sanitize=1, "
        f"think_min_temp={_float_env('QWEN4_THOR_THINK_MIN_TEMP', 0.6)})"
    )


def _get_or_init_req_state(req: Any) -> ThinkLoopState:
    state = getattr(req, "_q4_think_guard_state", None)
    if state is not None:
        return state
    sp = getattr(req, "sampling_params", None)
    custom = (getattr(sp, "custom_params", None) or {}) if sp is not None else {}
    think_on = custom.get("__q4_think_on")
    if think_on is False:
        active = False
    else:
        active = _opened_in_prompt(getattr(req, "origin_input_ids", None))
    state = ThinkLoopState(think_active=active)
    req._q4_think_guard_state = state
    return state


def _get_gpu_doubt_mask(device: Any):
    mask = _GPU_MASK_CACHE.get(device)
    if mask is None:
        import torch

        mask = torch.tensor(DOUBT_SUPPRESS_TOKEN_IDS, dtype=torch.long, device=device)
        _GPU_MASK_CACHE[device] = mask
    return mask


def _collect_inflight_grammar_tokens(barrier: Any) -> tuple[dict[int, list[int]] | None, bool]:
    """Read CPU-resolved grammar tokens from scheduler.result_queue before pop_and_process commits them."""
    sched = getattr(barrier, "__self__", None)
    rqueue = getattr(sched, "result_queue", None) if sched is not None else None
    if sched is None or rqueue is None:
        return None, False
    if len(rqueue) == 0:
        return None, True
    pending_by_req: dict[int, list[int]] | None = None
    queue_resolved = True
    for prev_batch, prev_result in rqueue:
        prev_reqs = getattr(prev_batch, "reqs", None)
        if not prev_reqs:
            continue
        retained = getattr(prev_result, "grammar_retained_tokens", None)
        if retained is not None:
            for j, preq in enumerate(prev_reqs):
                if j < len(retained) and retained[j]:
                    if pending_by_req is None:
                        pending_by_req = {}
                    pending_by_req.setdefault(id(preq), []).extend(retained[j])
        elif getattr(prev_result, "grammar_advanced", False):
            fm = getattr(prev_batch, "forward_mode", None)
            if fm is not None and hasattr(fm, "is_extend") and fm.is_extend():
                nxt = getattr(prev_result, "next_token_ids", None)
                chunked = getattr(prev_batch, "chunked_req", None)
                if nxt is not None:
                    nxt_list = nxt.tolist() if hasattr(nxt, "tolist") else list(nxt)
                    for j, preq in enumerate(prev_reqs):
                        if preq is not chunked and j < len(nxt_list):
                            if pending_by_req is None:
                                pending_by_req = {}
                            pending_by_req.setdefault(id(preq), []).append(int(nxt_list[j]))
                else:
                    queue_resolved = False
            else:
                queue_resolved = False
        else:
            queue_resolved = False
    return pending_by_req, queue_resolved


def _patch_dflash_worker_v2(mod: Any) -> None:
    cls = getattr(mod, "DFlashWorkerV2", None)
    orig_forward = getattr(cls, "forward_batch_generation", None)
    orig_accept_block = getattr(cls, "_accept_block", None)
    if (
        cls is None
        or orig_forward is None
        or orig_accept_block is None
        or getattr(orig_accept_block, "_qwen4_think_guard", False)
    ):
        return

    import torch

    nonthink_guard_on = _on("QWEN4_THOR_NONTHINK_DOUBT_GUARD", "1")
    content_guard_on = _on("QWEN4_THOR_CONTENT_LOOP_GUARD", "1")
    max_nonthink_doubts = max(1, _int_env("QWEN4_THOR_NONTHINK_MAX_DOUBTS", 1))
    budget_grace = max(0, _int_env("QWEN4_THOR_THINK_BUDGET_GRACE", 96))
    content_loop_grace = max(0, _int_env("QWEN4_THOR_CONTENT_LOOP_GRACE", 32))
    max_dup_tools = max(2, _int_env("QWEN4_THOR_MAX_DUP_TOOLS", 6))

    @functools.wraps(orig_forward)
    def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
        self._q4_guard_batch = batch
        self._q4_guard_barrier = grammar_barrier
        prev_force_w8 = getattr(self, "_thor_force_w8", False)
        if getattr(batch, "return_logprob", False):
            self._thor_force_w8 = True
        try:
            return orig_forward(
                self,
                batch,
                on_publish=on_publish,
                grammar_barrier=grammar_barrier,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        finally:
            self._thor_force_w8 = prev_force_w8
            self._q4_guard_batch = None
            self._q4_guard_barrier = None

    @functools.wraps(orig_accept_block)
    def _accept_block(
        self,
        *,
        candidates,
        next_token_logits,
        sampling_info,
        draft_input,
        prefix_lens,
        bs: int,
        target_predict=None,
        cutoff_verify_lens=None,
    ):
        batch = getattr(self, "_q4_guard_batch", None)
        reqs = getattr(batch, "reqs", None) if batch is not None else None
        if reqs and bs > 0:
            if next_token_logits is not None:
                width = max(1, int(next_token_logits.shape[0]) // bs)
            elif target_predict is not None:
                width = max(1, int(target_predict.numel()) // bs)
            else:
                width = int(candidates.shape[1])

            has_grammar = bool(getattr(batch, "has_grammar", False))
            enable_overlap = bool(getattr(batch, "enable_overlap", False))
            barrier = getattr(self, "_q4_guard_barrier", None)
            pending_by_req, queue_resolved = (
                _collect_inflight_grammar_tokens(barrier) if (has_grammar and barrier is not None) else (None, False)
            )
            for i, req in enumerate(reqs):
                if i >= bs:
                    break
                state = _get_or_init_req_state(req)
                pending_ids = (pending_by_req.get(id(req)) or ()) if pending_by_req is not None else ()

                # Phase 1: Thinking mode (<think>...</think>) false-positive-free loop & clean-boundary budget guard
                if state.think_active and not state.exited:
                    sp = getattr(req, "sampling_params", None)
                    custom = (getattr(sp, "custom_params", None) or {}) if sp is not None else {}
                    explicit_budget = custom.get("thinking_budget")
                    max_new = getattr(sp, "max_new_tokens", None) if sp is not None else None
                    budget = compute_adaptive_think_budget(
                        max_new,
                        custom.get("__q4_think_effort"),
                        explicit_budget=explicit_budget,
                    )
                    reason = state.observe_tokens(
                        req.output_ids,
                        budget=budget,
                        grace=budget_grace,
                        pending_ids=pending_ids,
                    )
                    row = i * width
                    r_end = (
                        min((i + 1) * width, int(next_token_logits.shape[0]))
                        if next_token_logits is not None
                        else (min((i + 1) * width, int(target_predict.numel())) if target_predict is not None else 0)
                    )
                    if reason is not None and not state.forced_close:
                        if next_token_logits is not None and row < r_end:
                            if has_grammar and not bool(torch.isfinite(next_token_logits[row, THINK_END_ID]).item()):
                                state.exited = True
                            else:
                                next_token_logits[row].fill_(float("-inf"))
                                next_token_logits[row, THINK_END_ID] = 0.0
                                # Prevent double </think></think> if candidates[i, 1] already matched THINK_END_ID.
                                if row + 1 < r_end:
                                    next_token_logits[row + 1 : r_end, THINK_END_ID] = float("-inf")
                                state.forced_close = True
                                _log(
                                    f"forced </think> rid={getattr(req, 'rid', '?')} reason={reason} "
                                    f"think_toks={state.think_tokens} budget={budget}"
                                )
                                continue
                        elif target_predict is not None and row < r_end:
                            flat_tp = target_predict.view(-1)
                            flat_tp[row] = THINK_END_ID
                            if row + 1 < r_end and int(flat_tp[row + 1].item()) == THINK_END_ID:
                                flat_tp[row + 1] = 198
                            state.forced_close = True
                            _log(
                                f"forced </think> rid={getattr(req, 'rid', '?')} reason={reason} "
                                f"think_toks={state.think_tokens} budget={budget}"
                            )
                            continue
                    if not state.exited:
                        continue

                # Phase 2: Unified content phase (non-thinking or post-</think>), including has_grammar=True tool calls
                enable_doubt_guard = (not state.think_active) and nonthink_guard_on
                if not state.forced_eos and (content_guard_on or enable_doubt_guard):
                    lvl, nt_reason = state.observe_content_tokens(
                        req.output_ids,
                        enable_doubt_guard=enable_doubt_guard,
                        max_doubts=max_nonthink_doubts,
                        loop_grace=content_loop_grace,
                        max_dup_tools=max_dup_tools,
                        pending_ids=pending_ids,
                    )
                    row = i * width
                    r_end = (
                        min((i + 1) * width, int(next_token_logits.shape[0]))
                        if next_token_logits is not None
                        else (min((i + 1) * width, int(target_predict.numel())) if target_predict is not None else 0)
                    )
                    masked_this_step = False
                    if state._ct_pending_reason is not None and content_guard_on:
                        if (
                            next_token_logits is not None
                            and row < r_end
                            and int(next_token_logits.shape[1]) > TOOL_CALL_START_ID
                        ):
                            sub = next_token_logits[row:r_end]
                            if has_grammar:
                                can_eos = torch.isfinite(sub[:, IM_END_ID])
                                neg_inf = torch.full_like(sub[:, TOOL_CALL_START_ID], float("-inf"))
                                sub[:, TOOL_CALL_START_ID] = torch.where(can_eos, neg_inf, sub[:, TOOL_CALL_START_ID])
                            else:
                                sub[:, TOOL_CALL_START_ID] = float("-inf")
                            masked_this_step = True
                        elif target_predict is not None:
                            flat_tp = target_predict.view(-1)
                            for r_idx in range(row, min(r_end, flat_tp.numel())):
                                if int(flat_tp[r_idx].item()) == TOOL_CALL_START_ID:
                                    flat_tp[r_idx] = 198
                            masked_this_step = True
                    if nt_reason is not None and content_guard_on:
                        has_neg_placeholder = state.scanned < (len(req.output_ids) + len(pending_ids))
                        needs_overlap_fence = has_neg_placeholder or (enable_overlap and not queue_resolved)
                        if needs_overlap_fence and state._masked_no_tool_steps < 1:
                            if masked_this_step:
                                state._masked_no_tool_steps += 1
                            continue
                        if masked_this_step:
                            state._masked_no_tool_steps += 1
                        if next_token_logits is not None and row < r_end:
                            if has_grammar and not bool(torch.isfinite(next_token_logits[row, IM_END_ID]).item()):
                                continue
                            next_token_logits[row].fill_(float("-inf"))
                            next_token_logits[row, IM_END_ID] = 0.0
                            state.forced_eos = True
                            state.clear_content_buffers()
                            _log(
                                f"forced EOS rid={getattr(req, 'rid', '?')} reason={nt_reason} "
                                f"think_active={state.think_active} content_toks={state.nonthink_tokens}"
                            )
                        elif target_predict is not None:
                            flat_tp = target_predict.view(-1)
                            if row < flat_tp.numel():
                                flat_tp[row] = IM_END_ID
                            state.forced_eos = True
                            state.clear_content_buffers()
                            _log(
                                f"forced EOS rid={getattr(req, 'rid', '?')} reason={nt_reason} "
                                f"think_active={state.think_active} content_toks={state.nonthink_tokens}"
                            )
                    elif lvl > 0 and enable_doubt_guard and next_token_logits is not None and row < r_end:
                        mask_ids = _get_gpu_doubt_mask(next_token_logits.device)
                        next_token_logits[row:r_end, mask_ids] = next_token_logits[row:r_end, mask_ids].clamp(max=-1e4)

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

    _accept_block._qwen4_think_guard = True
    cls.forward_batch_generation = forward_batch_generation
    cls._accept_block = _accept_block
    _log(
        "patched DFlashWorkerV2._accept_block "
        f"(ngram32/enum20 think guard + unified post-think/tool content_guard={content_guard_on} + doubt_guard={nonthink_guard_on})"
    )


def arm_hooks(when_imported_fn: Callable[[str, Callable[[Any], None]], None] | None = None) -> None:
    global _ARMED
    if _ARMED or not _on("QWEN4_THOR_THINK_GUARD", "1"):
        return
    _ARMED = True
    register = when_imported_fn or _default_when_imported
    register("nvfp4_dense", _patch_nvfp4_dense_precision)
    register("sglang.srt.entrypoints.openai.serving_chat", _patch_serving_chat)
    register("sglang.srt.speculative.dflash_worker_v2", _patch_dflash_worker_v2)
    _log("armed Qwen4 thinking-loop, W8A8-FP8 dense-precision, and non-think over-recalculation safeguards")
