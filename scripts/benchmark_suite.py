#!/usr/bin/env python3
"""Unified benchmark & functional validation harness for Qwen3.6-35B-A3B.

Runs reproducible rounds against any OpenAI-compatible inference server
(vLLM, SGLang, or llama.cpp) and collects:
  - Cold/warm ready time
  - First warmup request latency
  - 3 unique-salt Chinese coding single-stream samples -> median decode TPS, E2E TPS, TTFT
  - ~4K prompt prefill TTFT and prefill TPS
  - Deterministic math + JSON output assertion (137 * 29 + 413 = 4386)
  - Synthetic 448x448 multimodal image recognition assertion
  - Reasoning (<think>) + Tool-calling JSON function-call assertion
  - 8-concurrency burst throughput (unique prefix per worker, zero cache bypass)
  - ~12.6K token needle retrieval assertion
  - Prometheus /metrics cumulative counter delta & speculative accept rate
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import io
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


PROMPT_SHORT_EN = (
    "Explain in 4 concise bullet points why hybrid Gated DeltaNet linear-attention layers "
    "paired with periodic full-attention layers reduce KV cache memory without hurting long-range retrieval."
)

PROMPT_CODING_ZH = (
    "用 Go 语言实现一个带容量上限的 LRU 缓存（Get/Put 均为 O(1)），并简要说明并发安全注意事项。"
)

PROMPT_JSON_MATH = (
    "Compute 137 * 29 + 413 step by step, then output ONLY a single-line JSON object: "
    '{"result": <int>, "even": <bool>}. Do not add markdown fences.'
)

PROMPT_LONG_TEMPLATE = (
    "PASSKEY-CHECK: Remember the verification token VERIFY-CODE-{needle}.\n\n"
    + ("System telemetry log line: node=agx-jetson status=nominal kv_block=valid expert_route=ok.\n" * 580)
    + "\nQuestion: What is the exact VERIFY-CODE-* token stated at the top? Reply with only the token."
)

PROMPT_4K_TEMPLATE = (
    "Analyze the following telemetry records and finish with ONE concise summary sentence:\n\n"
    + ("Telemetry entry: region=ap-east node_health=ok latency_ms=14.2 cache_hit=true moe_load=0.31.\n" * 190)
    + "\nSummary:"
)


def make_synthetic_image_data_url(width: int = 448, height: int = 448) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (20, 60, 200))
    draw = ImageDraw.Draw(img)
    draw.rectangle([width // 2, 0, width - 1, height - 1], fill=(210, 30, 30))
    draw.rectangle([width // 4, height // 4, (3 * width) // 4, (3 * height) // 4], fill=(245, 220, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def http_get_text(url: str, timeout: int = 10) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def wait_for_server(base_url: str, model_id: str, timeout_sec: int = 1200) -> float:
    started = time.monotonic()
    deadline = started + timeout_sec
    models_url = base_url.rstrip("/") + "/models"
    last_err = ""
    while time.monotonic() < deadline:
        try:
            body = json.loads(http_get_text(models_url, timeout=5))
            if any(m.get("id") == model_id for m in body.get("data", [])):
                return time.monotonic() - started
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2)
    raise TimeoutError(f"Server {models_url} did not expose {model_id} within {timeout_sec}s (last={last_err})")


def scrape_metrics(metrics_url: str) -> dict[str, float]:
    raw = http_get_text(metrics_url, timeout=10)
    patterns = {
        "prompt_tokens_total": r"^(?:vllm:prompt_tokens_total|sglang:prompt_tokens_total|llamacpp:prompt_tokens_total|aipod:prompt_tokens_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "generation_tokens_total": r"^(?:vllm:generation_tokens_total|sglang:generation_tokens_total|llamacpp:tokens_predicted_total|aipod:generation_tokens_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "requests_total": r"^(?:vllm:request_success_total|sglang:num_requests_total|aipod:requests_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "spec_draft_tokens_total": r"^(?:vllm:spec_decode_num_draft_tokens_total|sglang:spec_num_draft_tokens_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "spec_accepted_tokens_total": r"^(?:vllm:spec_decode_num_accepted_tokens_total|sglang:spec_num_accepted_tokens_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "spec_drafts_total": r"^(?:vllm:spec_decode_num_drafts_total|sglang:spec_num_drafts_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        "preemptions_total": r"^vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
    }
    parsed: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        for key, pat in patterns.items():
            m = re.match(pat, line)
            if m:
                parsed[key] = parsed.get(key, 0.0) + float(m.group(1))
    return parsed


def stream_chat_request(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra_body:
        payload.update(extra_body)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    first_token_at: float | None = None
    chunks_text: list[str] = []
    reasoning_text: list[str] = []
    tool_calls_acc: dict[int, dict[str, str]] = {}
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if (txt or rc or tcs) and first_token_at is None:
                    first_token_at = time.monotonic()
                if txt:
                    chunks_text.append(txt)
                if rc:
                    reasoning_text.append(rc)
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

    t1 = time.monotonic()
    total_s = t1 - t0
    ttft_s = (first_token_at - t0) if first_token_at is not None else total_s
    decode_s = max(t1 - (first_token_at or t1), 1e-6)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    decode_tokens = max(comp_tokens - 1, 1) if comp_tokens > 1 else comp_tokens
    full_content = "".join(chunks_text)
    full_reasoning = "".join(reasoning_text)
    return {
        "ok": True,
        "promptTokens": prompt_tokens,
        "completionTokens": comp_tokens,
        "ttftSec": round(ttft_s, 4),
        "totalSec": round(total_s, 4),
        "decodeSec": round(decode_s, 4),
        "decodeTps": round(decode_tokens / decode_s, 2) if comp_tokens > 1 else round(comp_tokens / max(total_s, 1e-6), 2),
        "e2eTps": round(comp_tokens / max(total_s, 1e-6), 2),
        "prefillTps": round(prompt_tokens / max(ttft_s, 1e-6), 2) if prompt_tokens > 0 else 0.0,
        "contentPreview": full_content[:400],
        "reasoningPreview": full_reasoning[:300],
        "fullContent": full_content,
        "fullReasoning": full_reasoning,
        "toolCalls": [tool_calls_acc[i] for i in sorted(tool_calls_acc)],
    }


def run_tool_call_check(base_url: str, model_id: str, salt: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current temperature and condition for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    res = stream_chat_request(
        base_url,
        model_id,
        [{"role": "user", "content": f"[{salt}] Call get_weather to check the weather in Tokyo in celsius."}],
        max_tokens=512,
        temperature=0.0,
        tools=tools,
    )
    ok = False
    for tc in res.get("toolCalls", []):
        if tc.get("name") == "get_weather":
            try:
                args = json.loads(tc.get("arguments", "{}"))
                if "tokyo" in str(args.get("city", "")).lower():
                    ok = True
            except Exception:
                pass
    res["toolCallPassed"] = ok
    return res


def run_benchmark_suite(
    base_url: str,
    metrics_url: str,
    model_id: str,
    round_name: str,
    is_cold: bool = False,
    concurrency: int = 8,
    max_tokens: int = 256,
    run_long_prompt: bool = True,
    thinking_off_perf: bool = True,
) -> dict[str, Any]:
    salt = hashlib.sha1(f"{round_name}-{time.time_ns()}".encode()).hexdigest()[:8]
    before_metrics = scrape_metrics(metrics_url)

    perf_extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking_off_perf else None

    # 1) Warmup request
    first_res = stream_chat_request(
        base_url,
        model_id,
        [{"role": "user", "content": f"[Run:{salt}:init] " + PROMPT_SHORT_EN}],
        max_tokens=max_tokens,
        extra_body=perf_extra,
    )

    # 2) Three unique-salt Chinese coding single-stream samples (no prefix cache hit)
    single_samples = []
    for idx in range(3):
        sample_salt = f"{salt}-s{idx}-{time.monotonic_ns()}"
        r = stream_chat_request(
            base_url,
            model_id,
            [{"role": "user", "content": f"[ID:{sample_salt}] " + PROMPT_CODING_ZH}],
            max_tokens=max_tokens,
            extra_body=perf_extra,
        )
        single_samples.append(r)

    # 3) ~4K Prefill TTFT & throughput check
    prefill_4k = stream_chat_request(
        base_url,
        model_id,
        [{"role": "user", "content": f"[PF4K:{salt}] " + PROMPT_4K_TEMPLATE}],
        max_tokens=32,
        extra_body=perf_extra,
    )

    # 4) Math / JSON + Thinking check (137 * 29 + 413 = 4386)
    math_res = stream_chat_request(
        base_url,
        model_id,
        [{"role": "user", "content": f"[Check:{salt}] " + PROMPT_JSON_MATH}],
        max_tokens=2048,
    )
    math_full = math_res.get("fullContent", "") + " " + math_res.get("fullReasoning", "")
    math_ok = "4386" in (math_res.get("fullContent", "") or math_full)
    thinking_seen = bool(math_res.get("fullReasoning", "").strip()) or ("<think>" in math_res.get("fullContent", ""))

    # 5) Tool-calling structured output check
    tool_res = run_tool_call_check(base_url, model_id, salt)

    # 6) Multimodal image test (448x448 geometric RGB PNG)
    mm_url = make_synthetic_image_data_url()
    mm_res = stream_chat_request(
        base_url,
        model_id,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": mm_url}},
                    {"type": "text", "text": "List the primary colors visible in this geometric image concisely."},
                ],
            }
        ],
        max_tokens=384,
        extra_body=perf_extra,
    )
    mm_text = (mm_res.get("fullContent", "") + " " + mm_res.get("fullReasoning", "")).lower()
    mm_ok = any(color in mm_text for color in ("blue", "red", "yellow", "蓝", "红", "黄"))

    # 7) 8-concurrency burst (unique prefix per worker -> zero artificial cache hit)
    conc_t0 = time.monotonic()
    conc_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                stream_chat_request,
                base_url,
                model_id,
                [{"role": "user", "content": f"[Worker:{salt}:{i}] " + PROMPT_SHORT_EN}],
                max_tokens,
                0.0,
                None,
                perf_extra,
            )
            for i in range(concurrency)
        ]
        for fut in futs:
            conc_results.append(fut.result())
    conc_wall_s = time.monotonic() - conc_t0
    conc_tokens = sum(r["completionTokens"] for r in conc_results)
    conc_tps = round(conc_tokens / max(conc_wall_s, 1e-6), 2)

    # 8) ~12.6K token needle retrieval test
    long_res: dict[str, Any] | None = None
    if run_long_prompt:
        needle = salt.upper()
        prompt_long = PROMPT_LONG_TEMPLATE.format(needle=needle)
        long_res = stream_chat_request(
            base_url,
            model_id,
            [{"role": "user", "content": prompt_long}],
            max_tokens=128,
            extra_body=perf_extra,
        )
        long_res["needleMatched"] = needle in (long_res.get("fullContent", "") + long_res.get("fullReasoning", ""))

    after_metrics = scrape_metrics(metrics_url)
    metrics_delta = {
        k: round(after_metrics.get(k, 0.0) - before_metrics.get(k, 0.0), 4)
        for k in set(before_metrics) | set(after_metrics)
    }
    draft_toks = metrics_delta.get("spec_draft_tokens_total", 0.0)
    acc_toks = metrics_delta.get("spec_accepted_tokens_total", 0.0)
    drafts = metrics_delta.get("spec_drafts_total", 0.0)

    return {
        "round": round_name,
        "cacheState": "cold" if is_cold else "warm",
        "concurrency": concurrency,
        "singleMedianDecodeTps": round(statistics.median(r["decodeTps"] for r in single_samples), 2),
        "singleMedianE2ETps": round(statistics.median(r["e2eTps"] for r in single_samples), 2),
        "singleMedianTtftSec": round(statistics.median(r["ttftSec"] for r in single_samples), 4),
        "prefill4kPromptTokens": prefill_4k["promptTokens"],
        "prefill4kTtftSec": prefill_4k["ttftSec"],
        "prefill4kTps": prefill_4k["prefillTps"],
        "firstRequest": first_res,
        "singleSamples": single_samples,
        "concurrentWallSec": round(conc_wall_s, 3),
        "concurrentTotalTokens": conc_tokens,
        "concurrentTotalTps": conc_tps,
        "mathExact4386Passed": math_ok,
        "mathResult": {k: v for k, v in math_res.items() if k != "fullReasoning"},
        "thinkingObserved": thinking_seen,
        "toolCallPassed": tool_res["toolCallPassed"],
        "toolCallResult": tool_res,
        "multimodalCoexistencePassed": mm_ok,
        "multimodalResult": mm_res,
        "longContextResult": long_res,
        "prometheusDelta": metrics_delta,
        "speculativeAcceptRate": round(acc_toks / draft_toks, 4) if draft_toks > 0 else None,
        "speculativeMeanAcceptedLen": round((acc_toks / drafts) + 1.0, 3) if drafts > 0 else None,
    }


def write_summary_reports(results: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output_dir / "summary.csv"
    fieldnames = [
        "round",
        "cacheState",
        "serverReadySec",
        "singleMedianDecodeTps",
        "singleMedianE2ETps",
        "singleMedianTtftSec",
        "prefill4kTps",
        "prefill4kTtftSec",
        "concurrentTotalTps",
        "concurrentWallSec",
        "mathExact4386Passed",
        "toolCallPassed",
        "multimodalCoexistencePassed",
        "speculativeAcceptRate",
        "speculativeMeanAcceptedLen",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in results:
            w.writerow({k: row.get(k) for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18145/v1", help="OpenAI /v1 base URL")
    p.add_argument("--metrics-url", default="http://127.0.0.1:18145/metrics", help="Prometheus /metrics URL")
    p.add_argument("--model-id", default="qwen3.6-35b-a3b-nvfp4")
    p.add_argument("--round", required=True)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--skip-long", action="store_true")
    p.add_argument("--keep-thinking-perf", action="store_true")
    p.add_argument("--wait-timeout", type=int, default=1200)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ready_sec = wait_for_server(args.url, args.model_id, args.wait_timeout)
    result = run_benchmark_suite(
        base_url=args.url,
        metrics_url=args.metrics_url,
        model_id=args.model_id,
        round_name=args.round,
        is_cold=args.cold,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        run_long_prompt=not args.skip_long,
        thinking_off_perf=not args.keep_thinking_perf,
    )
    result["serverReadySec"] = round(ready_sec, 2)
    (out_dir / f"{args.round}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_file = out_dir / "summary.json"
    existing: list[dict[str, Any]] = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else []
    existing = [r for r in existing if r.get("round") != args.round]
    existing.append(result)
    write_summary_reports(existing, out_dir)
    print(json.dumps({k: result[k] for k in (
        "round", "cacheState", "serverReadySec", "singleMedianDecodeTps",
        "singleMedianE2ETps", "singleMedianTtftSec", "prefill4kTps", "prefill4kTtftSec",
        "concurrentTotalTps", "mathExact4386Passed", "toolCallPassed",
        "multimodalCoexistencePassed", "speculativeAcceptRate"
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
