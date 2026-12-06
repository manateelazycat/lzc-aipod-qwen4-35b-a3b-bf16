#!/usr/bin/env python3
import argparse, base64, concurrent.futures, json, struct, time, urllib.request, zlib

PROMPT_PROSE = "请用流畅自然的散文笔触写一篇关于秋夜山林与古寺钟声的随笔，描写风声、松影、月色与心境的变化，不少于600字。"
PROMPT_CODE = "Write a complete, self-contained Python implementation of a thread-safe LRU cache with TTL expiration, O(1) get/put operations using a doubly-linked list and hash map, detailed docstrings, and comprehensive unit tests."
WORDS = "harbor lantern meadow copper violet signal orchard granite ember willow canyon falcon thistle quarry lattice saffron tundra beacon marble juniper cobalt prairie delta summit glacier fern atlas kestrel".split()

def make_test_png_b64():
    w, h = 64, 64
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((0, 0, 255) if 24 <= y < 40 else (255, 0, 0))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")).decode("ascii")

def stream_chat(url, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or ""
            tc = delta.get("tool_calls") or []
            if c or r or tc:
                if t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                if tc:
                    tool_calls.extend(tc)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    comp_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    ttft = t_first - t0
    total_time = t_end - t0
    decode_time = max(t_end - t_first, 1e-6)
    decode_tps = (comp_tokens - 1) / decode_time if comp_tokens > 1 else comp_tokens / decode_time
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_time, 4),
        "decode_s": round(decode_time, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(comp_tokens / max(total_time, 1e-6), 2),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
    }

def run_decode_bench(url, model, prompt, concurrency, max_tokens=256):
    def one(_):
        return stream_chat(url, {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "ignore_eos": True,
        })
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(one, range(concurrency)))
    wall = time.perf_counter() - t0
    total_comp = sum(r["completion_tokens"] for r in results)
    avg_ttft = sum(r["ttft_s"] for r in results) / len(results)
    avg_stream_tps = sum(r["decode_tps"] for r in results) / len(results)
    agg_tps = total_comp / max(wall, 1e-6)
    return {
        "concurrency": concurrency,
        "total_tokens": total_comp,
        "wall_s": round(wall, 3),
        "avg_ttft_s": round(avg_ttft, 4),
        "per_stream_decode_tps": round(avg_stream_tps, 2),
        "agg_tps": round(agg_tps, 2),
    }

def run_prefill_bench(url, model, target_words):
    text = " ".join(WORDS[i % len(WORDS)] for i in range(target_words))
    prompt = f"Summarize the key theme of the following text in one short sentence:\n\n{text}"
    res = stream_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    pp_tps = res["prompt_tokens"] / max(res["ttft_s"], 1e-6)
    return {
        "prompt_tokens": res["prompt_tokens"],
        "ttft_s": res["ttft_s"],
        "prefill_tps": round(pp_tps, 1),
    }

def check_quality(url, model):
    # 1. Math
    r_math = stream_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": "What is 137 * 29? Reply with only the number."}],
        "max_tokens": 32, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    # 2. Vision
    b64 = make_test_png_b64()
    r_vis = stream_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What colors are in this image? Reply briefly."}
        ]}],
        "max_tokens": 48, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    # 3. Metrics
    metrics_txt = urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10).read().decode("utf-8", errors="replace")
    has_metrics = ("sglang:num_requests_total" in metrics_txt or "sglang:prompt_tokens_total" in metrics_txt or "aipod:" in metrics_txt)
    return {
        "math_ok": "3973" in r_math["content"],
        "math_out": r_math["content"].strip(),
        "vision_ok": len(r_vis["content"].strip()) > 0,
        "vision_out": r_vis["content"].strip()[:100],
        "metrics_ok": has_metrics,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="qwen4-35b-a3b-bf16")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Warmup
    _ = stream_chat(args.url, {
        "model": args.model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    })

    report = {"url": args.url, "model": args.model}
    report["quality"] = check_quality(args.url, args.model)
    report["code_c1"] = run_decode_bench(args.url, args.model, PROMPT_CODE, 1, 256)
    report["prose_c1"] = run_decode_bench(args.url, args.model, PROMPT_PROSE, 1, 256)
    report["code_c2"] = run_decode_bench(args.url, args.model, PROMPT_CODE, 2, 256)
    report["code_c4"] = run_decode_bench(args.url, args.model, PROMPT_CODE, 4, 256)
    report["pp_1k"] = run_prefill_bench(args.url, args.model, 800)
    report["pp_4k"] = run_prefill_bench(args.url, args.model, 3400)
    if not args.quick:
        report["pp_16k"] = run_prefill_bench(args.url, args.model, 13600)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
