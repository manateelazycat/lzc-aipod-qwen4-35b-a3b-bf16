import json, sys, time, urllib.request, concurrent.futures

out_path = sys.argv[1]
URL = "http://127.0.0.1:30000/v1/chat/completions"
MODEL = "qwen4-35b-a3b-bf16"
PROMPTS = [
    "Write a complete C++20 lock-free ring buffer with atomic head/tail indices and cache-line padding.",
    "Implement a Python asyncio HTTP/1.1 connection pool with keep-alive, timeouts, and retry backoff.",
    "Write a Rust Red-Black tree implementation with insert, lookup, and in-order iterator.",
    "Implement a CUDA BF16 warp-level block reduction and matrix transpose kernel in C++.",
    "Write a Go Raft consensus state machine with AppendEntries, RequestVote, and log compaction.",
    "Implement a TypeScript B+ tree index with split, merge, and range scan operations.",
    "Write a C Linux epoll multi-threaded TCP echo server with graceful shutdown and SO_REUSEPORT.",
    "Implement a Python NumPy-only multi-head attention and RoPE layer with KV cache support.",
]

def one_req(prompt):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    out_toks = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "): continue
            data = line[6:]
            if data == "[DONE]": break
            obj = json.loads(data)
            if obj.get("usage") and obj["usage"].get("completion_tokens"):
                out_toks = obj["usage"]["completion_tokens"]
            ch = obj.get("choices") or []
            if ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
                if ttft is None:
                    ttft = time.perf_counter() - t0
    wall = time.perf_counter() - t0
    if out_toks == 0: out_toks = 256
    decode_s = max(wall - (ttft or 0.0), 1e-6)
    return out_toks, wall, ttft or wall, out_toks / decode_s

t_start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(one_req, PROMPTS))
wall_all = time.perf_counter() - t_start
tot_toks = sum(r[0] for r in results)
avg_ttft = sum(r[2] for r in results) / len(results)
avg_per_stream = sum(r[3] for r in results) / len(results)
c8 = {
    "concurrency": 8,
    "total_tokens": tot_toks,
    "wall_s": round(wall_all, 3),
    "avg_ttft_s": round(avg_ttft, 4),
    "per_stream_decode_tps": round(avg_per_stream, 2),
    "agg_tps": round(tot_toks / wall_all, 2),
}
d = json.load(open(out_path))
d["code_c8"] = c8
json.dump(d, open(out_path, "w"), indent=2)
print("C=8 RESULT:", json.dumps(c8, indent=2))
