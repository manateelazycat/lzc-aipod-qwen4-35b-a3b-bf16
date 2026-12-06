#!/usr/bin/env python3
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def resolve_oss_url(repo: str, rev: str, filepath: str) -> str:
    api = (
        f"https://modelscope.cn/api/v1/models/{repo}/repo"
        f"?Revision={urllib.parse.quote(rev)}&FilePath={urllib.parse.quote(filepath)}"
    )
    try:
        resp = OPENER.open(urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
        # Non-LFS small files return HTTP 200 directly from the ModelScope API!
        if resp.status == 200:
            return api
    except urllib.error.HTTPError as e:
        loc = e.headers.get("Location")
        if loc:
            return loc
    return f"https://modelscope.cn/models/{repo}/resolve/{urllib.parse.quote(rev)}/{urllib.parse.quote(filepath)}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    return h.hexdigest()


def download_file(
    repo: str,
    rev: str,
    filepath: str,
    expected_size: int,
    expected_sha: str,
    dest: str,
    workers: int = 32,
) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) == expected_size:
        if not expected_sha or sha256_file(dest) == expected_sha:
            print(f"[cached] {filepath} ({expected_size} B)", flush=True)
            return

    part = dest + ".part"
    if expected_size <= (8 << 20):
        url = resolve_oss_url(repo, rev, filepath)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            f.write(r.read())
        got_sha = sha256_file(part)
        if expected_sha and got_sha != expected_sha:
            os.remove(part)
            raise RuntimeError(f"SHA256 mismatch for {filepath}: {got_sha} != {expected_sha}")
        os.replace(part, dest)
        print(f"[verified-small] {filepath} ({expected_size} B)", flush=True)
        return

    chunk_size = 8 << 20
    num_chunks = max(1, (expected_size + chunk_size - 1) // chunk_size)
    lock = threading.Lock()
    state = {"url": resolve_oss_url(repo, rev, filepath), "done": 0, "bytes": 0, "t0": time.monotonic()}

    fd = os.open(part, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    os.ftruncate(fd, expected_size)

    def fetch_chunk(idx: int) -> None:
        start = idx * chunk_size
        end = min(expected_size - 1, start + chunk_size - 1)
        for attempt in range(8):
            with lock:
                url = state["url"]
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != (end - start + 1):
                    raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
                os.pwrite(fd, data, start)
                with lock:
                    state["done"] += 1
                    state["bytes"] += len(data)
                    if state["done"] % 16 == 0 or state["done"] == num_chunks:
                        dt = max(time.monotonic() - state["t0"], 1e-3)
                        mb = state["bytes"] / 1e6
                        tot_mb = expected_size / 1e6
                        print(f"[dl] {filepath}: {mb:.1f}/{tot_mb:.1f} MB ({mb/dt:.2f} MB/s)", flush=True)
                return
            except Exception as exc:
                if attempt >= 2:
                    try:
                        fresh = resolve_oss_url(repo, rev, filepath)
                        with lock:
                            state["url"] = fresh
                    except Exception:
                        pass
                if attempt == 7:
                    raise RuntimeError(f"chunk {idx} failed for {filepath}: {exc}")
                time.sleep(min(5, 0.5 * (attempt + 1)))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, num_chunks)) as ex:
            list(ex.map(fetch_chunk, range(num_chunks)))
        os.fsync(fd)
    finally:
        os.close(fd)

    got_sha = sha256_file(part)
    if expected_sha and got_sha != expected_sha:
        os.remove(part)
        raise RuntimeError(f"SHA256 mismatch for {filepath}: {got_sha} != {expected_sha}")
    os.replace(part, dest)
    print(f"[verified] {filepath} sha256={got_sha}", flush=True)


def main() -> None:
    spec = json.loads(sys.argv[1])
    repo = spec["repo"]
    rev = spec.get("revision", "master")
    out_dir = spec["outDir"]
    workers = int(spec.get("workers", 32))
    files = json.load(
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision={urllib.parse.quote(rev)}",
                headers={"User-Agent": "Mozilla/5.0"},
            ),
            timeout=20,
        )
    )["Data"]["Files"]
    only = set(spec.get("only", []))
    verified = []
    for f in files:
        if f.get("Type") == "tree":
            continue
        name = f["Path"] if f.get("Path") else f["Name"]
        if only and name not in only:
            continue
        dest = os.path.join(out_dir, name)
        download_file(repo, rev, name, int(f["Size"]), f.get("Sha256", ""), dest, workers=workers)
        verified.append({"path": name, "size": int(f["Size"]), "sha256": f.get("Sha256") or sha256_file(dest)})
    with open(os.path.join(out_dir, ".ms_verified.json"), "w") as fp:
        json.dump(verified, fp, indent=2)
    print("ALL_DOWNLOADED", len(verified), sum(x["size"] for x in verified), flush=True)


if __name__ == "__main__":
    main()
