#!/usr/bin/env python3
"""High-speed multi-connection ModelScope downloader with resume and size verification.

Downloads Fast-RUA checkpoints and SAM3 weights directly from ModelScope (bypassing slow
proxies by default) using parallel HTTP Range streams for large files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request


API_FILES_URL = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=True"
RESOLVE_URL = "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"


class RateLimiter:
    """Thread-safe global byte-rate limiter (token bucket) to keep SSH responsive."""

    def __init__(self, max_mbps: float) -> None:
        self.rate = max_mbps * 1024 * 1024 if max_mbps > 0 else 0.0
        self.capacity = self.rate * 1.5 if self.rate > 0 else 0.0
        self.tokens = self.capacity
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def consume(self, nbytes: int) -> None:
        if self.rate <= 0 or nbytes <= 0:
            return
        while True:
            with self.lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self.last)
                self.last = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                if self.tokens >= nbytes:
                    self.tokens -= nbytes
                    return
                need = (nbytes - self.tokens) / self.rate
            time.sleep(min(need, 0.25))


def make_opener(use_proxy: bool) -> urllib.request.OpenerDirector:
    if use_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def list_repo_files(opener: urllib.request.OpenerDirector, repo: str) -> list[dict]:
    url = API_FILES_URL.format(repo=repo)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with opener.open(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("Code") != 200:
        raise RuntimeError(f"ModelScope API error for {repo}: {payload}")
    files = payload.get("Data", {}).get("Files", [])
    return [f for f in files if f.get("Type") == "blob"]


def download_chunk(
    opener: urllib.request.OpenerDirector,
    url: str,
    start: int,
    end: int,
    part_path: Path,
    limiter: RateLimiter,
    max_retries: int = 8,
) -> int:
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        return expected

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "curl/8.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            tmp_part = part_path.with_suffix(part_path.suffix + ".tmp")
            written = 0
            with opener.open(req, timeout=60) as resp, tmp_part.open("wb") as out:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                while True:
                    buf = resp.read(256 * 1024)
                    if not buf:
                        break
                    limiter.consume(len(buf))
                    out.write(buf)
                    written += len(buf)
            if written != expected:
                raise RuntimeError(f"Short read {written} != {expected}")
            tmp_part.replace(part_path)
            return written
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Chunk {start}-{end} failed after {max_retries} retries: {exc}") from exc
            time.sleep(min(10, attempt * 1.5))
    return 0


def download_file_parallel(
    opener: urllib.request.OpenerDirector,
    repo: str,
    rel_path: str,
    expected_size: int,
    dest: Path,
    workers: int,
    chunk_mb: int,
    limiter: RateLimiter,
) -> None:
    if dest.is_file() and expected_size > 0 and dest.stat().st_size == expected_size:
        print(f"[skip] {dest.name} ({expected_size / 1e9:.2f} GB) already complete", flush=True)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    quoted = urllib.parse.quote(rel_path, safe="/")
    url = RESOLVE_URL.format(repo=repo, path=quoted)
    t0 = time.monotonic()

    # Small files: single direct request
    chunk_bytes = chunk_mb * 1024 * 1024
    if expected_size <= chunk_bytes:
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        for attempt in range(1, 6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
                with opener.open(req, timeout=60) as resp, tmp.open("wb") as out:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        limiter.consume(len(buf))
                        out.write(buf)
                if expected_size > 0 and tmp.stat().st_size != expected_size:
                    raise RuntimeError(f"Size mismatch {tmp.stat().st_size} != {expected_size}")
                tmp.replace(dest)
                print(f"[done] {dest.name} ({tmp.stat().st_size if tmp.exists() else dest.stat().st_size} B) in {time.monotonic() - t0:.1f}s", flush=True)
                return
            except Exception as exc:
                if attempt == 5:
                    raise
                time.sleep(attempt * 2)
        return

    # Large files: split into parallel Range parts inside dest.parent/.parts_<name>/
    parts_dir = dest.parent / f".parts_{dest.name}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges: list[tuple[int, int, int, Path]] = []
    idx = 0
    pos = 0
    while pos < expected_size:
        end = min(expected_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end, parts_dir / f"part_{idx:05d}.bin"))
        pos = end + 1
        idx += 1

    print(
        f"[start] {dest.name} ({expected_size / 1e9:.2f} GB) in {len(ranges)} chunks ({workers} threads)",
        flush=True,
    )
    done_bytes = 0
    last_log = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(download_chunk, opener, url, s, e, p, limiter): (i, e - s + 1)
            for i, s, e, p in ranges
        }
        for fut in as_completed(futs):
            nbytes = fut.result()
            done_bytes += nbytes
            now = time.monotonic()
            if now - last_log >= 10.0 or done_bytes >= expected_size:
                dt = max(now - t0, 1e-3)
                mbps = done_bytes / (1024 * 1024) / dt
                pct = 100.0 * done_bytes / expected_size
                print(f"  {dest.name}: {pct:5.1f}% ({done_bytes / 1e9:.2f}/{expected_size / 1e9:.2f} GB) @ {mbps:.1f} MB/s", flush=True)
                last_log = now

    # Assemble sequentially and remove part dir
    tmp = dest.with_suffix(dest.suffix + ".assembling")
    with tmp.open("wb") as out:
        for _, _, _, part_path in ranges:
            with part_path.open("rb") as inp:
                while True:
                    buf = inp.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    if tmp.stat().st_size != expected_size:
        raise RuntimeError(f"Assembled size mismatch for {dest.name}: {tmp.stat().st_size} != {expected_size}")
    tmp.replace(dest)
    for _, _, _, part_path in ranges:
        part_path.unlink(missing_ok=True)
    parts_dir.rmdir()
    dt = max(time.monotonic() - t0, 1e-3)
    print(f"[done] {dest.name} ({expected_size / 1e9:.2f} GB) in {dt:.1f}s ({expected_size / (1024*1024) / dt:.1f} MB/s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="ModelScope repo id (e.g. haodong123/Fast-RUA-27B-RL)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination directory")
    ap.add_argument("--only-file", default="", help="Optional single file path in repo (e.g. sam3.pt)")
    ap.add_argument("--workers", type=int, default=16, help="Parallel Range workers (default: 16)")
    ap.add_argument("--chunk-mb", type=int, default=32, help="Chunk size in MiB (default: 32)")
    ap.add_argument("--max-mbps", type=float, default=0.0, help="Global speed cap in MiB/s (0 = unlimited)")
    ap.add_argument("--use-proxy", action="store_true", help="Keep HTTP(S)_PROXY instead of direct China CDN")
    args = ap.parse_args()

    opener = make_opener(args.use_proxy)
    limiter = RateLimiter(args.max_mbps)
    files = list_repo_files(opener, args.repo)
    if args.only_file:
        files = [f for f in files if f.get("Path") == args.only_file or f.get("Name") == args.only_file]
        if not files:
            raise SystemExit(f"File {args.only_file!r} not found in {args.repo}")

    # Download smaller config/tokenizer files first, then large safetensors/pt
    files.sort(key=lambda f: int(f.get("Size") or 0))
    total_gb = sum(int(f.get("Size") or 0) for f in files) / 1e9
    cap_str = f", cap={args.max_mbps:.1f} MiB/s" if args.max_mbps > 0 else ""
    print(f"[repo] {args.repo}: {len(files)} file(s), {total_gb:.2f} GB -> {args.out_dir} (workers={args.workers}{cap_str})", flush=True)
    for item in files:
        rel = item["Path"]
        size = int(item.get("Size") or 0)
        dest = args.out_dir / rel
        download_file_parallel(opener, args.repo, rel, size, dest, args.workers, args.chunk_mb, limiter)
    print(f"[complete] {args.repo} -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
