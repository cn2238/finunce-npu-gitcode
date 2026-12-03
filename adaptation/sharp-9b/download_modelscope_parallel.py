#!/usr/bin/env python3
"""Resumable parallel Range downloader for the Qwen3.5-9B ModelScope mirror."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests


FILES = [
    {
        "name": "model.safetensors-00001-of-00004.safetensors",
        "size": 5276436216,
        "sha256": "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
    },
    {
        "name": "model.safetensors-00002-of-00004.safetensors",
        "size": 5335161512,
        "sha256": "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
    },
    {
        "name": "model.safetensors-00003-of-00004.safetensors",
        "size": 5368717440,
        "sha256": "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
    },
    {
        "name": "model.safetensors-00004-of-00004.safetensors",
        "size": 3325995712,
        "sha256": "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
    },
]
BASE = "https://www.modelscope.cn/models/Qwen/Qwen3.5-9B/resolve/master/"


def get_chunk(url: str, start: int, end: int, path: Path, retries: int = 8) -> None:
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 180), stream=True) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} for {start}-{end}: {r.url[:160]}")
                content_range = r.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(f"bad Content-Range {content_range!r} for {start}-{end}")
                tmp = path.with_suffix(path.suffix + ".tmp")
                got = 0
                with tmp.open("wb") as f:
                    for block in r.iter_content(8 * 1024 * 1024):
                        if block:
                            f.write(block)
                            got += len(block)
                if got != expected:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"got {got}, expected {expected}")
                os.replace(tmp, path)
                return
        except Exception as exc:
            if attempt == retries:
                raise
            time.sleep(min(30, attempt * 2))
            print(f"retry chunk {start}-{end} attempt {attempt + 1}: {exc}", flush=True)


def download_file(root: Path, spec: dict, chunk_bytes: int, workers: int) -> None:
    name, size, expected_sha = spec["name"], spec["size"], spec["sha256"]
    output = root / name
    if output.exists() and output.stat().st_size == size:
        print(f"{name}: final size exists; verifying sha256", flush=True)
        h = hashlib.sha256()
        with output.open("rb") as f:
            for block in iter(lambda: f.read(32 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() == expected_sha:
            print(f"{name}: verified", flush=True)
            return
        print(f"{name}: sha mismatch; rebuilding", flush=True)
        output.unlink()
    part_root = root / ("." + name + ".parts")
    ranges = [(start, min(size - 1, start + chunk_bytes - 1)) for start in range(0, size, chunk_bytes)]
    print(f"{name}: {size / 1024**3:.2f} GiB, {len(ranges)} chunks, {workers} workers", flush=True)
    url = BASE + name
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(get_chunk, url, start, end, part_root / f"{i:06d}.part"): (i, start, end)
            for i, (start, end) in enumerate(ranges)
        }
        done = 0
        for future in concurrent.futures.as_completed(futures):
            i, start, end = futures[future]
            future.result()
            done += 1
            if done == 1 or done % 8 == 0 or done == len(ranges):
                print(f"{name}: chunks {done}/{len(ranges)}", flush=True)
    tmp = output.with_suffix(output.suffix + ".assembling")
    with tmp.open("wb") as out:
        for i, (start, end) in enumerate(ranges):
            part = part_root / f"{i:06d}.part"
            if part.stat().st_size != end - start + 1:
                raise RuntimeError(f"wrong part size {part}")
            with part.open("rb") as src:
                for block in iter(lambda: src.read(32 * 1024 * 1024), b""):
                    out.write(block)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"assembled size {tmp.stat().st_size}, expected {size}")
    os.replace(tmp, output)
    h = hashlib.sha256()
    with output.open("rb") as f:
        for block in iter(lambda: f.read(32 * 1024 * 1024), b""):
            h.update(block)
    actual = h.hexdigest()
    if actual != expected_sha:
        raise RuntimeError(f"sha mismatch for {name}: {actual} != {expected_sha}")
    print(f"{name}: downloaded and verified {actual}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk-mib", type=int, default=64)
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"source": BASE, "files": FILES}, indent=2) + "\n")
    for spec in FILES:
        download_file(args.root, spec, args.chunk_mib * 1024 * 1024, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
