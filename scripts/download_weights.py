#!/usr/bin/env python3
"""Download Web-VLA checkpoints from Hugging Face with resumable HTTP Range streaming."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
from huggingface_hub.utils import build_hf_headers
import requests

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        fd = f.fileno()
        read_bytes = 0
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            read_bytes += len(buf)
            if read_bytes % (64 * 1024 * 1024) == 0:
                _fadvise_dontneed(fd, 0, read_bytes)
        _fadvise_dontneed(fd, 0, 0)
    return h.hexdigest()


def _resolve_target_url(url: str, token: str | None) -> tuple[str, dict[str, str], int, str]:
    meta = get_hf_file_metadata(url=url, token=token)
    loc = meta.location or url
    same_host = urlparse(loc).netloc == urlparse(url).netloc
    headers = build_hf_headers(token=token) if same_host else {}
    etag = str(meta.etag or "").strip().strip('"')
    return loc, headers, int(meta.size), etag


def _download_range_slice(
    hub_url: str,
    token: str | None,
    target_url: str,
    auth_headers: dict[str, str],
    fd: int,
    start: int,
    end: int,
    max_retries: int = 12,
) -> int:
    """Download inclusive byte range [start, end] directly from CDN with Range resumption."""
    pos = start
    expected = end - start + 1
    attempt = 0
    cur_url = target_url
    cur_headers = auth_headers
    session = requests.Session()
    try:
        while pos <= end:
            headers = dict(cur_headers)
            headers["Range"] = f"bytes={pos}-{end}"
            try:
                with session.get(cur_url, headers=headers, stream=True, timeout=(20, 60)) as resp:
                    if resp.status_code in (401, 403) and cur_url != hub_url:
                        cur_url, cur_headers, _, _ = _resolve_target_url(hub_url, token)
                        raise RuntimeError(f"Refreshed expired CDN URL (HTTP {resp.status_code})")
                    if resp.status_code not in (200, 206):
                        resp.raise_for_status()
                    if resp.status_code == 200 and pos > 0:
                        raise RuntimeError(f"Server ignored Range header at offset {pos}")
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        rem = end - pos + 1
                        if len(chunk) > rem:
                            chunk = chunk[:rem]
                        written = 0
                        mv = memoryview(chunk)
                        while written < len(mv):
                            written += os.pwrite(fd, mv[written:], pos + written)
                        pos += len(mv)
                        if pos > end:
                            break
            except Exception as exc:
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(
                        f"Failed downloading slice [{start}, {end}] at offset {pos} after {max_retries} retries: {exc}"
                    ) from exc
                time.sleep(min(1.5 * attempt, 10.0))
        _fadvise_dontneed(fd, start, expected)
        return expected
    finally:
        session.close()


def _fetch_file(
    repo_id: str,
    remote_path: str,
    local_dst: Path,
    token: str | None,
    num_workers: int = 32,
    slice_mib: int = 16,
    verify_sha256: bool = False,
) -> None:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    hub_url = hf_hub_url(repo_id=repo_id, filename=remote_path, repo_type="model")
    target_url, auth_headers, total_size, etag = _resolve_target_url(hub_url, token)
    if local_dst.is_file() and local_dst.stat().st_size == total_size:
        if verify_sha256 and _SHA256_RE.match(etag):
            digest = _sha256_file(local_dst)
            if digest != etag:
                raise RuntimeError(f"SHA-256 mismatch for {local_dst}: expected {etag}, got {digest}")
            print(f"[download] {remote_path} verified SHA-256={digest} ({total_size / (1024**3):.3f} GiB)", flush=True)
        else:
            print(f"[download] {remote_path} already present ({total_size / (1024**3):.3f} GiB)", flush=True)
        return

    part_path = local_dst.with_suffix(local_dst.suffix + ".part")
    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    t0 = time.time()
    try:
        os.ftruncate(fd, total_size)
        if total_size == 0:
            pass
        elif total_size <= 8 * 1024 * 1024:
            _download_range_slice(hub_url, token, target_url, auth_headers, fd, 0, total_size - 1)
        else:
            slice_bytes = max(4, int(slice_mib)) * 1024 * 1024
            ranges = [
                (off, min(off + slice_bytes - 1, total_size - 1))
                for off in range(0, total_size, slice_bytes)
            ]
            done_bytes = 0
            next_report = 512 * 1024 * 1024
            lock = threading.Lock()
            workers = max(1, min(int(num_workers), len(ranges)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(_download_range_slice, hub_url, token, target_url, auth_headers, fd, s, e)
                    for s, e in ranges
                ]
                for fut in as_completed(futs):
                    got = fut.result()
                    with lock:
                        done_bytes += got
                        if done_bytes >= next_report or done_bytes == total_size:
                            dt = max(time.time() - t0, 1e-3)
                            mib_s = (done_bytes / (1024**2)) / dt
                            print(
                                f"[download] {remote_path}: {done_bytes / (1024**3):.2f} / "
                                f"{total_size / (1024**3):.2f} GiB ({100.0 * done_bytes / total_size:.1f}%, {mib_s:.1f} MiB/s)",
                                flush=True,
                            )
                            while next_report <= done_bytes:
                                next_report += 512 * 1024 * 1024
        os.fsync(fd)
        _fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)

    actual = part_path.stat().st_size
    if actual != total_size:
        raise RuntimeError(f"Size mismatch for {part_path}: expected {total_size}, got {actual}")
    part_path.replace(local_dst)
    if verify_sha256 and _SHA256_RE.match(etag):
        digest = _sha256_file(local_dst)
        if digest != etag:
            raise RuntimeError(f"SHA-256 mismatch for {local_dst}: expected {etag}, got {digest}")
    dt = max(time.time() - t0, 1e-3)
    print(
        f"[download] {remote_path} -> {local_dst} ({total_size / (1024**3):.3f} GiB in {dt:.1f}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Web-VLA checkpoints from Hugging Face")
    parser.add_argument("--repo-id", default=os.environ.get("WEBVLA_HF_REPO", "fffstrong/weights"))
    parser.add_argument("--output-dir", default="weights", help="Target directory for checkpoints")
    parser.add_argument(
        "--target",
        choices=["eval", "sft"],
        default="eval",
        help="eval: post-SFT checkpoint; sft: pre-SFT + post-SFT",
    )
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("WEBVLA_DOWNLOAD_WORKERS", "32")))
    parser.add_argument("--verify-sha256", action="store_true", help="Verify LFS SHA-256 digest against Hugging Face metadata")
    parser.add_argument("--download-vlm", action="store_true", help="Also pre-download google/paligemma2-3b-mix-224")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    out = Path(args.output_dir)
    if args.target in ("eval", "sft"):
        for rel in ("config.yaml", "dataset_statistics.json", "checkpoints/pytorch_model.pt"):
            _fetch_file(
                args.repo_id,
                f"sft_after/{rel}",
                out / "sft_after" / rel,
                args.token,
                num_workers=args.num_workers,
                verify_sha256=args.verify_sha256,
            )

    if args.target == "sft":
        _fetch_file(
            args.repo_id,
            "sft_before/pytorch_model.pt",
            out / "sft_before/pytorch_model.pt",
            args.token,
            num_workers=args.num_workers,
            verify_sha256=args.verify_sha256,
        )

    if args.download_vlm:
        vlm_dir = out / "paligemma2-3b-mix-224"
        snapshot_download(
            repo_id="google/paligemma2-3b-mix-224",
            local_dir=str(vlm_dir),
            token=args.token,
        )
        print(f"[download] google/paligemma2-3b-mix-224 -> {vlm_dir}", flush=True)


if __name__ == "__main__":
    main()
