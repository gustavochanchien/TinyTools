"""Polite shared GPU lock & civility guard for multi-agent TinyTools runs.

Guarantees two things on a shared desktop/server GPU (e.g., single RTX 4080 16 GB):
  1. Mutual exclusion between TinyTools agents via `fcntl.flock` on `/tmp/tinytools_gpu.lock`
     so no two agents ever train on the GPU simultaneously.
  2. Respect for other host processes (ComfyUI, Ollama, games, security-camera YOLO, etc.):
     before acquiring the GPU and optionally between epochs (`yield_if_busy()`), polls
     `nvidia-smi` to verify sufficient free VRAM and reasonable GPU headroom, backing off
     politely when external processes are heavily using the GPU.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import time
from typing import Iterator, Optional, Tuple

LOCK_PATH = "/tmp/tinytools_gpu.lock"


def query_gpu_stats() -> Optional[Tuple[int, int, int]]:
    """Return (used_mb, total_mb, util_pct) for GPU 0 via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [int(x.strip()) for x in first_line.split(",")]
        if len(parts) >= 3:
            return parts[0], parts[1], parts[2]
    except Exception:
        return None
    return None


def wait_for_gpu_headroom(
    min_free_mb: int = 4096,
    max_util_pct: int = 75,
    poll_sec: float = 5.0,
    max_wait_sec: float = 900.0,
    owner: str = "tinytools",
) -> bool:
    """Wait politely until at least `min_free_mb` VRAM is free and GPU util <= `max_util_pct`."""
    start = time.time()
    warned = False
    while True:
        stats = query_gpu_stats()
        if stats is None:
            return True
        used_mb, total_mb, util_pct = stats
        free_mb = total_mb - used_mb
        if free_mb >= min_free_mb and util_pct <= max_util_pct:
            if warned:
                print(
                    f"[gpu_guard:{owner}] GPU headroom restored "
                    f"(free={free_mb} MiB, util={util_pct}%). Resuming.",
                    flush=True,
                )
            return True
        elapsed = time.time() - start
        if elapsed >= max_wait_sec:
            print(
                f"[gpu_guard:{owner}] Timed out after {elapsed:.0f}s waiting for GPU headroom "
                f"(free={free_mb} MiB < {min_free_mb} MiB or util={util_pct}% > {max_util_pct}%).",
                flush=True,
            )
            return False
        if not warned:
            print(
                f"[gpu_guard:{owner}] GPU busy (free={free_mb} MiB, util={util_pct}%). "
                f"Waiting politely for other processes...",
                flush=True,
            )
            warned = True
        time.sleep(poll_sec)


@contextlib.contextmanager
def polite_gpu_slot(
    owner: str = "tinytools",
    min_free_mb: int = 4096,
    max_util_pct: int = 75,
    poll_sec: float = 5.0,
    max_wait_sec: float = 1800.0,
) -> Iterator[None]:
    """Acquire exclusive TinyTools GPU lock and wait for host GPU headroom.

    Also configures gentle PyTorch CUDA allocator settings and releases VRAM cleanly on exit.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lock_fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        # Try non-blocking lock first so we can log if another TinyTools agent has the GPU
        locked = False
        wait_start = time.time()
        logged_wait = False
        while not locked:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                if not logged_wait:
                    print(
                        f"[gpu_guard:{owner}] Waiting for another TinyTools agent to finish on GPU...",
                        flush=True,
                    )
                    logged_wait = True
                if time.time() - wait_start > max_wait_sec:
                    raise TimeoutError(
                        f"[gpu_guard:{owner}] Timed out waiting for GPU lock ({LOCK_PATH})"
                    )
                time.sleep(poll_sec)

        os.ftruncate(lock_fd, 0)
        os.lseek(lock_fd, 0, os.SEEK_SET)
        os.write(lock_fd, f"{owner} pid={os.getpid()} ts={int(time.time())}\n".encode("utf-8"))

        ok = wait_for_gpu_headroom(
            min_free_mb=min_free_mb,
            max_util_pct=max_util_pct,
            poll_sec=poll_sec,
            max_wait_sec=max_wait_sec,
            owner=owner,
        )
        if not ok:
            raise RuntimeError(f"[gpu_guard:{owner}] Insufficient GPU headroom to run safely.")

        stats = query_gpu_stats()
        if stats is not None:
            used_mb, total_mb, util_pct = stats
            print(
                f"[gpu_guard:{owner}] Acquired GPU slot "
                f"(free={total_mb - used_mb}/{total_mb} MiB, util={util_pct}%).",
                flush=True,
            )

        yield
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
        print(f"[gpu_guard:{owner}] Released GPU slot cleanly.", flush=True)


def check_yield_between_epochs(
    owner: str = "tinytools",
    min_free_mb: int = 2048,
    poll_sec: float = 5.0,
) -> None:
    """Call between training epochs; if host free VRAM drops critically, empty cache and pause."""
    stats = query_gpu_stats()
    if stats is None:
        return
    used_mb, total_mb, _ = stats
    free_mb = total_mb - used_mb
    if free_mb < min_free_mb:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(
            f"[gpu_guard:{owner}] Low free VRAM ({free_mb} MiB < {min_free_mb} MiB) between epochs; "
            f"pausing briefly for host processes...",
            flush=True,
        )
        wait_for_gpu_headroom(
            min_free_mb=min_free_mb,
            max_util_pct=95,
            poll_sec=poll_sec,
            max_wait_sec=300.0,
            owner=owner,
        )
