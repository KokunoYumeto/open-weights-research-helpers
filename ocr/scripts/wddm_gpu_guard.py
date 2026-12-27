"""Mandatory Windows WDDM Shared Display-GPU Safety Guard for RTX 4080 SUPER (16,376 MiB).

Enforces the 26 Dec 2026 post-incident (nvlddmkm Event ID 153) safety rails on every local CUDA worker:
  1. Sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 BEFORE torch CUDA init.
  2. Lowers Windows process priority to BELOW_NORMAL_PRIORITY_CLASS (0x00004000) so dwm.exe and desktop apps never starve.
  3. Checks live nvidia-smi baseline VRAM and caps per-process CUDA memory via torch.cuda.set_per_process_memory_fraction()
     so total GPU VRAM stays <= 75% (~12.0-12.2 GiB) and leaves >= 4.0 GiB free for Windows WDDM + desktop/browsers.
  4. Provides wddm_yield(sec=0.08) for periodic short desktop yields between steps/batches.
"""
import ctypes
import os
import subprocess
import time

# Must be set before torch.cuda initializes the caching allocator
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def set_below_normal_priority() -> bool:
    if os.name != "nt":
        return False
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        return bool(k32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS))
    except Exception:
        return False


def query_live_vram_mib() -> tuple[int, int]:
    """Return (used_mib, total_mib) from nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        used_s, tot_s = [x.strip() for x in out.split(",")[:2]]
        return int(used_s), int(tot_s)
    except Exception:
        return 2500, 16376


def apply_wddm_guard(hard_worker_cap_mib: int = 9200, min_free_mib: int = 4100, max_total_frac: float = 0.75) -> dict:
    """Apply priority class + dynamic per-process CUDA VRAM ceiling. Call BEFORE moving any model to CUDA."""
    import torch

    prio_ok = set_below_normal_priority()
    used_mib, total_mib = query_live_vram_mib()
    # Hard total GPU ceiling: <= 75% AND leave >= 4.0 GiB (4100 MiB) free for WDDM desktop
    max_total_mib = min(int(total_mib * max_total_frac), total_mib - min_free_mib)
    headroom_mib = max_total_mib - used_mib
    if headroom_mib < 2500:
        raise RuntimeError(
            f"WDDM GUARD ABORT: Live GPU baseline {used_mib}/{total_mib} MiB leaves only {headroom_mib} MiB "
            f"below safe ceiling {max_total_mib} MiB (need >= 2500 MiB). Refusing to start CUDA worker."
        )
    worker_cap_mib = min(hard_worker_cap_mib, headroom_mib)
    frac = round(min(0.68, max(0.20, worker_cap_mib / float(total_mib))), 4)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    info = {
        "below_normal_priority": prio_ok,
        "baseline_used_mib": used_mib,
        "total_mib": total_mib,
        "safe_total_ceiling_mib": max_total_mib,
        "worker_cap_mib": worker_cap_mib,
        "memory_fraction": frac,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    print(
        f"[WDDM GUARD] prio_below_normal={prio_ok} | baseline={used_mib}/{total_mib} MiB | "
        f"worker_cap={worker_cap_mib} MiB (frac={frac:.3f}) | safe_total_ceiling={max_total_mib} MiB",
        flush=True,
    )
    return info


def wddm_yield(sec: float = 0.08, empty_cache: bool = False):
    """Brief yield so Windows DWM compositor never starves on the shared display GPU."""
    if empty_cache:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    time.sleep(sec)
