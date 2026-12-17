"""Optional resource profiling (memory, CPU, GPU) using only the standard library."""

import logging
import os
import resource
import shutil
import subprocess
import sys
import threading
import time

DEFAULT_INTERVAL = 10.0  # seconds between samples

LGR = logging.getLogger("GENERAL")

_RSS_SCALE = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes (macOS) vs KB (Linux)


def _current_rss_mb():
    """Return current resident memory in MB (Linux via /proc; otherwise peak RSS)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError):
        return None


def _peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _RSS_SCALE / 1e6


def _cpu_seconds():
    """CPU time (user+system) for this process and any finished child processes."""
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def _cupy_stats(device_id=None):
    """Memory stats via CuPy, only if cupy is already loaded (avoids creating a CUDA context)."""
    cp = sys.modules.get("cupy")
    if cp is None:
        return None
    try:
        dev = cp.cuda.Device(device_id) if device_id is not None else cp.cuda.Device()
        with dev:  # sampler thread's current device defaults to 0, so set it explicitly
            free, total = cp.cuda.runtime.memGetInfo()
            pool = cp.get_default_memory_pool()
            return (
                f"cupy gpu{dev.id}: device_used={(total - free) / 2**20:.0f}/"
                f"{total / 2**20:.0f}MiB "
                f"pool_used={pool.used_bytes() / 2**20:.0f}MiB "
                f"pool_cached={pool.total_bytes() / 2**20:.0f}MiB"
            )
    except Exception:  # cupy raises CUDARuntimeError, ImportError subclasses, etc.
        return None


def _nvidia_smi_utilization():
    """GPU utilization % via nvidia-smi (CuPy has no utilization API).

    None if unavailable.
    """
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return " ".join(
        f"smi_gpu{i.strip()}_util={u.strip()}%"
        for i, u in (line.split(",") for line in out.splitlines())
    )


def _gpu_stats(device_id=None):
    parts = [p for p in (_cupy_stats(device_id), _nvidia_smi_utilization()) if p]
    return " ".join(parts) if parts else None


class ResourceProfiler:
    """Background sampler that logs memory, CPU and GPU usage at a fixed interval."""

    def __init__(self, interval=DEFAULT_INTERVAL):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self._has_gpu = shutil.which("nvidia-smi") is not None
        self._gpu_device = None

    def _snapshot(self, label="sample"):
        now = time.monotonic()
        cpu = _cpu_seconds()
        dt = max(now - self._last_wall, 1e-6)
        # >100% means multiple cores are busy (e.g. threaded BLAS)
        cpu_pct = 100.0 * (cpu - self._last_cpu) / dt
        self._last_wall, self._last_cpu = now, cpu
        current_rss = _current_rss_mb()
        if current_rss is None:
            rss_msg = ""
        else:
            rss_msg = f"rss={_current_rss_mb():.0f}MB "
        msg = (
            f"[{label}] t={now - self._t0:.1f}s {rss_msg}"
            f"peak_rss={_peak_rss_mb():.0f}MB cpu={cpu_pct:.0f}%"
        )
        gpu = _gpu_stats(self._gpu_device)
        if gpu:
            msg += f" | {gpu}"
        LGR.info(msg)

    def _run(self):
        while not self._stop.wait(self.interval):
            self._snapshot()

    def mark(self, label):
        """Log an immediate snapshot tagged with a workflow stage name."""
        self._snapshot(label)

    def start(self):
        """Start the resource profiler in a background thread."""
        self._t0 = self._last_wall = time.monotonic()
        self._last_cpu = _cpu_seconds()
        if not self._has_gpu:
            LGR.info("No nvidia-smi found; GPU usage will not be logged")
        # Runs in the main thread, so this captures the device the workflow is using
        cp = sys.modules.get("cupy")
        if cp is not None:
            try:
                self._gpu_device = cp.cuda.Device().id
            except Exception:
                pass
            self._snapshot("start")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the resource profiler."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 1)
        self._snapshot("end")


class NullProfiler:
    """No-op stand-in so the workflow code needs no `if profiling:` branches."""

    def start(self):
        """Stand in if start() is called with profiling=False."""
        pass

    def stop(self):
        """Stand in if stop() is called with profiling=False."""
        pass

    def mark(self, label):
        """Stand in if mark() is called with profiling=False."""
        # Need to reference label so that linters don't complain about unused variable
        tmp = label  # noqa: F841
        pass


def get_profiler(enabled, interval=DEFAULT_INTERVAL):
    """Return a ResourceProfiler if enabled, else a NullProfiler."""
    return ResourceProfiler(interval) if enabled else NullProfiler()
