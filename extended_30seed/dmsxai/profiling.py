"""
Environment reporting and CPU inference profiling.

environment_report() records the machine the results were produced on
(the submitted manuscript wrongly states Google Colab / NVIDIA A100; the
reported results were produced on a local CPU-only workstation). The same
profiling functions are reused later on the edge device.
"""

from __future__ import annotations

import gc
import os
import pickle
import platform
import shutil
import sys
import threading
import time
from importlib import metadata
from typing import Dict, Iterable

import numpy as np
import pandas as pd

PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "lightgbm",
    "xgboost", "catboost", "shap", "matplotlib", "joblib", "psutil",
]


def package_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def _cpu_brand() -> str:
    try:
        import cpuinfo  # py-cpuinfo
        return cpuinfo.get_cpu_info().get("brand_raw", "") or platform.processor()
    except Exception:
        return platform.processor() or "unknown"


def environment_report() -> Dict:
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / 1024 ** 3, 1)
        phys = psutil.cpu_count(logical=False)
        logical = psutil.cpu_count(logical=True)
        freq = psutil.cpu_freq()
        max_mhz = round(freq.max, 0) if freq and freq.max else None
    except Exception:
        ram_gb, phys, logical, max_mhz = None, None, os.cpu_count(), None
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu": _cpu_brand(),
        "physical_cores": phys,
        "logical_cores": logical,
        "cpu_max_mhz": max_mhz,
        "ram_gb": ram_gb,
        "nvidia_smi_present": shutil.which("nvidia-smi") is not None,
        "gpu_used_by_pipeline": False,  # no estimator is configured for GPU
        "python_executable": sys.executable,
        "packages": package_versions(),
    }


def model_size_bytes(model) -> int:
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def _rss_mb() -> float:
    import psutil
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


class _CpuSampler:
    """Samples process CPU utilisation (% of one core) in a background thread."""

    def __init__(self, interval: float = 0.1):
        import psutil
        self.proc = psutil.Process(os.getpid())
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.proc.cpu_percent(None)
        while not self._stop.is_set():
            time.sleep(self.interval)
            self.samples.append(self.proc.cpu_percent(None))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def inference_profile(model, X: pd.DataFrame, n_single: int = 2000,
                      batch_sizes: Iterable[int] = (64, 1024), repeats: int = 5,
                      warmup: int = 20, seed: int = 42) -> Dict:
    """
    CPU inference profile of a fitted model.

    single-sample latency : n_single calls with one row each (p50/p95/p99)
    batch latency         : mean over `repeats` calls per batch size
    full batch            : whole matrix at once
    memory                : model pickle size, RSS before/after, peak RSS delta
    CPU                   : mean / max process CPU% during the single-sample loop
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_single, len(X)), replace=False)
    rows = [X.iloc[[i]] for i in idx]

    gc.collect()
    rss_before = _rss_mb()
    for r in rows[:warmup]:
        _scores(model, r)

    lat = np.empty(len(rows))
    with _CpuSampler() as cpu:
        for k, r in enumerate(rows):
            t0 = time.perf_counter()
            _scores(model, r)
            lat[k] = time.perf_counter() - t0
    rss_after_single = _rss_mb()

    out = {
        "model_size_mb": model_size_bytes(model) / 1024 ** 2,
        "rss_before_mb": rss_before,
        "single_p50_ms": 1000 * float(np.percentile(lat, 50)),
        "single_p95_ms": 1000 * float(np.percentile(lat, 95)),
        "single_p99_ms": 1000 * float(np.percentile(lat, 99)),
        "single_mean_ms": 1000 * float(lat.mean()),
        "cpu_mean_pct": float(np.mean(cpu.samples)) if cpu.samples else float("nan"),
        "cpu_max_pct": float(np.max(cpu.samples)) if cpu.samples else float("nan"),
    }
    for b in batch_sizes:
        b = min(b, len(X))
        batch = X.iloc[:b]
        _scores(model, batch)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _scores(model, batch)
            times.append(time.perf_counter() - t0)
        out[f"batch{b}_ms"] = 1000 * float(np.mean(times))
        out[f"batch{b}_throughput_per_s"] = b / float(np.mean(times))
    t0 = time.perf_counter()
    _scores(model, X)
    full = time.perf_counter() - t0
    out["full_batch_s"] = full
    out["full_batch_us_per_sample"] = 1e6 * full / len(X)
    out["rss_after_mb"] = max(rss_after_single, _rss_mb())
    out["rss_delta_mb"] = out["rss_after_mb"] - rss_before
    return out
