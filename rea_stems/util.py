"""rea-video 的 util.py 里声音分离用到的那几个函数，逐字抽出（上游 Apache-2.0，见 NOTICE）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _proxy_map() -> dict:
    """Proxy map for urllib, with the Windows "only NO_PROXY is set" case fixed.

    urllib's getproxies() is getproxies_environment() or getproxies_registry(). On Windows a user
    behind a system proxy usually exports NO_PROXY alone, so getproxies_environment() comes back as
    {'no': ...} — non-empty, hence truthy — and the registry is never consulted. Every download then
    dials out directly and fails behind a firewall instead of using the proxy the OS already has.
    """
    import urllib.request

    env = urllib.request.getproxies_environment()
    if os.name != "nt" or set(env) != {"no"}:
        return urllib.request.getproxies()
    try:
        registry = urllib.request.getproxies_registry()
    except Exception:  # pragma: no cover - registry lookups are best effort
        return env
    merged = dict(registry)
    merged.update(env)
    return merged


def fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Download url to dest. The timeout is per read, so a stalled connection raises instead of hanging the run.
    Every caller downloads a model, so $REA_MODELS_OFFLINE=1 refuses here, before any connection is tried."""
    if models_offline():
        raise OSError(f"REA_MODELS_OFFLINE=1 forbids downloading {url}; put the model in place beforehand")
    import shutil
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler(_proxy_map()))
    with opener.open(url, timeout=timeout) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, 1 << 20)


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


MAX_MODEL_THREADS = 8  # the ONNX models here stop getting faster past this, and would crowd out the picture analysis


def _usable_cpus() -> int:
    """Logical CPUs this process may run on (a container's or taskset's limit, where the OS reports one)."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def _fast_cores() -> int | None:
    """Cores that run a model thread at full speed: Apple silicon's performance cores (mixing in efficiency cores
    makes a model slower, not faster), else physical cores (a hyper-thread pair shares one core's arithmetic)."""
    import subprocess

    if sys.platform == "darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                n = int(subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=2).stdout.strip())
                if n > 0:
                    return n
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
        return None
    if sys.platform.startswith("linux"):
        try:
            cores, phys, core = set(), None, None
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                k, _, v = line.partition(":")
                k = k.strip()
                if k == "physical id":
                    phys = v.strip()
                elif k == "core id":
                    core = v.strip()
                elif not line.strip():
                    if core is not None:
                        cores.add((phys, core))
                    phys = core = None
            if core is not None:
                cores.add((phys, core))
            return len(cores) or None
        except OSError:
            return None
    return None


def ort_providers() -> list[str]:
    """ONNX Runtime execution providers for the sound-separation models: $REA_ORT_PROVIDERS (comma-separated, in
    order of preference, e.g. "CUDAExecutionProvider,CPUExecutionProvider" on a GPU host), else CPU only."""
    got = [p.strip() for p in os.getenv("REA_ORT_PROVIDERS", "").split(",") if p.strip()]
    return got or ["CPUExecutionProvider"]


def models_offline() -> bool:
    """$REA_MODELS_OFFLINE=1: the model files were put in place beforehand (e.g. baked into an image without internet
    access), so a missing or unreadable model is an error, never a download."""
    return os.getenv("REA_MODELS_OFFLINE", "").strip() == "1"


def model_threads() -> int:
    """Threads for each ONNX model (sound separation, OCR): $REA_VIDEO_THREADS if set, else this machine's full-speed
    cores, never more than the CPUs this process may use, at most MAX_MODEL_THREADS. More threads than that only make
    the models and the picture analysis fight over the same cores. (The thread count can move a model's output by
    ~1e-7, far below what a 16-bit file keeps.)"""
    env = os.getenv("REA_VIDEO_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    usable = _usable_cpus()
    fast = _fast_cores() or max(1, usable // 2)
    return max(1, min(fast, usable, MAX_MODEL_THREADS))

