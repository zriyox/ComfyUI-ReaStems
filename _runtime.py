"""运行环境：ffmpeg 在哪、模型放哪、ONNX 用哪个执行器。

vendor 进来的 rea_stems/ 代码直接调 `ffmpeg` 命令、从环境变量读模型目录和执行器，这里在调用前把这三样定好。
ComfyUI 一次只跑一个 prompt，进程级环境变量够用。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# 和 ComfyUI-SAM3-GreenScreen 一样：部分环境（如 RunningHub）的 ffmpeg 不在 PATH，放在 ~/ai/bin
LEGACY_FFMPEG_BIN = Path.home() / "ai" / "bin" / "ffmpeg"
MODELS_SUBDIR = "rea_stems"


def resolve_ffmpeg_bin(configured: str | None, legacy: Path | None) -> Path:
    """配置了 REA_STEMS_FFMPEG_BIN 就用它（不可执行直接报错，不悄悄换别的），否则 PATH，再否则旧位置。"""
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise RuntimeError(f"REA_STEMS_FFMPEG_BIN 不可执行: {candidate}")
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    if legacy is not None:
        candidate = Path(legacy).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("FFmpeg 不存在，请安装 ffmpeg 或配置 REA_STEMS_FFMPEG_BIN")


def ensure_ffmpeg_on_path() -> Path:
    """rea_stems 用裸命令 `ffmpeg`：把解析到的目录放到 PATH 最前面。"""
    ffmpeg = resolve_ffmpeg_bin(os.getenv("REA_STEMS_FFMPEG_BIN"), LEGACY_FFMPEG_BIN)
    parent = str(ffmpeg.parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if parts[:1] != [parent]:
        os.environ["PATH"] = os.pathsep.join([parent] + [p for p in parts if p != parent])
    return ffmpeg


def models_dir() -> Path:
    """REA_VIDEO_MODELS 设了就用它；否则 ComfyUI/models/rea_stems；不在 ComfyUI 里（单测、脚本）用 ~/.cache。"""
    env = os.getenv("REA_VIDEO_MODELS", "").strip()
    if env:
        return Path(env).expanduser()
    try:
        import folder_paths  # ComfyUI 运行时才有
    except ImportError:
        return Path.home() / ".cache" / "rea-video" / "models"
    return Path(folder_paths.models_dir) / MODELS_SUBDIR


def providers_for(device: str, available: list[str], gpu_present: bool) -> list[str]:
    """auto：有 CUDA 执行器且看得到 GPU 才用 CUDA（没驱动时初始化 CUDA 执行器会段错误，实测）；cuda：强制；cpu：只 CPU。"""
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if gpu_present and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _gpu_present() -> bool:
    try:
        import torch  # ComfyUI 自带
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def configure(device: str) -> list[str]:
    """定模型目录和执行器，写进 rea_stems 读的环境变量，返回选中的执行器列表。"""
    import onnxruntime as ort

    os.environ["REA_VIDEO_MODELS"] = str(models_dir())
    chosen = providers_for(device, ort.get_available_providers(), _gpu_present())
    if "CUDAExecutionProvider" in chosen:
        _preload_cuda_dlls(ort)
    os.environ["REA_ORT_PROVIDERS"] = ",".join(chosen)
    return chosen


_preloaded = False


def _preload_cuda_dlls(ort) -> None:
    """onnxruntime-gpu 是按 CUDA 12 + cuDNN 9 编的；ComfyUI 的 torch 可能是 CUDA 13（如 cu130），系统里没有 CUDA 12 的库。
    装了 nvidia-*-cu12 的 pip 包时，preload_dlls() 能把它们先载进来；载不了就算了，onnxruntime 会退回 CPU，
    摘要里的 ort_providers_used 能看出来。"""
    global _preloaded
    if _preloaded or not hasattr(ort, "preload_dlls"):
        return
    _preloaded = True
    try:
        ort.preload_dlls()
    except Exception:  # noqa: BLE001  预加载只是尽力而为
        pass
