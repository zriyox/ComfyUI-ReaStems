"""ComfyUI-ReaStems：rea-video 的声音分离（原声 / 人声 / 配乐 / 音效）做成 ComfyUI 节点。

分离代码从 rea-video vendor 进 rea_stems/（stems.py、effects.py 原样），结果和 rea-video、SCF rea-stems 函数一致。
整条工作流只用本插件的节点（加载 / 分离 / 保存音频 / 保存文本），不依赖平台上可能没装的第三方节点。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

import folder_paths
from comfy_api.latest import ComfyExtension, io

from ._audio import read_wav, silent, write_wav
from ._runtime import configure, ensure_ffmpeg_on_path

STEM_NAMES = ("original", "vocals", "music", "effects")
TEXT_EXTENSIONS = ("json", "txt")
# 各轨真实格式（stems.py 写 44.1k 立体声，effects.py 写 48k 单声道），缺轨时补同格式的静音
STEM_FORMAT = {"original": (44100, 2), "vocals": (44100, 2), "music": (44100, 2), "effects": (48000, 1)}
_used = threading.local()


def _to_audio(samples: np.ndarray, rate: int) -> dict:
    return {"waveform": torch.from_numpy(np.ascontiguousarray(samples)).unsqueeze(0), "sample_rate": int(rate)}


def _from_audio(audio: dict) -> tuple[np.ndarray, int]:
    if audio is None or "waveform" not in audio:
        raise ValueError("输入不是 AUDIO（缺 waveform）")
    wave = audio["waveform"]
    if wave.ndim != 3 or wave.shape[0] < 1:
        raise ValueError(f"AUDIO waveform 应为 [B, C, T]，实际 {tuple(wave.shape)}")
    return wave[0].detach().float().cpu().numpy(), int(audio["sample_rate"])


def _is_gpu_oom(e: BaseException | str) -> bool:
    """onnxruntime CUDA 分不到显存时报 BFCArena "Failed to allocate memory"，也可能是 CUDA out of memory。"""
    msg = str(e).lower()
    return "failed to allocate memory" in msg or "out of memory" in msg


def _track_sessions() -> None:
    """记下 ONNX 会话真正用上的执行器：CUDA 加载失败时 onnxruntime 会静默退回 CPU。"""
    import onnxruntime as ort

    if getattr(ort.InferenceSession, "_rea_tracked", False):
        return
    base = ort.InferenceSession

    class Tracked(base):  # type: ignore[misc, valid-type]
        _rea_tracked = True

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            used = getattr(_used, "providers", None)
            if used is not None:
                used.extend(self.get_providers()[:1])

    ort.InferenceSession = Tracked


def _save_path(prefix: str, ext: str) -> tuple[Path, str, str]:
    out_dir = folder_paths.get_output_directory()
    full_dir, fname, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, out_dir)
    filename = f"{fname}_{counter:05d}_.{ext}"
    return Path(full_dir) / filename, filename, subfolder


def _is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _resolve_input_file(source: str) -> Path:
    """API 传来的路径不可信：只认 input 目录内的文件（解析软链后再判断），防止读到机器上别的文件。"""
    # 自己做 realpath + commonpath（同 ComfyUI 新版 folder_paths.is_within_directory），老版本 ComfyUI 没有那个函数
    try:
        input_dir = os.path.realpath(folder_paths.get_input_directory())
        raw = source if os.path.isabs(source) else os.path.join(input_dir, source)
        real = os.path.realpath(raw)
        inside = os.path.commonpath((input_dir, real)) == input_dir
    except ValueError:  # 路径里有 \0，或 Windows 上跨盘
        inside = False
    if not inside:
        raise ValueError(f"只允许 input 目录内的文件：{source}")
    candidate = Path(real)  # 后面读解析过的真实路径
    if not candidate.is_file():
        raise FileNotFoundError(f"找不到音频文件：{source}")
    return candidate


class ReaStemsLoadAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ReaStemsLoadAudio",
            display_name="ReaStems 加载音频（URL / 路径）",
            category="audio/rea_stems",
            description="从 http(s) 地址、本机路径或 ComfyUI input 目录里的文件名加载音频或视频的音轨，用 ffmpeg 解码。",
            inputs=[
                io.String.Input("source", default="", tooltip="http(s) 地址（如 COS 签名地址），或 input 目录下的文件（文件名或绝对路径，必须在 input 目录内）。视频也行，取第一条音轨。"),
                io.Int.Input("timeout_s", default=120, min=5, max=1800, tooltip="下载超时（秒）。"),
            ],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def fingerprint_inputs(cls, source: str, timeout_s: int = 120):
        """本地文件按 路径+修改时间+大小 判断要不要重跑（同名文件换了内容不吃旧缓存）；URL 按地址本身。"""
        source = (source or "").strip()
        if _is_url(source):
            return source
        try:
            st = _resolve_input_file(source).stat()
        except (OSError, ValueError):
            return source
        return f"{source}|{st.st_mtime_ns}|{st.st_size}"

    @classmethod
    def execute(cls, source: str, timeout_s: int = 120) -> io.NodeOutput:
        source = (source or "").strip()
        if not source:
            raise ValueError("source 为空")
        ffmpeg = ensure_ffmpeg_on_path()
        with tempfile.TemporaryDirectory(prefix="rea_stems_load_") as d:
            if _is_url(source):
                local = Path(d) / "download"
                with urllib.request.urlopen(source, timeout=timeout_s) as r, local.open("wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            else:
                local = _resolve_input_file(source)
            wav = Path(d) / "audio.wav"
            r = subprocess.run([str(ffmpeg), "-v", "error", "-y", "-i", str(local), "-vn", "-map", "0:a:0",
                                "-c:a", "pcm_s16le", str(wav)], capture_output=True, text=True)
            if r.returncode != 0 or not wav.is_file():
                raise RuntimeError(f"ffmpeg 解码失败（没有音轨或格式不支持）：{r.stderr.strip()[:300]}")
            samples, rate = read_wav(wav)
        return io.NodeOutput(_to_audio(samples, rate))


class ReaStemsSeparate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ReaStemsSeparate",
            display_name="ReaStems 声音分离（人声 / 配乐 / 音效）",
            category="audio/rea_stems",
            description="UVR MDX-Net Inst HQ3 分出人声和伴奏，BandIt v2 分出音效，并把音效从配乐里扣掉；和 rea-video 拆参考视频的结果一致。",
            inputs=[
                io.Audio.Input("audio"),
                io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto",
                               tooltip="auto：有 GPU 用 CUDA，没有用 CPU。"),
            ],
            outputs=[
                io.Audio.Output("original", display_name="原声"),
                io.Audio.Output("vocals", display_name="人声"),
                io.Audio.Output("music", display_name="配乐"),
                io.Audio.Output("effects", display_name="音效"),
                io.String.Output("summary", display_name="摘要JSON"),
            ],
        )

    @classmethod
    def execute(cls, audio: dict, device: str = "auto") -> io.NodeOutput:
        samples, rate = _from_audio(audio)
        ensure_ffmpeg_on_path()
        configured = configure(device)
        from .rea_stems.stems import extract_stems  # 环境变量定好之后再导入

        _track_sessions()
        with tempfile.TemporaryDirectory(prefix="rea_stems_") as d:
            work = Path(d)
            src = work / "in.wav"
            write_wav(samples, rate, src)
            _used.providers = []
            t0 = time.monotonic()
            oom_fallback = False
            try:
                try:
                    got = extract_stems(src, work)
                    # extract_stems 把主模型（UVR）的异常吃掉、返回 ok=False + reason，这种显存不够也要退回 CPU
                    if not got.get("ok") and _is_gpu_oom(got.get("reason", "")):
                        raise RuntimeError(got["reason"])
                except Exception as e:  # noqa: BLE001  只认显存不够这一种，其余照常抛
                    if "CUDAExecutionProvider" not in configured or not _is_gpu_oom(e):
                        raise
                    # GPU 和别的程序共用（实测：同机 vLLM 占满显存）时，CUDA 分不到显存就退回 CPU 重跑一次
                    oom_fallback = True
                    configured = configure("cpu")
                    _used.providers = []
                    got = extract_stems(src, work)
            finally:
                used, _used.providers = list(dict.fromkeys(_used.providers)), None
            took = round(time.monotonic() - t0, 2)
            outs, missing = [], []
            for name in STEM_NAMES:
                f = work / "stems" / f"{name}.wav"
                if f.is_file():
                    outs.append(_to_audio(*read_wav(f)))
                else:
                    missing.append(name)
                    outs.append(_to_audio(*silent(*STEM_FORMAT[name])))
        summary = {k: (Path(v).name if k in STEM_NAMES and isinstance(v, str) else v) for k, v in got.items()}
        gpu = torch.cuda.get_device_name(0) if "CUDAExecutionProvider" in used and torch.cuda.is_available() else None
        summary.update({"stems_missing": missing, "cuda_oom_fallback": oom_fallback, "separate_s": took, "providers_configured": configured, "ort_providers_used": used,
                        "gpu_model": gpu})
        return io.NodeOutput(*outs, json.dumps(summary, ensure_ascii=False))


class ReaStemsSaveAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ReaStemsSaveAudio",
            display_name="ReaStems 保存音频（wav）",
            category="audio/rea_stems",
            description="16 位 wav 写进 output 目录，ComfyUI / RunningHub API 可以取回。",
            inputs=[
                io.Audio.Input("audio"),
                io.String.Input("filename_prefix", default="rea_stems/stem"),
            ],
            is_output_node=True,
            outputs=[],
        )

    @classmethod
    def execute(cls, audio: dict, filename_prefix: str = "rea_stems/stem") -> io.NodeOutput:
        samples, rate = _from_audio(audio)
        path, filename, subfolder = _save_path(filename_prefix, "wav")
        write_wav(samples, rate, path)
        return io.NodeOutput(ui={"audio": [{"filename": filename, "subfolder": subfolder, "type": "output"}]})


class ReaStemsSaveText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ReaStemsSaveText",
            display_name="ReaStems 保存文本",
            category="audio/rea_stems",
            description="STRING 连线不会被 API 回传，写成 output 目录里的文件才能取回（接在摘要JSON后面）。",
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("filename_prefix", default="rea_stems/summary"),
                io.Combo.Input("extension", options=list(TEXT_EXTENSIONS), default="json"),
            ],
            is_output_node=True,
            outputs=[],
        )

    @classmethod
    def execute(cls, text: str, filename_prefix: str = "rea_stems/summary", extension: str = "json") -> io.NodeOutput:
        if extension not in TEXT_EXTENSIONS:  # API 能绕过下拉框传任意值，落盘前再校验
            raise ValueError(f"extension 只能是 {', '.join(TEXT_EXTENSIONS)}：{extension!r}")
        path, filename, subfolder = _save_path(filename_prefix, extension)
        path.write_text(text if isinstance(text, str) else str(text), encoding="utf-8")
        return io.NodeOutput(ui={"text": [text], "files": [{"filename": filename, "subfolder": subfolder, "type": "output"}]})


class ReaStemsExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ReaStemsLoadAudio, ReaStemsSeparate, ReaStemsSaveAudio, ReaStemsSaveText]


async def comfy_entrypoint() -> ReaStemsExtension:
    return ReaStemsExtension()
