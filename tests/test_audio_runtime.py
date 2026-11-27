"""不依赖 ComfyUI / torch 的部分：wav 互转、执行器选择、ffmpeg 解析。"""
import importlib.util
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

# 插件根目录有 __init__.py（会导入 ComfyUI 运行时），在 ComfyUI 外跑时可把本文件拷出去、用 REA_STEMS_ROOT 指回插件目录
ROOT = Path(os.getenv("REA_STEMS_ROOT") or Path(__file__).resolve().parents[1])


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


audio = _load("_audio")
runtime = _load("_runtime")


def test_wav_round_trip_keeps_channels_rate_and_samples(tmp_path):
    t = np.linspace(0, 1, 4410, dtype=np.float32)
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * t), -0.25 * np.ones_like(t)])
    audio.write_wav(stereo, 44100, tmp_path / "a.wav")
    back, rate = audio.read_wav(tmp_path / "a.wav")
    assert rate == 44100 and back.shape == stereo.shape
    assert np.max(np.abs(back - stereo)) < 1e-4  # 16 位量化误差以内


def test_out_of_range_samples_are_clipped_not_wrapped(tmp_path):
    audio.write_wav(np.array([[2.0, -2.0]], dtype=np.float32), 16000, tmp_path / "c.wav")
    back, _ = audio.read_wav(tmp_path / "c.wav")
    assert back[0, 0] > 0.99 and back[0, 1] < -0.99


def test_bad_shape_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        audio.write_wav(np.zeros(10, dtype=np.float32), 44100, tmp_path / "x.wav")


@pytest.mark.parametrize("device,available,gpu,expect", [
    ("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"], True, ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    ("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"], False, ["CPUExecutionProvider"]),  # 没 GPU 不碰 CUDA（会段错误）
    ("auto", ["CPUExecutionProvider"], True, ["CPUExecutionProvider"]),
    ("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"], True, ["CPUExecutionProvider"]),
    ("cuda", ["CPUExecutionProvider"], False, ["CUDAExecutionProvider", "CPUExecutionProvider"]),
])
def test_provider_choice(device, available, gpu, expect):
    assert runtime.providers_for(device, available, gpu) == expect


def test_configured_ffmpeg_must_be_executable(tmp_path):
    with pytest.raises(RuntimeError, match="REA_STEMS_FFMPEG_BIN"):
        runtime.resolve_ffmpeg_bin(str(tmp_path / "nope"), None)


def test_legacy_ffmpeg_is_used_and_put_first_on_path(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "ffmpeg"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.delenv("REA_STEMS_FFMPEG_BIN", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setattr(runtime, "LEGACY_FFMPEG_BIN", fake)
    assert runtime.ensure_ffmpeg_on_path() == fake
    assert os.environ["PATH"].split(os.pathsep)[0] == str(fake.parent)
