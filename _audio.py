"""ComfyUI AUDIO（{"waveform": [B, C, T] float, "sample_rate": int}）和 16 位 wav 之间互转。

核心用 numpy 写，单测不需要 torch；节点里再转成 torch 张量。
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_wav(samples: np.ndarray, sample_rate: int, path: Path) -> None:
    """samples: [C, T] float（-1..1，超出截断），写成 16 位 PCM wav。"""
    if samples.ndim != 2 or samples.shape[0] < 1:
        raise ValueError(f"音频应为 [声道, 采样点]，实际 {samples.shape}")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(samples.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.T.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """读 16 位 PCM wav，返回 ([C, T] float32, 采样率)。"""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"只支持 16 位 wav：{path}")
        channels, rate, frames = w.getnchannels(), w.getframerate(), w.readframes(w.getnframes())
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, channels).T.copy(), rate


def silent(sample_rate: int = 44100, channels: int = 2) -> tuple[np.ndarray, int]:
    """拿不到某一轨（没有声音、音效模型没跑出来）时输出的 0.1 秒静音，保证下游节点有东西可接。"""
    return np.zeros((channels, sample_rate // 10), dtype=np.float32), sample_rate
