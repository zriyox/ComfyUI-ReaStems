# ComfyUI-ReaStems

ComfyUI custom nodes that split a soundtrack into **original / vocals / music / effects** stems — the exact separation used by [rea-video](https://github.com/JuneYaooo/rea-video) for reference-video breakdown (UVR MDX-Net Inst HQ3 for vocals vs. accompaniment, BandIt v2 for the effects track, then effect hits are subtracted from the music stem).

声音分离 ComfyUI 节点：把一条音轨拆成 **原声 / 人声 / 配乐 / 音效** 四轨。分离代码原样取自 rea-video（UVR MDX-Net Inst HQ3 分人声和伴奏，BandIt v2 分音效，再把音效从配乐里扣掉），结果和 rea-video、腾讯云 SCF `rea-stems` 函数一致。整条工作流只用本插件的节点，不依赖其它第三方节点。

## Requirements / 依赖

| 依赖 | 说明 |
|---|---|
| ComfyUI | 带 `comfy_api.latest`（V3 节点接口）的版本 |
| Python 包 | `onnxruntime-gpu[cuda,cudnn]>=1.20,<2`（带 CUDA 12 / cuDNN 9 运行库，ComfyUI 的 torch 是 CUDA 13 时也能用 GPU；没显卡照样跑 CPU）；torch / numpy 用 ComfyUI 自带的 |
| ffmpeg | 系统命令：PATH、`~/ai/bin/ffmpeg`，或环境变量 `REA_STEMS_FFMPEG_BIN` 指定 |
| 模型 | `UVR-MDX-NET-Inst_HQ_3.onnx`（67 MB）、`bandit-v2-multi.onnx`（149 MB），放 `ComfyUI/models/rea_stems/`；首次运行自动下载并校验 SHA-256，也可先跑 `download_models.py` |

## Install / 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zriyox/ComfyUI-ReaStems
pip install -r ComfyUI-ReaStems/requirements.txt
python ComfyUI-ReaStems/download_models.py   # 可选：预下载模型
# 重启 ComfyUI，节点在 audio/rea_stems 分类下
```

## Nodes / 节点

| 节点 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `ReaStemsLoadAudio` 加载音频（URL / 路径） | `source`（http(s) 地址，或 input 目录内的文件：文件名或绝对路径）、`timeout_s` | AUDIO | 视频也可以，取第一条音轨；ffmpeg 解码。input 目录外的路径直接拒绝；本地文件改了内容会重新跑，不吃旧缓存 |
| `ReaStemsSeparate` 声音分离 | `audio`、`device`（auto / cuda / cpu） | 原声、人声、配乐、音效（AUDIO ×4）、摘要JSON（STRING） | 音频无声时四轨输出 0.1 秒静音，摘要 `ok=false` |
| `ReaStemsSaveAudio` 保存音频（wav） | `audio`、`filename_prefix` | — | 16 位 wav 写进 output 目录，API 可取回 |
| `ReaStemsSaveText` 保存文本 | `text`、`filename_prefix`、`extension` | — | STRING 连线不会被 API 回传，落成文件才能取回 |

摘要 JSON 字段：`ok`、`model`、`effects_model`、四轨文件名、`level_db`（各轨响度 dB），以及 `separate_s`（分离耗时）、`providers_configured`、`ort_providers_used`（ONNX 实际用上的执行器）、`gpu_model`。CUDA 加载失败时 onnxruntime 会静默退回 CPU，看 `ort_providers_used` 能发现。

## Workflow (API format) / 工作流

见 [`examples/rea_stems_api.json`](examples/rea_stems_api.json)：加载 → 分离 → 四个保存音频 + 保存摘要。

```jsonc
{
  "1": {"class_type": "ReaStemsLoadAudio", "inputs": {"source": "https://…/audio.flac", "timeout_s": 120}},
  "2": {"class_type": "ReaStemsSeparate",  "inputs": {"audio": ["1", 0], "device": "auto"}},
  "3": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["2", 0], "filename_prefix": "rea_stems/original"}},
  "4": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["2", 1], "filename_prefix": "rea_stems/vocals"}},
  "5": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["2", 2], "filename_prefix": "rea_stems/music"}},
  "6": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["2", 3], "filename_prefix": "rea_stems/effects"}},
  "7": {"class_type": "ReaStemsSaveText",  "inputs": {"text": ["2", 4], "filename_prefix": "rea_stems/summary", "extension": "json"}}
}
```

## Notes / 说明

- 显存：单条约 3.7 GB（T4 实测）。选了 CUDA 却分不到显存（GPU 被别的程序占着）时，自动退回 CPU 重跑一次，摘要 `cuda_oom_fallback=true`；其它错误照常报。CUDA 执行器只在 `device=auto` 且看得到 GPU 时启用——没有驱动的机器上初始化 CUDA 执行器会段错误。
- 速度（72 秒音频的分离耗时）：RTX 5070 Ti 5.2 秒（显存峰值 3.9 GB，含 ComfyUI 自身）；T4 约 22 秒；5070Ti 机器 CPU 71 秒；Mac CPU 80–110 秒。四轨响度和 rea-video 逐位一致。
- 测试：`tests/test_audio_runtime.py`（不需要 ComfyUI）；`tests/run_workflow.py <ComfyUI地址> <音频>` 对运行中的 ComfyUI 跑端到端。

## License

Apache-2.0。分离代码来自 rea-video（Apache-2.0），见 [NOTICE](NOTICE)。模型权重不随仓库分发：UVR 公共模型；BandIt v2 权重为 CC BY-SA 4.0。
