# ComfyUI-ReaStems

Splits a soundtrack into four stems (original, vocals, music, effects) inside ComfyUI. The separation code is copied unchanged from [rea-video](https://github.com/JuneYaooo/rea-video), so you get the same stems rea-video produces when it breaks down a reference video.

把一条音轨拆成四轨：原声、人声、配乐、音效。

分离代码从 [rea-video](https://github.com/JuneYaooo/rea-video) 原样拷过来，没改一行：UVR MDX-Net Inst HQ3 把人声和伴奏分开，BandIt v2 单独抽出音效，最后再把音效从配乐里扣掉。所以同一段音频，这里拆出来的和 rea-video、我们腾讯云上的 `rea-stems` 函数拆出来的是同一份结果，各轨响度（`level_db`）对得上。

整条工作流只用本插件自带的 4 个节点。目标机器上缺哪个第三方节点包都不影响。

## 依赖

| 依赖 | 说明 |
|---|---|
| ComfyUI | 要有 `comfy_api.latest`（V3 节点接口） |
| Python 包 | `onnxruntime-gpu[cuda,cudnn]>=1.20,<2`。torch、numpy 用 ComfyUI 自带的 |
| ffmpeg | 系统命令。按顺序找：环境变量 `REA_STEMS_FFMPEG_BIN`、PATH、`~/ai/bin/ffmpeg` |
| 模型 | `UVR-MDX-NET-Inst_HQ_3.onnx`（67 MB）和 `bandit-v2-multi.onnx`（149 MB），放在 `ComfyUI/models/rea_stems/` |

`[cuda,cudnn]` 这个 extra 别省。onnxruntime-gpu 是按 CUDA 12 + cuDNN 9 编译的，而新版 ComfyUI 的 torch 可能是 CUDA 13（我们 5070 Ti 那台就是 cu130），系统里根本没有 CUDA 12 的库。带上 extra，pip 会把这些库一起装上，GPU 才用得起来。没有显卡也能照常跑，走 CPU。

模型不在仓库里。第一次执行分离节点时，会自动从原始发布地址下载，下完校验 SHA-256：UVR 模型来自 [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo)，BandIt 模型来自 [xuankhanh/MediaDownloader](https://github.com/xuankhanh/MediaDownloader) 的 release。运行环境连不上 GitHub 的话，先在能联网的机器上下好，再把两个文件拷进模型目录。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zriyox/ComfyUI-ReaStems
pip install -r ComfyUI-ReaStems/requirements.txt
python ComfyUI-ReaStems/download_models.py   # 可选，提前下模型，免得第一次跑卡几分钟
```

重启 ComfyUI，节点在 `audio/rea_stems` 分类下。

`download_models.py` 默认下到 `ComfyUI/models/rea_stems`（按插件所在位置推算）。如果 ComfyUI 启动时用 `--models-directory` 把模型目录放到了别处，就把那个目录作为参数传给它：`python download_models.py /data/comfyui/models/rea_stems`。

## 节点

| 节点 | 输入 | 输出 |
|---|---|---|
| `ReaStemsLoadAudio` 加载音频（URL / 路径） | `source`、`timeout_s` | AUDIO |
| `ReaStemsSeparate` 声音分离 | `audio`、`device`（auto / cuda / cpu） | 原声、人声、配乐、音效四路 AUDIO，加一个摘要 JSON（STRING） |
| `ReaStemsSaveAudio` 保存音频（wav） | `audio`、`filename_prefix` | 无，写文件 |
| `ReaStemsSaveText` 保存文本 | `text`、`filename_prefix`、`extension`（json / txt） | 无，写文件 |

### 加载音频

`source` 可以是 http(s) 地址（比如 COS 签名地址），也可以是 ComfyUI input 目录里的文件（写文件名，或者写绝对路径）。视频文件也行，取第一条音轨。

input 目录以外的路径会直接报错，指向目录外面的软链也一样。这是有意的：工作流能通过 API 提交，`source` 里写什么都有可能。

本地文件按路径、修改时间、大小算缓存，同名文件换了内容会重新加载。URL 只按地址字符串算缓存：同一个地址后面的文件换了，ComfyUI 不会知道。签名地址每次都不一样，所以不受影响。

### 声音分离

`device=auto` 时，onnxruntime 有 CUDA 执行器、torch 也看得到 GPU，才会用 CUDA，否则走 CPU。这个判断别去掉：在没有 NVIDIA 驱动的机器上初始化 CUDA 执行器，进程会直接段错误，我们在腾讯云上踩过。

选了 CUDA 却分不到显存的话（比如同一张卡上 vLLM 占了 13 GB），节点会自动换 CPU 重跑一次，摘要里记 `cuda_oom_fallback: true`。其它错误照常往外抛。

有两种情况拿不到完整的四轨：
- 音频短于 0.5 秒，或者根本没有声音：摘要 `ok: false, reason: "no audio"`，四路都输出 0.1 秒静音。
- 音效模型失败（rea-video 原代码会吞掉这个错误）：前三轨照常输出，音效那一路给 48 kHz 单声道的静音，摘要 `stems_missing: ["effects"]`。

各轨格式和 rea-video 一致：原声、人声、配乐是 44.1 kHz 立体声，音效是 48 kHz 单声道。

### 摘要 JSON

```json
{
  "ok": true,
  "model": "UVR-MDX-NET-Inst_HQ_3.onnx",
  "effects_model": "bandit-v2-multi.onnx",
  "original": "original.wav", "vocals": "vocals.wav", "music": "music.wav", "effects": "effects.wav",
  "level_db": {"mix": -28.1, "vocals": -52.5, "music": -28.2, "effects": -26.7},
  "stems_missing": [],
  "cuda_oom_fallback": false,
  "separate_s": 5.18,
  "providers_configured": ["CUDAExecutionProvider", "CPUExecutionProvider"],
  "ort_providers_used": ["CUDAExecutionProvider"],
  "gpu_model": "NVIDIA GeForce RTX 5070 Ti"
}
```

判断到底有没有用上 GPU，看 `ort_providers_used`，别看 `providers_configured`。CUDA 库加载失败时，onnxruntime 会悄悄退回 CPU，不报任何错。

为什么要有保存文本这个节点：ComfyUI 的 API 不会把 STRING 连线的值返回给调用方，只有写进 output 目录的文件才能取回来。摘要要拿到手，就得接一个保存文本节点。

## 工作流

[`examples/rea_stems_api.json`](examples/rea_stems_api.json) 是 API 格式的完整示例：加载、分离，再接四个保存音频和一个保存文本。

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

## 实测

用的是一段 72 秒的开箱视频音轨：

| 环境 | 分离耗时 | 显存 |
|---|---|---|
| RTX 5070 Ti，ComfyUI（torch cu130） | 5.2 秒 | 整卡峰值 3.9 GB，含 ComfyUI 自己占的 |
| Tesla T4，腾讯云 SCF（同一份代码） | 约 22 秒 | 单条约 3.7 GB |
| 5070 Ti 那台机器的 CPU | 71 秒 | 不用 |

GPU 比 CPU 快十几倍。如果卡是和别的服务共用的，就靠前面说的"分不到显存自动换 CPU"兜底：慢，但不会失败。

## 测试

| 文件 | 跑在哪 | 测什么 |
|---|---|---|
| `tests/test_audio_runtime.py` | 任何地方，不需要 ComfyUI | wav 读写、执行器怎么选、ffmpeg 怎么找 |
| `tests/run_workflow.py <ComfyUI地址> <音频> [device]` | 能访问 ComfyUI 的机器 | 提交示例工作流，检查四个 wav 和摘要 |
| `tests/run_guards.py <ComfyUI地址> <input里的音频文件名> <input目录> <output目录>` | ComfyUI 所在机器 | 越界路径和软链被拒、非法扩展名被拒、同名文件换内容会重新跑 |

插件根目录有 `__init__.py`，里面会导入 ComfyUI 的模块，所以 pytest 不能在仓库里直接收集测试。要在 ComfyUI 外面跑单测，把测试文件拷出去，再用 `REA_STEMS_ROOT` 指回插件目录：

```bash
cp tests/test_audio_runtime.py /tmp/ && REA_STEMS_ROOT=$PWD python -m pytest /tmp/test_audio_runtime.py
```

## License

Apache-2.0。`rea_stems/` 下的分离代码来自 rea-video（Apache-2.0），出处见 [NOTICE](NOTICE)。模型权重不随仓库分发：UVR 用的是公共模型；BandIt v2 权重是 CC BY-SA 4.0。
