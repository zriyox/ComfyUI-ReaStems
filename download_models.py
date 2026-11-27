"""预下载两个声音模型并校验 SHA-256（部署后先跑一次，免得第一次执行节点时卡几分钟下模型）。

用法（在 ComfyUI 的 python 环境里）：
    python custom_nodes/ComfyUI-ReaStems/download_models.py [模型目录]
不给目录时用 REA_VIDEO_MODELS，再不行用 ComfyUI/models/rea_stems（按本文件位置推算）。
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1]).expanduser().resolve()
    elif os.getenv("REA_VIDEO_MODELS"):
        target = Path(os.environ["REA_VIDEO_MODELS"]).expanduser()
    else:
        target = HERE.parent.parent / "models" / "rea_stems"  # ComfyUI/custom_nodes/<本插件> → ComfyUI/models
    os.environ["REA_VIDEO_MODELS"] = str(target)
    sys.path.insert(0, str(HERE))
    from rea_stems import effects, stems

    for p in (stems.ensure_model(), effects.ensure_model()):
        print(f"ok {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
