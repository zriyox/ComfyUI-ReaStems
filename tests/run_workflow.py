"""端到端：把 examples/rea_stems_api.json 提交给运行中的 ComfyUI，等完成，核对四个 wav 和摘要 JSON。

用法：python tests/run_workflow.py <ComfyUI 地址，如 http://127.0.0.1:8188> <音频 URL 或 ComfyUI 机器上的路径> [device]
退出码：0 通过；1 不通过（打印原因）。
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / "examples" / "rea_stems_api.json"
STEMS = ("original", "vocals", "music", "effects")


def _get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    server, source = sys.argv[1].rstrip("/"), sys.argv[2]
    device = sys.argv[3] if len(sys.argv) > 3 else "auto"
    prompt = json.loads(WORKFLOW.read_text())
    prompt["1"]["inputs"]["source"] = source
    prompt["2"]["inputs"]["device"] = device
    req = urllib.request.Request(server + "/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            submitted = json.load(r)
    except urllib.error.HTTPError as e:  # ComfyUI 拒收（节点没装、入参不对）时回 400 + node_errors
        print("提交被拒：", e.read().decode()[:2000])
        return 1
    if "prompt_id" not in submitted or submitted.get("node_errors"):
        print("提交被拒：", json.dumps(submitted, ensure_ascii=False)[:2000])
        return 1
    pid = submitted["prompt_id"]
    t0 = time.monotonic()
    while True:
        hist = _get(f"{server}/history/{pid}")
        if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
            break
        if time.monotonic() - t0 > 1800:
            print("超时：30 分钟没跑完")
            return 1
        time.sleep(2)
    entry = hist[pid]
    status = entry.get("status", {})
    wall = round(time.monotonic() - t0, 1)
    if status.get("status_str") != "success":
        print("失败：", json.dumps(status, ensure_ascii=False)[:2000])
        return 1
    outputs = entry.get("outputs", {})
    problems = []
    for node, stem in zip(("3", "4", "5", "6"), STEMS):
        files = outputs.get(node, {}).get("audio", [])
        if len(files) != 1 or not files[0]["filename"].endswith(".wav"):
            problems.append(f"{stem} 没有输出 wav：{files}")
    texts = outputs.get("7", {}).get("text", [])
    summary = json.loads(texts[0]) if texts else {}
    if not summary.get("ok"):
        problems.append(f"摘要 ok 不是 true：{summary}")
    if summary.get("effects") != "effects.wav":
        problems.append("摘要里没有音效轨")
    for f in outputs.get("3", {}).get("audio", [])[:1]:  # 下载原声确认是能读的 wav
        q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f["subfolder"], "type": f["type"]})
        with urllib.request.urlopen(f"{server}/view?{q}", timeout=60) as r:
            if r.read(4) != b"RIFF":
                problems.append("原声文件不是 wav")
    print(json.dumps({"wall_s": wall, "summary": summary}, ensure_ascii=False))
    for p in problems:
        print("不通过：", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
