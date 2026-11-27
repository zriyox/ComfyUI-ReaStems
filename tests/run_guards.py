"""端到端反例：对运行中的 ComfyUI 核对入参校验和缓存。

1. 加载音频给 input 目录外的路径、或 input 里指向外面的软链 → 执行报错，不读文件
2. 保存文本的 extension 传下拉框以外的值（API 能绕过下拉框）→ 被拒，output 目录外不出现文件
3. input 目录里同名文件换了内容 → 加载节点重新执行，不吃旧缓存

用法：python tests/run_guards.py <ComfyUI 地址> <input 目录里的音频文件名> <ComfyUI 的 input 目录> <ComfyUI 的 output 目录>
需要在 ComfyUI 那台机器上跑（要改 input 目录里的文件）。退出码：0 通过；1 不通过。
"""
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def submit(server: str, prompt: dict) -> tuple[str | None, dict]:
    """返回 (prompt_id, 响应)；提交阶段就被拒时 prompt_id 为 None。"""
    req = urllib.request.Request(server + "/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.load(r)
    except urllib.error.HTTPError as e:
        return None, json.loads(e.read().decode() or "{}")
    return body.get("prompt_id"), body


def wait(server: str, pid: str) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900:
        with urllib.request.urlopen(f"{server}/history/{pid}", timeout=30) as r:
            hist = json.load(r)
        if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
            return hist[pid]
        time.sleep(1)
    raise TimeoutError(pid)


def error_message(entry: dict) -> str:
    for kind, data in entry.get("status", {}).get("messages", []):
        if kind == "execution_error":
            return data.get("exception_message", "")
    return ""


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 1
    server, sample, input_dir, output_dir = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    problems = []

    # 1. input 目录外的路径
    pid, _ = submit(server, {"1": {"class_type": "ReaStemsLoadAudio", "inputs": {"source": "/etc/hostname", "timeout_s": 10}},
                             "2": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["1", 0], "filename_prefix": "rea_guard/x"}}})
    msg = error_message(wait(server, pid)) if pid else "提交被拒"
    print("1 越界路径：", msg[:120])
    if "只允许 input 目录内的文件" not in msg:
        problems.append(f"越界路径没被拒：{msg[:200]}")

    # 1b. input 目录里的软链指向目录外
    link = input_dir / f"guard_link_{uuid.uuid4().hex[:8]}.wav"
    link.symlink_to("/etc/hostname")
    try:
        pid, _ = submit(server, {"1": {"class_type": "ReaStemsLoadAudio", "inputs": {"source": link.name, "timeout_s": 10}},
                                 "2": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["1", 0], "filename_prefix": "rea_guard/x"}}})
        msg = error_message(wait(server, pid)) if pid else "提交被拒"
    finally:
        link.unlink(missing_ok=True)
    print("1b 软链越界：", msg[:120])
    if "只允许 input 目录内的文件" not in msg:
        problems.append(f"软链越界没被拒：{msg[:200]}")

    # 2. extension 越界
    marker = f"guard_{uuid.uuid4().hex[:8]}"
    pid, body = submit(server, {"1": {"class_type": "ReaStemsSaveText", "inputs": {
        "text": "x", "filename_prefix": marker, "extension": "../x"}}})
    msg = error_message(wait(server, pid)) if pid else json.dumps(body, ensure_ascii=False)
    print("2 非法扩展名：", msg[:120])
    if pid:  # 入队了：要由节点自己的校验拦下
        if "extension 只能是" not in msg:
            problems.append(f"非法扩展名没被拒：{msg[:200]}")
    elif "extension" not in msg:  # 提交阶段被 ComfyUI 核心拦下：原因必须是 extension
        problems.append(f"提交被拒但原因与 extension 无关：{msg[:200]}")
    if list(output_dir.parent.rglob(f"{marker}*")):
        problems.append("出现了这次写的文件（应一个都没有）")

    # 3. 同名文件换内容要重跑：第一次用样例，第二次换成 1 秒静音，对比输出时长
    name = f"{marker}.wav"
    target = input_dir / name
    shutil.copyfile(input_dir / sample, target)
    try:
        lengths = []
        for round_ in (1, 2):
            if round_ == 2:
                import wave
                with wave.open(str(target), "wb") as w:  # 换成 1 秒静音，修改时间和大小都会变
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 16000)
            pid, body = submit(server, {"1": {"class_type": "ReaStemsLoadAudio", "inputs": {"source": name, "timeout_s": 10}},
                                     "2": {"class_type": "ReaStemsSaveAudio", "inputs": {"audio": ["1", 0], "filename_prefix": f"rea_guard/{marker}"}}})
            if not pid:
                problems.append(f"第 {round_} 次提交被拒：{json.dumps(body, ensure_ascii=False)[:200]}")
                break
            entry = wait(server, pid)
            files = entry.get("outputs", {}).get("2", {}).get("audio", [])
            if not files:
                problems.append(f"第 {round_} 次没有输出：{error_message(entry)[:200]}")
                break
            out = output_dir / files[0]["subfolder"] / files[0]["filename"]
            lengths.append(out.stat().st_size)
        print("3 换内容前后输出大小：", lengths)
        if len(lengths) == 2 and lengths[0] == lengths[1]:
            problems.append("换了内容输出没变，吃了旧缓存")
    finally:
        target.unlink(missing_ok=True)
        shutil.rmtree(output_dir / "rea_guard", ignore_errors=True)

    for p in problems:
        print("不通过：", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
