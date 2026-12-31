#!/usr/bin/env python3
"""vtype 本地 tinyASR 常驻子进程 worker（纯标准库 + ctypes，不依赖第三方包）。

通过 stdin/stdout 二进制协议通信，避免 tinyasr 的 panic="abort" 直接带走 vtype 主进程：
  输入帧：1 字节 tag + 4 字节大端长度 N + N 字节负载
    tag=b'J'：JSON 控制命令 {"cmd":"start","sid":...} / {"cmd":"finish","sid":...}
    tag=b'P'：8 字节大端 sid + float32 16kHz PCM 字节（非当前 sid 直接丢弃）
  输出：每行一条 JSON（stdout 专用协议，日志只写 stderr）
    {"type":"ready","langs":[...]}
    {"type":"started","sid":...,"lang":...}
    {"type":"update","sid":...,"commits":[...],"partial":...}
    {"type":"finished","sid":...,"commits":[...],"partial":...}
    {"type":"error","sid":...,"error":...}
"""
import json
import struct
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tinyasr import TinyASR, join_word_groups, words_text  # noqa: E402

SESSION_LOCK = threading.Lock()


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    eng = TinyASR(base_dir=HERE, threads=4)
    emit({"type": "ready", "langs": eng.langs})

    state = {"sess": None, "sid": None, "open": [], "tail": []}
    cur_sid = [None]

    def reset_open():
        state["open"] = []
        state["tail"] = []

    def collect(ev):
        commits = []
        for e in ev:
            if e["type"] == "commit":
                txt = words_text(e["words"])
                if txt:
                    commits.append(txt)
                reset_open()
            elif e["type"] == "partial":
                state["open"] = e.get("open", [])
                state["tail"] = e.get("tail", [])
        partial = join_word_groups(state["open"], state["tail"])
        return commits, partial

    last_partial = [""]

    stdin = sys.stdin.buffer
    while True:
        hdr = read_exact(stdin, 5)
        if hdr is None:
            break
        tag, n = hdr[0:1], struct.unpack("!I", hdr[1:5])[0]
        payload = read_exact(stdin, n)
        if payload is None:
            break

        if tag == b"J":
            try:
                cmd = json.loads(payload.decode("utf-8"))
            except Exception as e:
                emit({"type": "error", "error": f"JSON 解析失败: {e}"})
                continue
            action = cmd.get("cmd")
            sid = cmd.get("sid")

            if action == "start":
                with SESSION_LOCK:
                    if state["sess"] is not None:
                        try:
                            state["sess"].close()
                        except Exception:
                            pass
                    state["sess"] = None
                    reset_open()
                    last_partial[0] = ""
                    cur_sid[0] = sid
                    try:
                        sess = eng.session(
                            lang=cmd.get("lang") or "zh",
                            beam=int(cmd.get("beam") or 4),
                            low_cpu=bool(cmd.get("low_cpu", True)),
                            hotwords=cmd.get("hotwords") or "",
                            ctx_score=float(cmd.get("ctx_score") or 0.0),
                        )
                        state["sess"] = sess
                        state["sid"] = sid
                        emit({"type": "started", "sid": sid, "lang": sess.lang})
                    except Exception as e:
                        emit({"type": "error", "sid": sid, "error": str(e)})

            elif action == "finish":
                with SESSION_LOCK:
                    sess = state["sess"]
                    state["sess"] = None
                    if sess is not None:
                        try:
                            ev, _ms = sess.finish()
                            commits, partial = collect(ev)
                        except Exception as e:
                            commits, partial = [], join_word_groups(state["open"], state["tail"])
                            emit({"type": "finished", "sid": sid, "commits": commits, "partial": partial})
                            sess.close()
                            continue
                        sess.close()
                        emit({"type": "finished", "sid": sid, "commits": commits, "partial": partial})
                    else:
                        emit({"type": "finished", "sid": sid, "commits": [], "partial": ""})
                    reset_open()

        elif tag == b"P":
            if len(payload) < 8:
                continue
            sid = struct.unpack("!Q", payload[:8])[0]
            pcm = payload[8:]
            with SESSION_LOCK:
                sess = state["sess"]
                if sess is None or cur_sid[0] != sid:
                    continue
                try:
                    ev, _ms = sess.push(pcm)
                    commits, partial = collect(ev)
                except Exception as e:
                    emit({"type": "error", "sid": sid, "error": f"push 失败: {e}"})
                    continue
            if commits or partial != last_partial[0]:
                last_partial[0] = partial
                emit({"type": "update", "sid": sid, "commits": commits, "partial": partial})

    if state["sess"] is not None:
        state["sess"].close()


if __name__ == "__main__":
    main()
