#!/usr/bin/env python3
"""tinyasr 本地网页实时语音识别测试服务。

用法：
  python3 server.py                 # 打开 http://127.0.0.1:8765
  python3 server.py --threads 4 --beam 4

仅在本机回环地址监听；模型加载一次，多个浏览器标签页可各自开独立会话。
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from websockets.sync.server import serve as ws_serve

from tinyasr import TinyASR, words_text

BASE = Path(__file__).resolve().parent


def fresh_stats():
    return {
        "pushes": 0,
        "push_ms_sum": 0.0,
        "push_ms_max": 0.0,
        "push_ms_last": 0.0,
        "audio_sec": 0.0,
        "events": 0,
    }


def stats_public(st):
    p = st["pushes"]
    return {
        "pushes": p,
        "audio_sec": round(st["audio_sec"], 2),
        "avg_ms": round(st["push_ms_sum"] / p, 1) if p else 0.0,
        "max_ms": round(st["push_ms_max"], 1),
        "last_ms": round(st["push_ms_last"], 1),
    }


class App:
    def __init__(self, threads):
        t0 = time.time()
        self.engine = TinyASR(base_dir=BASE, threads=threads)
        print(
            f"[tinyasr] 模型已加载 ({self.engine.load_ms:.0f}ms): "
            f"version={self.engine.version} chunk={self.engine.chunk_ms}ms "
            f"langs={self.engine.langs} threads={threads}",
            flush=True,
        )
        self.file_lock = threading.Lock()

    def ws_handler(self, ws):
        sess = None
        pending_file = None
        st = fresh_stats()
        try:
            ws.send(json.dumps({
                "type": "hello",
                "version": self.engine.version,
                "chunk_ms": self.engine.chunk_ms,
                "langs": self.engine.langs,
                "threads": self.engine.threads,
            }, ensure_ascii=False))

            for msg in ws:
                if isinstance(msg, bytes):
                    if pending_file is not None:
                        meta = pending_file
                        pending_file = None
                        with self.file_lock:
                            words, ms = self.engine.transcribe_file(
                                msg, lang=meta.get("lang", "zh-Hans"),
                                beam=int(meta.get("beam", 4)),
                                context=meta.get("context", ""),
                                hotwords=meta.get("hotwords", ""),
                                ctx_score=float(meta.get("ctx_score") or 0.0),
                            )
                        dur = len(msg) / 64000.0
                        print(f"[file] {dur:.1f}s 音频全上下文耗时 {ms:.0f}ms: {words_text(words)}", flush=True)
                        ws.send(json.dumps({
                            "type": "file_result",
                            "text": words_text(words),
                            "ms": round(ms),
                            "audio_sec": round(dur, 2),
                        }, ensure_ascii=False))
                    elif sess is not None:
                        ev, ms = sess.push(msg)
                        st["pushes"] += 1
                        st["push_ms_sum"] += ms
                        st["push_ms_last"] = ms
                        st["push_ms_max"] = max(st["push_ms_max"], ms)
                        st["audio_sec"] += len(msg) / 64000.0
                        if ev:
                            for e in ev:
                                if e.get("type") == "commit":
                                    txt = words_text(e["words"])
                                    print(f"[session {sess.lang}] commit (+{ms:.0f}ms): {txt}", flush=True)
                            ws.send(json.dumps({
                                "type": "events", "ev": ev, "stats": stats_public(st),
                            }, ensure_ascii=False))
                        elif st["pushes"] % 25 == 0:
                            ws.send(json.dumps({"type": "stats", "stats": stats_public(st)}, ensure_ascii=False))
                else:
                    try:
                        d = json.loads(msg)
                    except Exception:
                        continue
                    t = d.get("type")
                    if t == "start":
                        if sess is not None:
                            sess.close()
                        sess = self.engine.session(
                            lang=d.get("lang", "zh-Hans"),
                            beam=int(d.get("beam", 4)),
                            low_cpu=bool(d.get("low_cpu", True)),
                            context=d.get("context", ""),
                            hotwords=d.get("hotwords", ""),
                            ctx_score=float(d.get("ctx_score") or 0.0),
                        )
                        st = fresh_stats()
                        print(f"[session] 开始 lang={sess.lang} beam={d.get('beam')} low_cpu={d.get('low_cpu')} hotwords={d.get('hotwords')!r} ctx_score={d.get('ctx_score')}", flush=True)
                        ws.send(json.dumps({"type": "started", "lang": sess.lang}, ensure_ascii=False))
                    elif t == "hotwords":
                        phrases = []
                        if sess is not None:
                            phrases = sess.set_hotwords(d.get("text", ""), float(d.get("score") or 0.0))
                            print(f"[session] 热词实时更新 score={d.get('score')}: {phrases}", flush=True)
                        ws.send(json.dumps({"type": "hotwords_applied", "phrases": phrases}, ensure_ascii=False))
                    elif t == "stop":
                        if sess is not None:
                            ev, ms = sess.finish()
                            print(f"[session] finish 耗时 {ms:.0f}ms, 事件数 {len(ev)}", flush=True)
                            sess.close()
                            sess = None
                            ws.send(json.dumps({
                                "type": "events", "ev": ev, "stats": stats_public(st),
                                "finish_ms": round(ms), "final": True,
                            }, ensure_ascii=False))
                        ws.send(json.dumps({"type": "stopped"}, ensure_ascii=False))
                    elif t == "file_begin":
                        pending_file = d
                    elif t == "ping":
                        ws.send(json.dumps({"type": "pong", "t": d.get("t")}))
        except Exception as e:
            # 浏览器直接关标签页/刷新会触发连接关闭异常，属正常情况
            if type(e).__name__ not in ("ConnectionClosedOK", "ConnectionClosedError"):
                print(f"[ws] 连接结束: {type(e).__name__}: {e}", flush=True)
        finally:
            if sess is not None:
                sess.close()


class HttpHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (BASE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/samples/mix_zh_en.wav":
            p = BASE / "samples" / "mix_zh_en.wav"
            if not p.exists():
                self.send_response(404)
                self.end_headers()
                return
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt, *args):
        pass


def main():
    p = argparse.ArgumentParser(description="tinyasr 本地网页实时识别测试")
    p.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    p.add_argument("--http-port", type=int, default=8765)
    p.add_argument("--ws-port", type=int, default=8766)
    p.add_argument("--threads", type=int, default=4, help="推理线程数，默认 4")
    args = p.parse_args()

    app = App(threads=args.threads)
    httpd = ThreadingHTTPServer((args.host, args.http_port), HttpHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    print(f"\n本地测试页面: http://{args.host}:{args.http_port}  (也可用 http://localhost:{args.http_port})", flush=True)
    print("请在浏览器中打开该地址并允许麦克风权限（页面与识别均完全在本机运行，音频不出本机）。\n", flush=True)

    with ws_serve(app.ws_handler, args.host, args.ws_port, max_size=64 * 1024 * 1024) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
