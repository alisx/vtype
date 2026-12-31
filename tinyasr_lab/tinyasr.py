"""tinyasr 原生库的 Python ctypes 轻量封装（纯标准库）。

vtype 中由 local_worker.py 在独立常驻子进程里调用，与热键主进程隔离。
"""
import ctypes
import json
import time
from pathlib import Path


def words_text(words, prefix=""):
    """按官方规则拼接词序列：w.join=True 表示与前一个词之间不加空格（中文如此）。"""
    parts = []
    prev = prefix
    for i, w in enumerate(words):
        t = w["text"]
        if not prev and i == 0:
            parts.append(t)
        else:
            need_space = bool(prev) and not w.get("join", False) and not prev.endswith(" ")
            parts.append((" " if need_space else "") + t)
        prev = t
    return "".join(parts)


def normalize_hotwords(text):
    """把用户输入按换行/中英文逗号/顿号/分号拆成独立热词短语列表，保留短语内空格。"""
    import re
    parts = re.split(r"[\n,，、;；]+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


class TinySession:
    def __init__(self, engine, lang="zh", beam=4, low_cpu=False, context="", hotwords="", ctx_score=0.0):
        self.engine = engine
        self.lib = engine.lib
        err = ctypes.create_string_buffer(512)
        self.s = self.lib.tinyasr_session_new(
            engine.m, lang.encode("utf-8"), None, beam, 1 if low_cpu else 0, err, len(err)
        )
        if not self.s:
            msg = err.value.decode("utf-8", "replace")
            raise RuntimeError(f"tinyasr_session_new 失败 (lang={lang!r}): {msg}")
        self.lang = self.lib.tinyasr_session_lang(self.s).decode("utf-8")
        if context.strip():
            self.lib.tinyasr_session_set_context(
                self.s, context.encode("utf-8"), None, None, 0.0
            )
        if hotwords.strip():
            self.set_hotwords(hotwords, ctx_score)
        self._closed = False

    def set_hotwords(self, text, score=0.0):
        phrases = normalize_hotwords(text)
        joined = "\n".join(phrases)
        self.lib.tinyasr_session_set_context_phrases(
            self.s, joined.encode("utf-8"), float(score)
        )
        return phrases

    def push(self, pcm_f32_bytes):
        """输入 16kHz 单声道 little-endian float32 字节，返回 (events, 耗时ms)。"""
        n = len(pcm_f32_bytes) // 4
        if n == 0:
            return [], 0.0
        arr = (ctypes.c_float * n).from_buffer_copy(pcm_f32_bytes)
        t0 = time.perf_counter()
        raw = self.lib.tinyasr_session_push(self.s, arr, n)
        ms = (time.perf_counter() - t0) * 1000
        ev = json.loads(raw.decode("utf-8")) if raw else []
        return ev, ms

    def finish(self):
        t0 = time.perf_counter()
        raw = self.lib.tinyasr_session_finish(self.s)
        ms = (time.perf_counter() - t0) * 1000
        ev = json.loads(raw.decode("utf-8")) if raw else []
        return ev, ms

    def close(self):
        if not self._closed and self.s:
            self.lib.tinyasr_session_free(self.s)
            self.s = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class TinyASR:
    def __init__(self, base_dir=None, threads=4):
        base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.base = Path(base)
        lib = ctypes.CDLL(str(self.base / "libtinyasr.so"))
        self.lib = lib

        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_chunk_ms.argtypes = [ctypes.c_void_p]
        lib.tinyasr_chunk_ms.restype = ctypes.c_uint32
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_lang.restype = ctypes.c_char_p

        lib.tinyasr_session_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tinyasr_session_new.restype = ctypes.c_void_p
        lib.tinyasr_session_lang.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_lang.restype = ctypes.c_char_p
        lib.tinyasr_session_push.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.tinyasr_session_push.restype = ctypes.c_char_p
        lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_finish.restype = ctypes.c_char_p
        lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float
        ]
        lib.tinyasr_session_set_context_phrases.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float
        ]
        lib.tinyasr_session_set_context_phrases.restype = ctypes.c_int32
        lib.tinyasr_file_set_context_phrases.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float
        ]
        lib.tinyasr_file_set_context_phrases.restype = ctypes.c_int32

        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float
        ]

        err = ctypes.create_string_buffer(512)
        asr_p = str(self.base / "models" / "zh.tzf").encode("utf-8")
        vad_p = str(self.base / "models" / "silero_vad.onnx").encode("utf-8")
        t0 = time.perf_counter()
        self.m = lib.tinyasr_load_file(asr_p, vad_p, err, len(err))
        if not self.m:
            raise RuntimeError(f"模型加载失败: {err.value.decode('utf-8', 'replace')}")
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.threads = threads
        lib.tinyasr_set_threads(self.m, threads)
        self.version = lib.tinyasr_version()
        self.chunk_ms = lib.tinyasr_chunk_ms(self.m)
        self.langs = [
            lib.tinyasr_lang(self.m, i).decode("utf-8")
            for i in range(lib.tinyasr_lang_count(self.m))
        ]

    def session(self, lang="zh", beam=4, low_cpu=False, context="", hotwords="", ctx_score=0.0):
        return TinySession(self, lang=lang, beam=beam, low_cpu=low_cpu, context=context, hotwords=hotwords, ctx_score=ctx_score)

    def transcribe_file(self, pcm_f32_bytes, lang="zh", beam=4, context="", hotwords="", ctx_score=0.0):
        """全上下文文件模式（一次性/大块喂入，drain 所有分片），返回 (words, 耗时ms)。"""
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(self.m, lang.encode("utf-8"), beam, err, len(err))
        if not f:
            raise RuntimeError(f"tinyasr_file_new 失败: {err.value.decode('utf-8', 'replace')}")
        words = []
        t0 = time.perf_counter()
        try:
            if context.strip():
                self.lib.tinyasr_file_set_context(
                    f, context.encode("utf-8"), None, None, 0.0
                )
            phrases = normalize_hotwords(hotwords)
            if phrases:
                self.lib.tinyasr_file_set_context_phrases(
                    f, "\n".join(phrases).encode("utf-8"), float(ctx_score)
                )
            step = 16000 * 5 * 4
            for off in range(0, len(pcm_f32_bytes), step):
                chunk = pcm_f32_bytes[off:off + step]
                n = len(chunk) // 4
                arr = (ctypes.c_float * n).from_buffer_copy(chunk)
                self.lib.tinyasr_file_push(f, arr, n)
                while True:
                    raw = self.lib.tinyasr_file_next(f)
                    if not raw:
                        break
                    words.extend(json.loads(raw.decode("utf-8")))
            self.lib.tinyasr_file_finish(f)
            while True:
                raw = self.lib.tinyasr_file_next(f)
                if not raw:
                    break
                words.extend(json.loads(raw.decode("utf-8")))
        finally:
            self.lib.tinyasr_file_free(f)
        ms = (time.perf_counter() - t0) * 1000
        return words, ms


def join_word_groups(*groups):
    """拼接多组词（如 open + tail），组间若下一组首词非 join 则补空格。"""
    parts = []
    prev_last = None  # 上一个非空词字典
    nonempty = 0
    for g in groups:
        if not g:
            continue
        first = g[0]
        if nonempty > 0 and not first.get("join", False):
            parts.append(" ")
        parts.append(words_text(g))
        prev_last = g[-1]
        nonempty += 1
    return "".join(parts)
