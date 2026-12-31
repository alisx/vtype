#!/usr/bin/env bash
# 准备 vtype 本地 tinyASR 所需的运行库与模型（可重复执行）：
#   models/zh.tzf          （简体中文/英文共享词表模型，解压后约 48MB）
#   models/silero_vad.onnx （内置 VAD 模型）
#   libtinyasr.so          （打过中文热词补丁的共享库，x86_64 优先下载 Release 预编译版，失败则源码编译）
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p models

RELEASE_TAG="${LOCAL_ASR_RELEASE_TAG:-v1.0.0}"
LIB_URL="${LOCAL_ASR_LIB_URL:-https://github.com/alisx/vtype/releases/download/${RELEASE_TAG}/libtinyasr.so}"
HF_BASE="${HF_ENDPOINT:-https://huggingface.co}/TelegramMessenger/TinyASR/resolve/main"
MIRROR_BASE="https://hf-mirror.com/TelegramMessenger/TinyASR/resolve/main"

fetch() {
  local out="$1"
  shift
  local urls=("$@")
  local last=$(( ${#urls[@]} - 1 ))
  local i url retry
  for i in "${!urls[@]}"; do
    url="${urls[$i]}"
    echo "  下载 $url"
    if [ "$i" -eq "$last" ]; then
      retry=2
    else
      retry=0  # 首选源连不上尽快换镜像，不原地多次等待
    fi
    if curl -fL --retry "$retry" --connect-timeout 5 --max-time 300 -o "$out" "$url"; then
      return 0
    fi
    echo "  该源失败，换下一个源..."
  done
  return 1
}

echo "==> 准备模型文件"
if [ ! -f models/zh.tzf ]; then
  fetch models/zh.tzf.gz "$HF_BASE/models/zh.tzf.gz" "$MIRROR_BASE/models/zh.tzf.gz"
  gunzip -f models/zh.tzf.gz
fi
if [ ! -f models/silero_vad.onnx ]; then
  fetch models/silero_vad.onnx.gz "$HF_BASE/models/silero_vad.onnx.gz" "$MIRROR_BASE/models/silero_vad.onnx.gz"
  gunzip -f models/silero_vad.onnx.gz
fi

check_lib() {
  # 传绝对路径：无斜杠的相对名会被 dlopen 当作系统库名搜索而找不到当前目录文件
  python3 - "$1" <<'PY'
import ctypes, os, sys
p = os.path.abspath(sys.argv[1])
try:
    lib = ctypes.CDLL(p)
    getattr(lib, "tinyasr_session_set_context_phrases")
    getattr(lib, "tinyasr_file_set_context_phrases")
except Exception as e:
    print(f"共享库校验未通过({p}): {e}", file=sys.stderr)
    sys.exit(1)
PY
}

echo "==> 准备 libtinyasr.so"
if [ -f libtinyasr.so ] && check_lib libtinyasr.so; then
  echo "  已有可用的本地共享库，跳过"
elif [ "$(uname -m)" = "x86_64" ] && curl -fL --retry 2 --connect-timeout 10 --max-time 120 -o libtinyasr.so.new "$LIB_URL" && check_lib libtinyasr.so.new; then
  mv -f libtinyasr.so.new libtinyasr.so
  echo "  已安装 Release 预编译共享库"
else
  rm -f libtinyasr.so.new
  echo "  预编译库不可用，回退本地 Rust 源码编译（需要 cargo/rustc 1.85+）"
  export PATH="$HOME/.cargo/bin:$PATH"
  bash "$HERE/rebuild_lib.sh"
  check_lib libtinyasr.so
fi

echo "本地 tinyASR 就绪：$(du -sh "$HERE/models" | cut -f1) 模型 + $(du -sh "$HERE/libtinyasr.so" | cut -f1) 共享库"
