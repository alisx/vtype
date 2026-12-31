#!/usr/bin/env bash
# 用上游源码 + 本地补丁重新编译 libtinyasr.so（零外部 crate 依赖，可离线编译）
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="${1:-/tmp/tinyasr-src}"
UPSTREAM_COMMIT="c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
export PATH="$HOME/.cargo/bin:$PATH"

if [ ! -f "$SRC_DIR/src/ffi.rs" ]; then
  echo "未找到 $SRC_DIR，正在通过 GitHub API 拉取上游固定版本源码 ($UPSTREAM_COMMIT)..."
  python3 - "$SRC_DIR" "$UPSTREAM_COMMIT" <<'PY'
import base64, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

src_dir, commit = sys.argv[1], sys.argv[2]
req = urllib.request.Request(
    f'https://api.github.com/repos/dkaraush/tinyasr/git/trees/{commit}?recursive=1',
    headers={'User-Agent': 'tinyasr-lab'})
with urllib.request.urlopen(req, timeout=20) as r:
    tree = json.load(r)['tree']

targets = [t for t in tree if t['type'] == 'blob' and (
    t['path'].startswith('src/') or t['path'].startswith('include/') or
    t['path'] in ('Cargo.toml', 'LICENSE'))]

def fetch(t):
    out = os.path.join(src_dir, t['path'])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    req = urllib.request.Request(
        f"https://api.github.com/repos/dkaraush/tinyasr/git/blobs/{t['sha']}",
        headers={'User-Agent': 'tinyasr-lab'})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = base64.b64decode(json.load(r)['content'])
    with open(out, 'wb') as f:
        f.write(raw)

with ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(fetch, targets))
PY
fi

# 应用本地补丁并开启 cdylib 动态库构建
cp "$HERE/src_patches/ffi.rs" "$SRC_DIR/src/ffi.rs"
cp "$HERE/src_patches/context.rs" "$SRC_DIR/src/context.rs"
sed -i 's/crate-type = \["rlib", "staticlib"\]/crate-type = ["rlib", "cdylib"]/' "$SRC_DIR/Cargo.toml"

cd "$SRC_DIR"
cargo build --release --offline --features c-api
cp target/release/libtinyasr.so "$HERE/libtinyasr.so.new"
mv -f "$HERE/libtinyasr.so.new" "$HERE/libtinyasr.so"
echo "已生成并安装: $HERE/libtinyasr.so"
