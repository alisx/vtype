# tinyasr 本地 ASR 子系统与网页测试工具

本目录包含两部分：
1. **vtype 生产使用的本地识别子系统**：`tinyasr.py`（ctypes 封装）+ `local_worker.py`（独立常驻子进程）+ `libtinyasr.so` + `models/`。
2. **独立网页实时测试工具**：`server.py` + `index.html`（浏览器麦克风测试、内置示例、文件流式与全上下文对比）。

## vtype 接入架构

- `vtype.py` 中的 `TinyAsrWorker` 通过管道二进制帧与子进程 `local_worker.py` 通信：每个热键会话带单调递增 `sid`，旧会话的迟到音频和事件自动忽略，互不串话。
- 模型在子进程里只加载一次常驻内存；主进程 `main()` 后台预热，按键秒开。
- 子进程隔离了上游 Rust `panic = "abort"`（若内联 ctypes 调用 panic 会直接杀掉主进程）；子进程崩溃或被杀后，下一次本地会话会自动拉起新进程。

准备运行库与模型（幂等）：

```bash
bash setup_local.sh
```

## 本地补丁与重新编译 `libtinyasr.so`

上游源码固定为 commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`（上游仓库 git 历史含约 2GB 对象，`rebuild_lib.sh` 用 GitHub Blob API 只下载所需源码文件，零外部 crate 依赖可离线编译）。上游 `Cargo.toml` 默认只产出 `rlib`/`staticlib`，构建脚本会改为 `cdylib` 产出 `libtinyasr.so`。

上游原版对中文热词有两个问题，本目录 `src_patches/` 中的 `ffi.rs` / `context.rs` 已修复：

1. **C API 未导出显式热词接口**：上游 C 接口 `tinyasr_session_set_context` 调 `set_context`（给聊天标题自动提词），`extract_phrases` 会静默丢弃少于 3 个字符的词（“千问”“获刑”等两字热词直接被扔）。补丁新增 `tinyasr_session_set_context_phrases` 和 `tinyasr_file_set_context_phrases`，转调 Rust 已有的 `set_context_phrases`（≥2 个 BPE token 即可）。
2. **中文热词 `▁` 前缀编码错误**：上游 `context.rs` 的 `encode_word` 写死加 SentencePiece `▁` 前缀，而 `zh` 词表里汉字是裸 token（如 `千` 为 1404，无 `▁千`），导致热词序列以空格 token `▁` 开头或编码为空，中文解码永远匹配不上。补丁让非拉丁开头的词优先按裸词编码，拉丁词先尝试 `▁` 再回退裸词。

重新编译并原子替换 `.so`（不中断已加载旧库的进程）：

```bash
bash rebuild_lib.sh            # 默认用 /tmp/tinyasr-src 缓存源码，不存在则按固定 commit 重新下载
```

## 热词实测结论与边界

- 支持逗号/换行分隔多个热词短语（如 `通义千问,GitHub`），短语内空格保留。
- 默认强度 `score=1.5`（建议 1.0~2.5；`score<=0` 在 Rust 内表示用默认 1.3，不代表关闭；留空热词文本才是关闭）。实测“获刑”（基线误听为“或行”）在 score 1.0~3.0 稳定纠正且不污染无关句子。
- 对发音极近的短同音词（如“千问”被听成“千万”），热词加分未必压过声学概率，属浅融合本身能力边界。

## 独立网页测试工具

```bash
# 需要 Python 环境装有 websockets（vtype 主程序本身不依赖 websockets）
python3 server.py
```

打开 **http://127.0.0.1:8765**：

- 点“开始录音”允许麦克风权限，直接测普通话、英文或中英混说。
- 参数可调：语言（`zh-Hans` / `zh-Hant`）、Beam、低 CPU 模式、热词（输入后约 0.5s 实时应用到当前会话，无需重开录音）。
- 可加载本地音频文件做流式模拟、与全上下文 `file` 接口结果对比；录音可回放/下载 16kHz WAV 核对收音。
- `samples/` 下的测试音频（`mix_zh_en.wav` 等）因 `*.wav` 规则不提交进 git；`index.html` 顶部的 `WS_PORT` 需与 `server.py --ws-port` 一致（默认 8766）。

## 许可证说明

- `libtinyasr.so` 上游代码的 `LICENSE` 文件与 `Cargo.toml` 均为 Apache-2.0，许可证文本见 `LICENSE.tinyasr`。
- 模型仓库 `TelegramMessenger/TinyASR` 的 HuggingFace 模型卡标注 `license: apache-2.0`，但上游 README 的 License 段落写有 GPLv3+，两处不一致。模型由 `setup_local.sh` 直接从上游模型仓库下载到本地，本仓库 git 不分发模型文件。
- Silero VAD（`silero_vad.onnx`）采用 MIT 许可证。
