# vtype — 简易流式语音输入法（Linux，默认本地离线识别）

按住热键说话，文字**实时**流入任意焦点输入框。专为"和 AI 顺畅对话"的场景设计，
在终端、浏览器、编辑器里都能用。

**默认引擎为本地 `tinyASR`**（INT4 纯 CPU 推理，模型约 48MB，普通话与英文共享词表可混说，
不联网、无需 GPU、无需 API Key）。也可切换为千问云端 `qwen3-asr-flash-realtime`，
或 `--engine auto` 让千问优先、断网自动切本地。

![演示](docs/demo.gif)

## 工作原理

仿照真实输入法的**预编辑 / 提交**模型：

- 说话时的中间结果（会自我修正的部分）只进内存，显示在屏幕底部的**悬浮预览窗**——
  多屏时自动跟随焦点窗口所在的显示器（取不到焦点时跟鼠标指针），你能实时看到识别和调整的过程
- 一句话定稿后才一次性粘贴进输入框，**只追加、不退格**，从机制上杜绝重复、错删、重叠

```
热键(evdev 全局监听，忽略 dotool 自身键盘) → arecord 录音 (16kHz)
   → 本地 tinyASR 常驻子进程（默认，CPU 本地推理）或 千问实时 ASR（--engine auto / qwen）
   ├─ 中间结果 → 悬浮预览窗 (tkinter, 不抢焦点，断线/换显示器自动重连)
   └─ 定稿句子 → 预览窗进程充当剪贴板属主 + dotool 模拟粘贴键 → 焦点输入框
   （注入前自动快照原剪贴板，结束后自动还原，兼容 Wayland 与 X11 会话）
```

## 环境要求

- Ubuntu 24.04+ / GNOME（Wayland 与 X11 会话均已适配；Wayland 为最初设计环境）
- Python 3.10+
- **默认本地 tinyASR 不需要 API Key、不联网**
- 仅当选用 `--engine qwen` 或 `--engine auto` 时需要阿里云百炼 API Key（`sk-` 开头，[开通地址](https://bailian.console.aliyun.com/)）

## 安装

一键安装（自动装系统依赖、编译 dotool、加用户组、建 venv、下载本地 tinyASR 模型与预编译运行库）：

```bash
git clone https://github.com/alisx/vtype.git && cd vtype
bash install.sh
```

本地模型与运行库下载在 `install.sh` 里由 `tinyasr_lab/setup_local.sh` 完成（幂等，可单独重跑）。
若单独下载预编译 `libtinyasr.so` 失败，会自动回退用 Rust cargo 从上游固定版本源码 + 本地补丁编译（需 Rust 1.85+）。

如果习惯自己动手，手动步骤如下：

```bash
# 1. 系统依赖
sudo apt install alsa-utils wl-clipboard git golang-go gcc libxkbcommon-dev scdoc python3-tk

# 2. dotool（Ubuntu 源里没有，从源码编译）
cd /tmp && git clone https://git.sr.ht/~geb/dotool
cd dotool && ./build.sh && sudo ./build.sh install

# 3. 把当前用户加入 input 组（热键监听和文字注入都需要），然后注销重新登录
sudo usermod -aG input $USER

# 4. 本项目 Python 依赖与本地识别组件
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash tinyasr_lab/setup_local.sh
```

## 使用

```bash
.venv/bin/python vtype.py                 # 默认纯本地 tinyASR：按住 ScrollLock 说话，松开出字
```

选项：

```bash
.venv/bin/python vtype.py --engine tinyasr   # 纯本地离线识别（默认），不需要 API Key、不联网
.venv/bin/python vtype.py --engine auto      # 千问优先；离线/连接失败/超时（默认4秒）/松手未就绪自动切本地 tinyASR
.venv/bin/python vtype.py --engine qwen      # 只用千问云端，连不上不切本地（需 DASHSCOPE_API_KEY）
.venv/bin/python vtype.py --hotwords "通义千问,GitHub" # 本地 tinyASR 热词（默认强度 --hotword-score 1.5）
.venv/bin/python vtype.py --cloud-ready-timeout 4.0  # auto 模式等待千问就绪秒数
.venv/bin/python vtype.py --key PAUSE        # 笔记本没有 ScrollLock 键时，用 Pause（Fn+P，点按一下开始、再按一下结束）
.venv/bin/python vtype.py --key SCROLLLOCK --key PAUSE   # 内外键盘都响应：可重复指定多个热键
.venv/bin/python vtype.py --key F9           # 换热键
.venv/bin/python vtype.py --paste-key ctrl+v # 个别应用不认 shift+insert 时用
.venv/bin/python vtype.py --test-injection   # 只测文字注入和预览窗（不用说话）
.venv/bin/python vtype.py --dry-run          # 只打印识别结果，不注入
.venv/bin/python vtype.py --debug            # 打印所有 ASR 事件和 SDK 日志
```

本地 tinyASR 细节与边界：

- 默认在启动后**后台预热本地识别子进程**（常驻约 80–100MB 内存备用），识别与热键主进程隔离；子进程若异常退出，下次按键自动重新拉起。
- `auto` 模式下连接千问期间录到的音频在本地队列缓存，切到 tinyASR 后从头补送，**连接失败期间的音频不会丢**；切到本地后忽略迟到的云端回调。
- 本地识别断句使用 tinyASR 自带 VAD/句尾检测（不同于云端的 `VAD_SILENCE_MS`）。长句 `open` 区域全上下文重解码偶发约 1 秒峰值，属模型工作机制。
- 热词基于浅融合 ContextGraph（已修复上游 C 接口不导出显式热词及中文 `▁` 前缀编码错误，见 `tinyasr_lab/`），强度建议 1.0~2.5；对声学距离极近的短同音词（如“千问”与“千万”）提升有限，清空热词参数即关闭。

## 开机自启（可选）

```bash
mkdir -p ~/.config/systemd/user
cp vtype.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now vtype

# 想改引擎参数（例如 --engine auto）可编辑 unit 的 ExecStart；云端 Key 可放 %h/.config/vtype/env
# 系统会话崩溃重登后服务也能自动跟随新的 DISPLAY，无需手动重启。
```

## 故障排查

| 现象 | 排查 |
|---|---|
| 按热键没反应 | `groups` 里确认有 `input`；确认已注销重登 |
| 识别正常但打不进字 | 换 `--paste-key`；终端里默认的 shift+insert 一般可用 |
| 提示本地组件缺失 | 运行 `bash tinyasr_lab/setup_local.sh` 补齐本地模型和 `libtinyasr.so` |
| 云端连接失败 | `auto` 模式自动切本地继续；`qwen` 模式检查网络及 `dashscope.aliyuncs.com` 连通性 |
| 断句太急/太慢 | 云端调 `vtype.py` 顶部的 `VAD_SILENCE_MS`（默认 4000ms）；本地 tinyASR 用自带句尾检测 |
| 看完整事件流 | `--debug`，或 `journalctl --user -u vtype -f` |

## 注意

- 与其他语音输入工具（如 VoxType）不要设同一个热键；本程序会排除 `dotool` 虚拟键盘防自触发
- 注入使用剪贴板中转（由内置预览窗进程充当剪贴板属主）；首次注入前自动快照剪贴板，
  会话结束自动还原（Wayland 用原生 `wl-copy` 防跨桥乱码；X11 用常驻 tk 属主/`xclip`）。
  文本完整还原；富文本退化为纯文本
- 隐私说明：默认 `--engine tinyasr` 语音完全在本机识别，不出本机；`--engine auto` 联网正常时会发到阿里云千问、断网时留本机；`--engine qwen` 始终发到阿里云

## 第三方组件与许可证

本项目代码以 MIT 许可证发布。本地识别使用上游 [tinyasr](https://github.com/dkaraush/tinyasr)（固定版本编译 + 本地补丁），上游 `LICENSE`、`Cargo.toml` 与 HuggingFace 模型卡标注为 Apache-2.0（上游 README 末尾有 GPLv3 表述，存在不一致，特此说明；模型权重文件不随本仓库 git 分发，由 `setup_local.sh` 直接从上游模型仓库下载）。上游许可证文本见 `tinyasr_lab/LICENSE.tinyasr`，本地补丁源码见 `tinyasr_lab/src_patches/`。VAD 使用 Silero VAD（MIT）。

## 关注作者

欢迎扫码关注我的公众号，一起交流：

<img src="docs/qrcode.jpg" width="150" alt="公众号二维码">

## License

MIT
