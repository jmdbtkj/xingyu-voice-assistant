# 星语离线语音助手（Windows 全本地桌面版）

一款运行在 Windows 桌面端的**全本地离线语音智能助手**：无需外部安装 Python 或 Ollama，支持自定义任意中文唤醒词、连续多轮对话、随时开口打断、电脑本地操控 Agent 与一键释放显存。

## 核心特性

* **双向连接 Google Antigravity 平台（v1.1.0 新增）**：
  * **星语 → Antigravity**：内置 Antigravity 任务工具（支持官方 `agy` CLI、`google-antigravity` Python SDK 或本地 `ConversationService` Connect HTTP API），在本地离线模型与外部 API 模式下均可通过语音派发/查询 Antigravity 对话任务。
  * **Antigravity → 星语（MCP Server）**：内置零额外依赖的标准 Stdio MCP Server（`python -m app.mcp_server` / `scripts/run_mcp.bat` / `星语语音助手.exe --mcp`）与工作区插件 `.agents/plugins/xingyu-voice/`，并在星语桌面端内建 `127.0.0.1:18088` 协同桥接服务，让 Antigravity 直接调用离线语音播报、语音听写、WAV 转写与桌面控制工具。
* **自定义任意中文名字唤醒**：基于 `Sherpa-ONNX KWS + pypinyin`，在设置中直接输入任意中文名字（如 `小星`、`贾维斯`），无需训练即可热生效，内置重叠唤醒词防误切与防重复触发冷却。
* **纯离线超快高精度语音管线（0 显存占用）**：
  * 实时音频前处理：80Hz 矢量化高通滤波去底噪 + 人声活跃段响度归一化（AGC）+ 首尾静音防吞字 + 打断预缓冲防丢首字。
  * 人声端点检测：`Silero VAD v5`（默认静音端点缩短至 `0.65s`，可调 `0.35~2.0s`）。
  * 多架构离线语音识别：默认 `SenseVoice-Small (Int8)`（默认固定 `zh` 语言防日韩粤语误判 + `<|nospeech|>/<|BGM|>` 幻觉拦截 + 拼音同音热词纠错），同时支持按需切换 `SenseVoice FP32`、`Paraformer-zh`、`FunASR-Nano` 与 `Qwen3-ASR`（运行 `python scripts/download_assets.py --list` 查看可选高精度模型）。
  * 离线流式播报：`Kokoro multi-lang v1.1`（常驻音频输出流消除句间开关延迟 + `<15ms` 硬打断 + 首句加速切分）。
* **内置通义千问本地推理（免装 Ollama）**：
  * 内置 `llama.cpp (Vulkan)` + 极致轻量 `Qwen3-0.6B-Q4_K_M`（仅约 397MB，1GB 显存或纯 CPU 均可极速秒回）。
  * HTTP 长连接池复用 + 智能前缀窗流式放行 + 高频本地指令（音乐播控/音量/时间）毫秒直达快车道。
  * 支持**闲置自动释放显存**与**🎮 游戏免打扰一键清显存**，同时保留 OpenAI 兼容外部 API 调用模式。
* **随时说话打断（Barge-in）**：
  * 耳机模式：高灵敏度随时开口打断，并自动回放打断前 ~350ms 预缓冲音频防止首字被截断。
  * 外放音箱模式：延迟对齐全帧回声抑制（NLMS）+ 唤醒词/能量门控，避免 AI 自己打断自己。
* **电脑操控 Agent（Tool Calling）**：
  * **离线可用**：打开/关闭软件、调节系统音量/静音、查看 CPU/内存/电量/显卡显存与温度、本地备忘录、倒计时语音提醒、打开常用文件夹、锁屏/关屏（高危操作弹窗二次确认）。
  * **可选联网**：查实时天气、网页搜索、浏览器直达网站（断网自动优雅提示）。

## 快速启动（开发目录）

双击根目录的 `run.bat`，或在终端执行：

```powershell
.\.venv\Scripts\python.exe -m app.main
```

## 打包发给朋友（零前置配置）

```powershell
# 同时生成「全离线完整版」和「轻量在线初始化版」
.\.venv\Scripts\python.exe scripts\build_package.py --mode both
```

产物位于 `release/` 目录：
1. **`星语语音助手_全离线完整版`**：已含全部语音模型与千问 3-0.6B 模型，U 盘/网盘拷给朋友后双击 `星语语音助手.exe` 直接开聊，断网也能用。
2. **`星语语音助手_轻量版`**：体积极小，朋友首次打开会自动弹出图形化下载向导，一键从国内高速镜像拉取模型。
3. 如需经典「下一步」风格 `Setup.exe`，可用 Inno Setup 编译 `scripts/installer.iss`。
