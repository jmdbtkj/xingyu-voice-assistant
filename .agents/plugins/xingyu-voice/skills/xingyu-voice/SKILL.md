---
name: xingyu-voice
description: >-
  通过星语语音助手 MCP Server 使用本机离线语音播报 (Kokoro TTS)、增强离线语音听写 (Silero VAD + SenseVoice/Paraformer/FunASR-Nano) 以及 Windows 本地桌面操控工具。当用户希望朗读回复、通过麦克风语音输入、转写本地 WAV 音频或控制本机音乐/软件/音量时使用。
---

# 星语离线语音助手 MCP 使用指南

启用 `xingyu-voice` MCP Server 后，你可以直接调用以下工具与本机星语语音助手协同：

## 可用工具

1. `xingyu_get_status`
   - 检查星语桌面端是否运行、本地离线模型（KWS/VAD/ASR/TTS/LLM）是否就绪、当前 ASR 精度与延迟配置，以及 Antigravity 平台连接诊断。
2. `xingyu_speak`
   - 用本机离线 Kokoro 中文/双语 TTS 播报简短口语总结（若星语桌面端正在运行，会直接通过本地桥接 `127.0.0.1:18088` 播报，避免冲突）。
   - 播报前尽量将文本精简为自然口语，不含冗长代码或 Markdown 符号。
3. `xingyu_listen`
   - 打开本机麦克风聆听用户说一句话并返回增强识别文本（内置 80Hz 高通滤波、响度归一化与热词纠错，支持传入 `extra_hotwords` 临时强化专有名词识别）。
4. `xingyu_transcribe_wav`
   - 对本地 WAV 音频文件进行离线高精度语音转写，返回文本、语言、情绪/事件标签与耗时。
5. `xingyu_list_desktop_tools` / `xingyu_desktop_tool`
   - 列出并调用星语内置的 Windows 桌面操控工具（打开软件、QQ音乐点歌播控、调节系统音量、查显卡显存与温度、备忘录、倒计时提醒、查天气等）。
   - 涉及 `dangerous: true` 的工具（如关闭软件、睡眠/关机）必须先征得用户确认后再显式传入 `allow_dangerous: true`。
6. `xingyu_send_to_assistant`
   - 向运行中的星语桌面客户端发送消息或触发 `wake` / `pause` / `resume` / `interrupt` / `release_vram` 状态控制。
