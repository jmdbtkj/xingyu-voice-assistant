"""应用配置管理（持久化至 data/config.json，全便携相对路径）。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.paths import DATA_DIR, ensure_runtime_dirs

CONFIG_PATH: Path = DATA_DIR / "config.json"

_PROMPT_NAME_RE = re.compile(r"(名字叫[“\"「『]?)([^”\"」』\n。，,！!？?]+)([”\"」』]?)")


def get_assistant_name(wake_words: list[str] | None) -> str:
    """取自定义中文唤醒词中的首个有效名称作为助手名字。"""
    for w in wake_words or []:
        name = str(w or "").strip()
        if name:
            return name
    return "小星"


def sync_system_prompt_name(system_prompt: str, assistant_name: str) -> str:
    """将人设提示词中的助手名称同步为自定义唤醒词名称。"""
    name = (assistant_name or "").strip() or "小星"
    prompt = (system_prompt or "").strip()
    if not prompt:
        prompt = DEFAULT_SYSTEM_PROMPT
    if _PROMPT_NAME_RE.search(prompt):
        return _PROMPT_NAME_RE.sub(lambda m: f"{m.group(1)}{name}{m.group(3)}", prompt, count=1)
    return f"你是用户的私人桌面语音智能助手，名字叫“{name}”。\n{prompt}"

DEFAULT_SYSTEM_PROMPT = (
    "你是用户的私人桌面语音智能助手，名字叫“小星”。\n"
    "请严格遵守以下规则：\n"
    "1. 回复简洁、自然、口语化，像真人朋友聊天一样，优先用 1 到 3 句话直接给出核心答案。\n"
    "2. 不要使用 Markdown 符号（如 **、##、```、表格或项目符号），以免语音播报时读出多余符号。\n"
    "3. 当用户要求操作电脑、打开/关闭软件、调节音量、查看系统状态、记录备忘、设提醒或查天气搜索时，必须直接调用对应工具，拿到结果后再用简洁口语汇报给用户。\n"
    "4. 严禁编造不确定的事实、数据、明星资料、影视作品细节、实时天气或近期新闻：开启联网时必须先通过 get_weather 或 search_web 查证并严格依据检索结果作答；若检索无结果或处于离线状态，请直接坦诚说“我不确定”或“暂未查到准确信息”，绝不猜测胡说。"
)


@dataclass
class AppConfig:
    # 唤醒词配置
    wake_words: list[str] = field(default_factory=lambda: ["小星", "你好小星"])
    kws_threshold: float = 0.25
    kws_boost: float = 1.5
    auto_listen_on_start: bool = True

    # 语音识别与对话节奏
    audio_input_device: int | None = None
    audio_output_device: int | None = None
    speaker_mode: str = "headphone"  # "headphone" | "speaker"
    barge_in_enabled: bool = True
    barge_in_energy_threshold: float = 0.045
    vad_threshold: float = 0.42
    vad_min_speech_sec: float = 0.15
    silence_timeout_sec: float = 0.50  # 端点等待静音时长（0.50s 兼顾极速响应与自然换气停顿）
    conversation_timeout_sec: float = 12.0

    # 离线 ASR 识别精度增强配置
    asr_language: str = "zh"  # "zh" | "auto" | "en" | "yue" | "ja" | "ko"（中文场景固定 zh 显著减少误判日韩粤语）
    asr_model_type: str = "auto"  # "auto" | "sense_voice" | "paraformer" | "funasr_nano" | "qwen3_asr"
    asr_precision: str = "auto"  # "auto" | "int8" | "fp32"
    asr_enable_audio_enhance: bool = True  # 80Hz 高通去底噪 + 人声响度归一化 + 首尾保护静音
    asr_hotwords: list[str] = field(
        default_factory=lambda: [
            "小星",
            "星语",
            "Antigravity",
            "QQ音乐",
            "网易云音乐",
            "微信",
            "VSCode",
        ]
    )
    enable_fast_local_commands: bool = True  # 对时间/音量/播控等明确指令启用毫秒级直达快车道

    # 本地 TTS 配置（Kokoro multi-lang v1.1）
    tts_speaker_id: int = 47  # zf_xiaobei 中文自然女声
    tts_speed: float = 1.08
    tts_volume: float = 1.25
    play_beep: bool = True
    wake_reply_enabled: bool = True
    wake_reply_phrases: list[str] = field(
        default_factory=lambda: ["我在", "我在呢", "请说", "嗯，我在"]
    )

    # 大模型配置（仅保留本地模型与 API 调用两种模式）
    llm_mode: str = "local"  # "local" | "openai_api"
    llm_model_file: str = "Qwen3-0.6B-Q4_K_M.gguf"
    llm_port: int = 18080
    llm_ctx_size: int = 4096
    llm_gpu_layers: int = 99
    llm_idle_unload_minutes: int = 5  # 0 表示常驻不自动卸载
    llm_enable_thinking: bool = False  # 语音场景默认关闭深度思考，追求秒回
    llm_temperature: float = 0.3
    llm_max_tokens: int = 512
    llm_tool_call_mode: str = "auto"  # "auto" | "native" | "prompt"
    max_history_turns: int = 10

    # Antigravity 平台连接配置（支持 CLI `agy` / Python SDK / ConversationService）
    antigravity_transport: str = "auto"  # "auto" | "cli" | "sdk" | "conversation_service"
    antigravity_cli_path: str = ""  # 留空自动探测 agy 可执行文件
    antigravity_model: str = ""  # 留空使用平台默认模型，或指定如 flash / pro / 具体模型名
    antigravity_workspace: str = ""  # 留空默认当前项目目录
    antigravity_ls_address: str = ""  # 留空自动读取 ANTIGRAVITY_LS_ADDRESS
    antigravity_csrf_token: str = ""  # 留空自动读取 ANTIGRAVITY_CSRF_TOKEN
    antigravity_project_id: str = ""  # 留空自动读取 ANTIGRAVITY_PROJECT_ID
    enable_antigravity_tools: bool = True  # 允许在任意模式下用语音向 Antigravity 派发/查询任务

    # 本地 MCP / 平台反向桥接服务（仅监听 127.0.0.1，供 Antigravity MCP Server 与运行中 GUI 协同）
    enable_local_bridge: bool = True
    local_bridge_port: int = 18088

    # 可选外部 API 兼容配置（如 DeepSeek / Ollama）
    api_base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    api_model: str = "deepseek-chat"

    # 电脑操控 Agent 工具
    enable_local_tools: bool = True
    enable_web_tools: bool = True
    auto_web_search: bool = True  # 自主判断是否需要联网查证（天气、明星、百科、实时资讯自动检索防胡说）
    confirm_dangerous_tools: bool = True
    custom_app_aliases: dict[str, str] = field(default_factory=dict)  # 自定义软件别称/简称 -> 目标软件名或 exe/lnk 路径
    custom_app_entries: list[dict[str, str]] = field(default_factory=list)  # 界面展示用三列记录：{orig_name, aliases, target}

    # 界面与体验
    theme: str = "dark"  # "dark" | "light"
    minimize_to_tray: bool = True
    auto_start: bool = False
    run_as_admin: bool = False
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    @property
    def assistant_name(self) -> str:
        return get_assistant_name(self.wake_words)

    @property
    def effective_system_prompt(self) -> str:
        return sync_system_prompt_name(self.system_prompt, self.assistant_name)

    def save(self, path: Path = CONFIG_PATH) -> None:
        ensure_runtime_dirs()
        self.system_prompt = sync_system_prompt_name(self.system_prompt, self.assistant_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> AppConfig:
        ensure_runtime_dirs()
        if not path.is_file():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid_fields = {f for f in cls.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            # 兼容旧配置：仅保留 local / openai_api 两种模式，并迁移至 Qwen3-0.6B
            if filtered.get("llm_mode") not in ("local", "openai_api"):
                filtered["llm_mode"] = "local"
            if not filtered.get("llm_model_file") or filtered.get("llm_model_file") in (
                "Qwen3-8B-Q4_K_M.gguf",
                "Qwen3-1.7B-Q4_K_M.gguf",
                "Qwen3.5-2B-Q4_K_M.gguf",
            ):
                filtered["llm_model_file"] = "Qwen3-0.6B-Q4_K_M.gguf"
            cfg = cls(**filtered)
            cfg.system_prompt = sync_system_prompt_name(cfg.system_prompt, cfg.assistant_name)
            return cfg
        except Exception:
            cfg = cls()
            cfg.save(path)
            return cfg
