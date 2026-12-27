"""Google Antigravity 平台连接桥接层。

提供三条官方文档支持的标准化接入通道：
1. Antigravity CLI (`agy`) 无头流式模式 (`-p ... --output-format stream-json --conversation <id>`)
   - 直接复用本机已登录的 Antigravity 账号，无需额外 API Key，支持实时逐字流式播报与多轮上下文。
2. Antigravity Python SDK (`google-antigravity`)
   - 若用户已安装 `pip install google-antigravity`，复用常驻异步 Agent 会话实现极速流式对话。
3. Antigravity ConversationService (Connect HTTP+JSON API)
   - 连接本机运行中的 Antigravity Language Server (`ANTIGRAVITY_LS_ADDRESS` + `ANTIGRAVITY_CSRF_TOKEN`)，
     支持在 Antigravity 2.0 / IDE 界面中实时创建、查询、管理对话并追踪执行状态。
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import httpx

from app.config import AppConfig
from app.diagnostics import write_app_log
from app.paths import BASE_DIR


def _log(msg: str) -> None:
    write_app_log("ANTIGRAVITY", msg)


def _is_loopback_address(address: str) -> bool:
    raw = (address or "").strip()
    if not raw:
        return False
    url = raw if "://" in raw else f"http://{raw}"
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _iter_fresh_user_path_dirs() -> list[Path]:
    """读取 Windows 当前用户注册表中的最新 PATH（防止先打开星语、后安装 agy 时旧进程 PATH 未刷新）。"""
    dirs: list[Path] = []
    try:
        import winreg

        for root, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    raw, _ = winreg.QueryValueEx(key, "Path")
                for part in str(raw or "").split(";"):
                    p = os.path.expandvars(part.strip().strip('"'))
                    if p:
                        dirs.append(Path(p))
            except OSError:
                continue
    except Exception:
        pass
    return dirs


def find_agy_cli(configured_path: str = "") -> str | None:
    """查找本机已安装的 Antigravity CLI (`agy`) 可执行文件（含官方默认 %LOCALAPPDATA%\\agy\\bin 与最新注册表 PATH）。"""
    cfg = (configured_path or "").strip().strip('"')
    if cfg:
        p = Path(os.path.expandvars(cfg))
        if p.is_file():
            return str(p)
        resolved = shutil.which(cfg)
        if resolved:
            return resolved

    for name in ("agy", "agy.exe", "agy.cmd", "agy.bat"):
        found = shutil.which(name)
        if found:
            return found

    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))

    candidates: list[Path] = [
        # 官方 Windows 安装脚本 (https://antigravity.google/cli/install.ps1) 默认安装路径
        local_appdata / "agy" / "bin" / "agy.exe",
        local_appdata / "agy" / "bin" / "agy.cmd",
        local_appdata / "agy" / "bin" / "agy.bat",
        local_appdata / "Programs" / "agy" / "bin" / "agy.exe",
        home / ".local" / "bin" / "agy.exe",
        home / ".gemini" / "antigravity" / "bin" / "agy.exe",
        home / ".gemini" / "antigravity" / "bin" / "agy.cmd",
        home / ".gemini" / "antigravity" / "bin" / "agy.bat",
        home / ".gemini" / "antigravity" / "bin" / "agy",
        appdata / "Antigravity" / "bin" / "agy.exe",
        appdata / "Antigravity" / "bin" / "agy.cmd",
        appdata / "Antigravity" / "bin" / "agy.bat",
        local_appdata / "Programs" / "Antigravity" / "bin" / "agy.exe",
        local_appdata / "Programs" / "Antigravity" / "bin" / "agy.cmd",
        local_appdata / "Antigravity" / "bin" / "agy.exe",
        appdata / "npm" / "agy.cmd",
    ]
    for d in _iter_fresh_user_path_dirs():
        for exe_name in ("agy.exe", "agy.cmd", "agy.bat"):
            candidates.append(d / exe_name)

    seen: set[str] = set()
    for path in candidates:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if path.is_file():
                return str(path)
        except OSError:
            continue
    return None


def is_antigravity_sdk_available() -> bool:
    """检测是否已安装官方 `google-antigravity` Python SDK。"""
    try:
        return importlib.util.find_spec("google.antigravity") is not None
    except Exception:
        return False


def _resolve_app_data_dir() -> Path:
    env_dir = (os.environ.get("ANTIGRAVITY_APP_DATA_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".gemini" / "antigravity"


def _read_assistant_reply_from_transcript(conversation_id: str) -> str:
    """若本机存在该对话的 transcript.jsonl，尝试提取最后一条助手可见回复。"""
    if not conversation_id:
        return ""
    transcript = (
        _resolve_app_data_dir()
        / "brain"
        / conversation_id
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    try:
        if not transcript.is_file():
            return ""
        lines = transcript.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""

    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        role = str(obj.get("role") or obj.get("type") or "").lower()
        if role not in ("assistant", "model", "agent_response", "response"):
            continue
        for key in ("text", "content", "message", "response"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, list):
                parts = [
                    str(item.get("text") or "")
                    for item in val
                    if isinstance(item, dict) and item.get("text")
                ]
                joined = "".join(parts).strip()
                if joined:
                    return joined
    return ""


class ConversationServiceClient:
    """Antigravity 本地 Language Server `ConversationService` (Connect HTTP+JSON) 客户端。"""

    def __init__(
        self,
        address: str = "",
        csrf_token: str = "",
        project_id: str = "",
    ) -> None:
        self._cfg_address = address
        self._cfg_csrf = csrf_token
        self._cfg_project_id = project_id

    @classmethod
    def from_config(cls, config: AppConfig) -> ConversationServiceClient:
        return cls(
            address=getattr(config, "antigravity_ls_address", ""),
            csrf_token=getattr(config, "antigravity_csrf_token", ""),
            project_id=getattr(config, "antigravity_project_id", ""),
        )

    @property
    def address(self) -> str:
        raw = (self._cfg_address or os.environ.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
        raw = raw.removeprefix("http://").removeprefix("https://").rstrip("/")
        return raw

    @property
    def csrf_token(self) -> str:
        return (self._cfg_csrf or os.environ.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()

    @property
    def project_id(self) -> str:
        return (self._cfg_project_id or os.environ.get("ANTIGRAVITY_PROJECT_ID") or "").strip()

    def is_configured(self) -> bool:
        return bool(self.address and self.csrf_token)

    def _call(self, method: str, body: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        addr = self.address
        token = self.csrf_token
        if not addr or not token:
            raise RuntimeError(
                "未检测到 ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN。"
                "请在 Antigravity 终端内启动，或在设置中填写语言服务器地址与 CSRF 令牌。"
            )
        url = f"http://{addr}/product.v1.ConversationService/{method}"
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": token,
        }
        trust_env = not _is_loopback_address(addr)
        with httpx.Client(timeout=timeout, trust_env=trust_env) as client:
            resp = client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"ConversationService.{method} HTTP {resp.status_code}: {resp.text[:240]}")
        return resp.json() if resp.text.strip() else {}

    def create_conversation(
        self,
        prompt: str = "",
        *,
        title: str = "",
        model: str = "flash",
        tags: list[str] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        pid = self.project_id if project_id is None else project_id
        if pid:
            payload["projectId"] = pid
        if title:
            payload["title"] = title
        if model:
            payload["model"] = model
        if tags:
            payload["tags"] = tags
        if prompt.strip():
            payload["prompt"] = [{"text": prompt.strip()}]
        data = self._call("CreateConversation", payload)
        return data.get("conversation") or data

    def list_conversations(
        self,
        *,
        page_size: int = 10,
        include_archived: bool = False,
        tags: list[str] | None = None,
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "pageSize": max(1, min(100, int(page_size))),
            "includeArchived": bool(include_archived),
        }
        pid = self.project_id if project_id is None else project_id
        if pid:
            payload["projectId"] = pid
        if tags:
            payload["tags"] = tags
        data = self._call("ListConversations", payload)
        return list(data.get("conversations") or [])

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        data = self._call("GetConversation", {"conversationId": conversation_id})
        return data.get("conversation") or data

    def update_conversation(self, conversation_id: str, annotations: dict[str, Any]) -> dict[str, Any]:
        data = self._call(
            "UpdateConversation",
            {"conversationId": conversation_id, "annotations": annotations},
        )
        return data.get("conversation") or data

    def check_connectivity(self) -> tuple[bool, str]:
        if not self.is_configured():
            return False, "未配置 ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN"
        try:
            convs = self.list_conversations(page_size=1)
            return True, f"ConversationService 已连通 ({self.address}，可见会话示例 {len(convs)} 条)"
        except Exception as e:
            return False, f"ConversationService 连接失败：{e}"


def parse_agy_stream_json_line(raw_line: str) -> dict[str, Any]:
    """解析 `agy --output-format stream-json` 单行 NDJSON 输出。

    返回标准化事件字典：
      - conversation_id: str | None
      - text_delta: str
      - final_text: str
      - tool_call: tuple[str, dict[str, Any]] | None
      - tool_result: tuple[str, str] | None
      - error: str | None
    """
    out: dict[str, Any] = {
        "conversation_id": None,
        "text_delta": "",
        "final_text": "",
        "tool_call": None,
        "tool_result": None,
        "error": None,
    }
    line = (raw_line or "").strip()
    if not line:
        return out
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        # 若某版本 CLI 输出纯文本，安全作为流式增量透传
        if not line.startswith("{"):
            out["text_delta"] = raw_line
        return out

    if not isinstance(obj, dict):
        return out

    event = str(obj.get("event") or obj.get("type") or "").lower()
    if obj.get("conversation_id"):
        out["conversation_id"] = str(obj["conversation_id"])
    elif obj.get("conversationId"):
        out["conversation_id"] = str(obj["conversationId"])

    if event == "error" or obj.get("error"):
        err_val = obj.get("error")
        if isinstance(err_val, dict):
            out["error"] = str(err_val.get("message") or err_val)
        elif err_val:
            out["error"] = str(err_val)
        else:
            out["error"] = str(obj.get("message") or "Antigravity CLI 返回未知错误")
        return out

    step_upd = obj.get("step_update") or obj.get("stepUpdate")
    if isinstance(step_upd, dict):
        cid = step_upd.get("conversation_id") or step_upd.get("conversationId")
        if cid:
            out["conversation_id"] = str(cid)
        step_type = str(step_upd.get("step_type") or step_upd.get("stepType") or "").lower()
        delta = step_upd.get("text_delta") or step_upd.get("textDelta") or ""
        if delta and step_type in ("", "agent_response", "response", "assistant", "text", "message"):
            out["text_delta"] = str(delta)
        elif step_type in ("tool_call", "tool_use", "function_call"):
            t_name = str(step_upd.get("tool_name") or step_upd.get("name") or "antigravity_tool")
            t_args = step_upd.get("args") or step_upd.get("arguments") or {}
            if isinstance(t_args, str):
                try:
                    t_args = json.loads(t_args)
                except Exception:
                    t_args = {"raw": t_args}
            out["tool_call"] = (t_name, t_args if isinstance(t_args, dict) else {})
        elif step_type in ("tool_result", "function_response"):
            t_name = str(step_upd.get("tool_name") or step_upd.get("name") or "antigravity_tool")
            t_res = str(step_upd.get("result") or step_upd.get("output") or step_upd.get("text_delta") or "")
            if t_res:
                out["tool_result"] = (t_name, t_res)
        return out

    # 兼容其他常见事件字段（delta / text_delta / result / content）
    if obj.get("text_delta"):
        out["text_delta"] = str(obj["text_delta"])
        return out
    if isinstance(obj.get("delta"), dict) and obj["delta"].get("text"):
        out["text_delta"] = str(obj["delta"]["text"])
        return out
    if isinstance(obj.get("delta"), str) and obj["delta"]:
        out["text_delta"] = obj["delta"]
        return out

    if event in ("result", "done", "complete", "final"):
        for key in ("result", "text", "response", "output", "content"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                out["final_text"] = val
                break
            if isinstance(val, dict) and isinstance(val.get("text"), str):
                out["final_text"] = val["text"]
                break
        return out

    if event in ("tool_call", "tool_use"):
        t_name = str(obj.get("name") or obj.get("tool_name") or "antigravity_tool")
        t_args = obj.get("args") or obj.get("arguments") or {}
        out["tool_call"] = (t_name, t_args if isinstance(t_args, dict) else {"raw": str(t_args)})
        return out

    if event in ("tool_result",):
        t_name = str(obj.get("name") or obj.get("tool_name") or "antigravity_tool")
        t_res = str(obj.get("result") or obj.get("output") or "")
        if t_res:
            out["tool_result"] = (t_name, t_res)
        return out

    return out


class _SDKSessionRunner:
    """在独立后台事件循环中维护持久化的 `google.antigravity.Agent` 会话，避免每轮冷启动。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._agent_cm: Any = None
        self._agent: Any = None
        self._agent_key: tuple[str, str] | None = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            ready = threading.Event()
            holder: dict[str, Any] = {}

            def _run() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                loop.run_forever()

            self._thread = threading.Thread(target=_run, name="AntigravitySDKLoop", daemon=True)
            self._thread.start()
            ready.wait(timeout=3.0)
            self._loop = holder["loop"]
        return self._loop

    def reset(self) -> None:
        with self._lock:
            if self._agent_cm is not None and self._loop is not None and not self._loop.is_closed():
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        self._agent_cm.__aexit__(None, None, None), self._loop
                    )
                    fut.result(timeout=5.0)
                except Exception:
                    pass
            self._agent_cm = None
            self._agent = None
            self._agent_key = None

    def chat_stream(
        self,
        prompt: str,
        *,
        system_prompt: str,
        model: str,
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None,
    ) -> str:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig  # type: ignore

        loop = self._ensure_loop()
        key = (system_prompt, model)

        async def _ensure_agent() -> Any:
            if self._agent is not None and self._agent_key == key:
                return self._agent
            if self._agent_cm is not None:
                try:
                    await self._agent_cm.__aexit__(None, None, None)
                except Exception:
                    pass
            kwargs: dict[str, Any] = {
                "system_instructions": system_prompt,
                "capabilities": CapabilitiesConfig(),
            }
            if model:
                try:
                    cfg = LocalAgentConfig(**kwargs, model=model)
                except TypeError:
                    cfg = LocalAgentConfig(**kwargs)
            else:
                cfg = LocalAgentConfig(**kwargs)
            cm = Agent(cfg)
            agent = await cm.__aenter__()
            self._agent_cm = cm
            self._agent = agent
            self._agent_key = key
            return agent

        async def _run_chat() -> str:
            agent = await _ensure_agent()
            response = await agent.chat(prompt)
            parts: list[str] = []
            async for token in response:
                if cancel_event and cancel_event.is_set():
                    break
                piece = str(token)
                if piece:
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
            return "".join(parts).strip()

        with self._lock:
            fut = asyncio.run_coroutine_threadsafe(_run_chat(), loop)
            return fut.result(timeout=180.0)


class AntigravityBridge:
    """统一的 Antigravity 平台对话与状态桥接器（支持 CLI / SDK / ConversationService 自动择优）。"""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._conversation_id: str | None = None
        self._active_proc: subprocess.Popen | None = None
        self._sdk_runner = _SDKSessionRunner()

    def update_config(self, config: AppConfig) -> None:
        if (
            config.antigravity_transport != self._config.antigravity_transport
            or config.antigravity_model != self._config.antigravity_model
            or config.antigravity_workspace != self._config.antigravity_workspace
        ):
            self.reset_conversation()
        self._config = config

    @property
    def conversation_id(self) -> str | None:
        return self._conversation_id

    def reset_conversation(self) -> None:
        with self._lock:
            self._conversation_id = None
        self._sdk_runner.reset()

    def cancel_active(self) -> None:
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.cancel_active()
        self._sdk_runner.reset()

    def resolve_transport(self) -> tuple[str, str]:
        """解析当前可用的最优连接通道，返回 (transport_name, detail)。"""
        pref = (getattr(self._config, "antigravity_transport", "auto") or "auto").strip().lower()
        agy = find_agy_cli(getattr(self._config, "antigravity_cli_path", ""))
        sdk_ok = is_antigravity_sdk_available()
        conv_client = ConversationServiceClient.from_config(self._config)
        conv_ok = conv_client.is_configured()

        if pref == "cli":
            if agy:
                return "cli", f"Antigravity CLI ({agy})"
            return "none", "未找到 agy CLI 可执行文件，请先安装 Antigravity CLI 或在设置中指定路径。"
        if pref == "sdk":
            if sdk_ok:
                return "sdk", "Antigravity Python SDK (google-antigravity)"
            return "none", "未安装 google-antigravity SDK（可执行 pip install google-antigravity）。"
        if pref == "conversation_service":
            if conv_ok:
                return "conversation_service", f"ConversationService ({conv_client.address})"
            return "none", "未检测到 ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN。"

        # auto 模式：优先复用登录态的 agy CLI -> Python SDK -> ConversationService
        if agy:
            return "cli", f"Antigravity CLI ({agy})"
        if sdk_ok:
            return "sdk", "Antigravity Python SDK (google-antigravity)"
        if conv_ok:
            return "conversation_service", f"ConversationService ({conv_client.address})"
        return (
            "none",
            "未检测到可用的 Antigravity 通道（未找到 agy CLI、未安装 google-antigravity SDK，且无 ConversationService 环境变量）。",
        )

    def chat_stream(
        self,
        user_text: str,
        *,
        system_prompt: str = "",
        cancel_event: threading.Event | None = None,
        on_token: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> str:
        transport, detail = self.resolve_transport()
        _log(f"CHAT transport={transport} detail={detail} conv={self._conversation_id}")

        if transport == "none":
            msg = (
                f"无法连接到当前 Antigravity 平台：{detail}\n"
                "建议方式：1) 安装并登录 Antigravity CLI (`agy`)；"
                "2) 执行 `pip install google-antigravity`；"
                "3) 或在设置中改用「外部 OpenAI 兼容 API（如 Gemini 兼容接口）」或「本地模型」。"
            )
            if on_token:
                on_token(msg)
            return msg

        if transport == "cli":
            return self._chat_via_cli(
                user_text,
                system_prompt=system_prompt,
                cancel_event=cancel_event,
                on_token=on_token,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
            )
        if transport == "sdk":
            return self._chat_via_sdk(
                user_text,
                system_prompt=system_prompt,
                cancel_event=cancel_event,
                on_token=on_token,
                on_tool_call=on_tool_call,
            )
        return self._chat_via_conversation_service(
            user_text,
            cancel_event=cancel_event,
            on_token=on_token,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )

    def _build_cli_prompt(self, user_text: str, system_prompt: str) -> str:
        if self._conversation_id or not system_prompt.strip():
            return user_text.strip()
        # 首轮附加简短语音交互风格提示，避免播报大量 Markdown 符号
        return (
            "【语音助手模式提示】你的回复将被实时语音朗读给用户，请尽量简洁自然、口语化，"
            "避免大段 Markdown 表格或符号，除非用户明确需要代码。\n\n"
            f"用户说：{user_text.strip()}"
        )

    def _chat_via_cli(
        self,
        user_text: str,
        *,
        system_prompt: str,
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
    ) -> str:
        agy_exe = find_agy_cli(getattr(self._config, "antigravity_cli_path", ""))
        if not agy_exe:
            err = "对话请求出错：未找到 Antigravity CLI (`agy`) 可执行文件。"
            if on_token:
                on_token(err)
            return err

        prompt = self._build_cli_prompt(user_text, system_prompt)
        args = [agy_exe, "-p", prompt, "--output-format", "stream-json"]
        model = (getattr(self._config, "antigravity_model", "") or "").strip()
        if model:
            args.extend(["--model", model])
        if self._conversation_id:
            args.extend(["--conversation", self._conversation_id])

        # Windows .cmd / .bat 需要 cmd /c 包装，避免 WinError 193
        if agy_exe.lower().endswith((".cmd", ".bat")):
            cmd = ["cmd.exe", "/c", *args]
        else:
            cmd = args

        cwd_raw = (getattr(self._config, "antigravity_workspace", "") or "").strip()
        cwd = cwd_raw if (cwd_raw and Path(cwd_raw).is_dir()) else str(BASE_DIR)

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        stderr_lines: list[str] = []
        content_parts: list[str] = []
        final_fallback = ""
        stream_error: str | None = None

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._active_proc = proc

            def _drain_stderr() -> None:
                if proc.stderr is None:
                    return
                try:
                    for ln in iter(proc.stderr.readline, ""):
                        s = ln.strip()
                        if s:
                            stderr_lines.append(s)
                except Exception:
                    pass

            def _cancel_watcher() -> None:
                while proc.poll() is None:
                    if cancel_event and cancel_event.is_set():
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        break
                    time.sleep(0.05)

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()
            if cancel_event is not None:
                threading.Thread(target=_cancel_watcher, daemon=True).start()

            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, ""):
                if cancel_event and cancel_event.is_set():
                    break
                ev = parse_agy_stream_json_line(raw_line)
                if ev["conversation_id"]:
                    self._conversation_id = ev["conversation_id"]
                if ev["error"]:
                    stream_error = ev["error"]
                if ev["tool_call"] and on_tool_call:
                    on_tool_call(*ev["tool_call"])
                if ev["tool_result"] and on_tool_result:
                    on_tool_result(*ev["tool_result"])
                if ev["text_delta"]:
                    content_parts.append(ev["text_delta"])
                    if on_token:
                        on_token(ev["text_delta"])
                if ev["final_text"]:
                    final_fallback = ev["final_text"]

            proc.wait(timeout=10.0)
            err_thread.join(timeout=1.5)
        except Exception as e:
            err = f"对话请求出错：调用 Antigravity CLI 失败 ({e})"
            _log(err)
            if on_token:
                on_token(err)
            return err
        finally:
            self._active_proc = None

        if cancel_event and cancel_event.is_set():
            return "".join(content_parts).strip()

        reply = "".join(content_parts).strip()
        if not reply and final_fallback:
            reply = final_fallback.strip()
            if on_token and reply:
                on_token(reply)

        if not reply and (stream_error or stderr_lines):
            tail = stream_error or " | ".join(stderr_lines[-4:])
            err = f"对话请求出错：Antigravity CLI 返回异常：{tail[:240]}"
            _log(err)
            if on_token:
                on_token(err)
            return err

        return reply

    def _chat_via_sdk(
        self,
        user_text: str,
        *,
        system_prompt: str,
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None,
    ) -> str:
        try:
            model = (getattr(self._config, "antigravity_model", "") or "").strip()
            reply = self._sdk_runner.chat_stream(
                user_text.strip(),
                system_prompt=system_prompt,
                model=model,
                cancel_event=cancel_event,
                on_token=on_token,
                on_tool_call=on_tool_call,
            )
            return reply
        except Exception as e:
            err = f"对话请求出错：Antigravity SDK 执行失败 ({e})"
            _log(err)
            if on_token:
                on_token(err)
            return err

    def _chat_via_conversation_service(
        self,
        user_text: str,
        *,
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
    ) -> str:
        client = ConversationServiceClient.from_config(self._config)
        model = (getattr(self._config, "antigravity_model", "") or "").strip() or "flash"
        title = user_text.strip()[:28]
        try:
            if on_tool_call:
                on_tool_call("antigravity.CreateConversation", {"title": title, "model": model})
            conv = client.create_conversation(
                prompt=user_text.strip(),
                title=f"星语语音：{title}",
                model=model,
                tags=["xingyu-voice"],
            )
            conv_id = str(conv.get("id") or "")
            self._conversation_id = conv_id or self._conversation_id
            if on_tool_result:
                on_tool_result("antigravity.CreateConversation", f"已创建对话 {conv_id}")

            # 轮询等待任务完成（最多 90 秒，可随时语音打断）
            deadline = time.monotonic() + 90.0
            last_state = conv.get("state") or {}
            while conv_id and time.monotonic() < deadline:
                if cancel_event and cancel_event.is_set():
                    return ""
                run_state = str(last_state.get("runState") or "")
                if run_state == "RUN_STATE_IDLE":
                    break
                time.sleep(0.8)
                cur = client.get_conversation(conv_id)
                last_state = cur.get("state") or {}

            reply = _read_assistant_reply_from_transcript(conv_id)
            if not reply:
                summary = str(last_state.get("summary") or "").strip()
                run_state = str(last_state.get("runState") or "UNKNOWN")
                if summary:
                    reply = f"已在 Antigravity 完成处理（状态：{run_state}）：{summary}"
                else:
                    reply = f"已将任务提交到 Antigravity 平台（会话 {conv_id[:8]}，状态：{run_state}），可在平台界面查看详细结果。"
            if on_token and reply:
                on_token(reply)
            return reply
        except Exception as e:
            err = f"对话请求出错：Antigravity ConversationService 失败 ({e})"
            _log(err)
            if on_token:
                on_token(err)
            return err


def diagnose_antigravity_connection(config: AppConfig) -> tuple[bool, str, str]:
    """一键检测当前机器上 Antigravity 双向连接通道的可用性（正向 CLI/SDK/ConversationService + 反向本地 MCP 桥接）。"""
    lines: list[str] = ["【正向通道：星语语音助手 → Antigravity】"]
    recommended = "auto"
    any_ok = False

    agy_exe = find_agy_cli(getattr(config, "antigravity_cli_path", ""))
    if agy_exe:
        try:
            cmd = ["cmd.exe", "/c", agy_exe, "--version"] if agy_exe.lower().endswith((".cmd", ".bat")) else [agy_exe, "--version"]
            out = subprocess.check_output(
                cmd,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=8.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            lines.append(f"✅ Antigravity CLI (`agy`) 可用：{agy_exe}（{out.splitlines()[0] if out else 'OK'}）")
            recommended = "cli"
            any_ok = True
        except Exception as e:
            lines.append(f"⚠️ 检测到 agy ({agy_exe})，但运行 --version 异常：{e}")
    else:
        lines.append(
            "⚪ 未检测到 Antigravity CLI (`agy`)：可点击「⬇ 一键安装 agy CLI」，或在 PowerShell 执行：\n"
            "   irm https://antigravity.google/cli/install.ps1 | iex"
        )

    if is_antigravity_sdk_available():
        lines.append("✅ Antigravity Python SDK (`google-antigravity`) 已安装。")
        if not any_ok:
            recommended = "sdk"
        any_ok = True
    else:
        lines.append("⚪ 未安装 `google-antigravity` Python SDK（源码环境可选：pip install google-antigravity）。")

    conv = ConversationServiceClient.from_config(config)
    conv_ok, conv_msg = conv.check_connectivity()
    if conv_ok:
        lines.append(f"✅ {conv_msg}")
        if not any_ok:
            recommended = "conversation_service"
        any_ok = True
    else:
        lines.append(f"⚪ {conv_msg}")

    # 检测反向 MCP 协同桥接端口（Antigravity → 星语）
    lines.append("\n【反向通道：Antigravity → 星语（MCP 语音与桌面控制）】")
    bridge_port = int(getattr(config, "local_bridge_port", 18088) or 18088)
    bridge_ok = False
    try:
        with httpx.Client(trust_env=False, timeout=1.2) as cli:
            r = cli.get(f"http://127.0.0.1:{bridge_port}/health")
            if r.status_code == 200 and r.json().get("ok"):
                bridge_ok = True
    except Exception:
        bridge_ok = False
    if bridge_ok:
        lines.append(f"✅ 本地 MCP 协同桥接服务已在线 (127.0.0.1:{bridge_port})，Antigravity 可直接调用星语语音与桌面工具。")
    else:
        lines.append(f"⚪ 本地 MCP 协同桥接端口 127.0.0.1:{bridge_port} 当前未开启（可在「Agent 与 MCP 桥接」标签开启）。")

    if any_ok:
        lines.append(f"\n✅ 推荐正向通道：{recommended}（保存设置后即可直接用语音与 Antigravity 对话；首次使用 agy 请先在终端执行一次 `agy` 完成登录）。")
    else:
        lines.append(
            "\n💡 快速打通建议（任选其一）：\n"
            "1) 点击「⬇ 一键安装 agy CLI」安装官方 CLI 并登录一次，无需 API Key 即可用语音直连 Antigravity；\n"
            "2) 或将大模型模式选为「外部 OpenAI 兼容 API」并套用 Google Gemini 预设填入 API Key。"
        )
    return any_ok, recommended, "\n".join(lines)
