"""会话历史持久化管理（存储于便携目录 data/sessions.json）。"""

from __future__ import annotations

import datetime
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.paths import DATA_DIR, ensure_runtime_dirs

SESSIONS_FILE: Path = DATA_DIR / "sessions.json"


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "tool" | "system"
    content: str
    source: str = "voice"  # "voice" | "text" | "tool" | "system"
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().strftime("%H:%M"))
    tool_name: str = ""


@dataclass
class ChatSession:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    title: str = "新对话"
    created_at: str = field(default_factory=lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    updated_at: str = field(default_factory=lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    messages: list[ChatMessage] = field(default_factory=list)

    def to_llm_history(self) -> list[dict[str, Any]]:
        import re

        fake_re = re.compile(r"^(正在|已|已经)(为你|为您)?(打开|启动|关闭|关掉)")
        result: list[dict[str, Any]] = []
        for m in self.messages:
            if m.role in ("user", "assistant") and m.content.strip():
                text = m.content.strip()
                # 过滤旧版未触发真实工具留下的假动作历史以及 HTTP 报错记录，避免污染后续多轮工具调用与撑爆上下文
                if m.role == "assistant" and (fake_re.search(text) or text.startswith("对话请求出错：")):
                    if result and result[-1].get("role") == "user":
                        result.pop()
                    continue
                result.append({"role": m.role, "content": m.content})
        return result


class SessionStore:
    def __init__(self, path: Path = SESSIONS_FILE) -> None:
        self._path = path
        self.sessions: list[ChatSession] = []
        self.load()

    def load(self) -> None:
        ensure_runtime_dirs()
        if not self._path.is_file():
            self.sessions = [ChatSession()]
            self.save()
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            loaded: list[ChatSession] = []
            for item in raw:
                msgs = [ChatMessage(**m) for m in item.get("messages", [])]
                loaded.append(
                    ChatSession(
                        id=item.get("id", uuid.uuid4().hex[:10]),
                        title=item.get("title", "新对话"),
                        created_at=item.get("created_at", ""),
                        updated_at=item.get("updated_at", ""),
                        messages=msgs,
                    )
                )
            self.sessions = loaded or [ChatSession()]
        except Exception:
            self.sessions = [ChatSession()]

    def save(self) -> None:
        ensure_runtime_dirs()
        data = [asdict(s) for s in self.sessions]
        self._path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def create_session(self) -> ChatSession:
        sess = ChatSession()
        self.sessions.insert(0, sess)
        self.save()
        return sess

    def get_session(self, session_id: str) -> ChatSession | None:
        for s in self.sessions:
            if s.id == session_id:
                return s
        return None

    def delete_session(self, session_id: str) -> None:
        self.sessions = [s for s in self.sessions if s.id != session_id]
        if not self.sessions:
            self.sessions = [ChatSession()]
        self.save()

    def add_message(self, session_id: str, msg: ChatMessage) -> None:
        sess = self.get_session(session_id)
        if sess is None:
            return
        sess.messages.append(msg)
        sess.updated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        if sess.title == "新对话" and msg.role == "user" and msg.content.strip():
            clean = msg.content.strip().replace("\n", " ")
            sess.title = clean[:16] + ("..." if len(clean) > 16 else "")
        self.save()
