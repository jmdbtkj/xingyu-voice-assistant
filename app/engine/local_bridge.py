"""本机回环协同桥接服务（仅监听 127.0.0.1），供 Antigravity MCP Server 与运行中的星语 GUI 共享语音引擎。"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from app import __app_name__, __version__
from app.diagnostics import write_app_log

if TYPE_CHECKING:
    from app.engine.assistant import VoiceAssistantEngine


class LocalAssistantBridge:
    """运行在星语主进程内的超轻量 127.0.0.1 HTTP JSON 桥接服务。"""

    def __init__(self, engine: VoiceAssistantEngine, port: int = 18088) -> None:
        self._engine = engine
        self._port = int(port)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def port(self) -> int:
        return self._port

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def start(self, port: int | None = None) -> bool:
        with self._lock:
            target_port = int(port) if port is not None else self._port
            if self.is_running and target_port == self._port:
                return True
            if self.is_running:
                self._stop_locked()
            self._port = target_port

            engine = self._engine

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return

                def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def _read_json(self) -> dict[str, Any]:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0:
                        return {}
                    body = self.rfile.read(min(length, 2 * 1024 * 1024))
                    try:
                        data = json.loads(body.decode("utf-8"))
                        return data if isinstance(data, dict) else {}
                    except json.JSONDecodeError:
                        return {}

                def do_GET(self) -> None:
                    if self.path == "/health":
                        self._send_json(HTTPStatus.OK, engine.get_runtime_status())
                        return
                    if self.path == "/tools":
                        tools = [
                            {
                                "name": t.name,
                                "description": t.description,
                                "category": t.category,
                                "dangerous": t.dangerous,
                                "parameters": t.parameters,
                            }
                            for t in engine.tools.list_tools(
                                enable_local=engine.config.enable_local_tools,
                                enable_web=engine.config.enable_web_tools,
                                enable_platform=engine.config.enable_antigravity_tools,
                            )
                        ]
                        self._send_json(
                            HTTPStatus.OK,
                            {"ok": True, "app": __app_name__, "version": __version__, "tools": tools},
                        )
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

                def do_POST(self) -> None:
                    data = self._read_json()
                    try:
                        if self.path == "/speak":
                            text = str(data.get("text") or "").strip()
                            if not text:
                                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "text 不能为空"})
                                return
                            ok, msg = engine.speak_external_text(
                                text,
                                speaker_id=data.get("speaker_id"),
                                speed=data.get("speed"),
                                interrupt=bool(data.get("interrupt", True)),
                            )
                            self._send_json(HTTPStatus.OK if ok else HTTPStatus.SERVICE_UNAVAILABLE, {"ok": ok, "message": msg})
                            return

                        if self.path == "/send":
                            text = str(data.get("text") or "").strip()
                            if not text:
                                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "text 不能为空"})
                                return
                            speak_reply = bool(data.get("speak_reply", True))
                            engine.send_text_message(text, speak_reply=speak_reply)
                            self._send_json(HTTPStatus.OK, {"ok": True, "message": "已发送至星语语音助手"})
                            return

                        if self.path == "/control":
                            action = str(data.get("action") or "").strip().lower()
                            if action == "wake":
                                engine.manual_wake()
                            elif action == "pause":
                                engine.pause_listening(unload_vram=bool(data.get("unload_vram", False)))
                            elif action == "resume":
                                engine.resume_listening()
                            elif action == "interrupt":
                                engine.interrupt_current_turn(go_to_listening=False)
                            elif action == "release_vram":
                                engine.release_vram_now()
                            else:
                                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"不支持的 action: {action}"})
                                return
                            self._send_json(HTTPStatus.OK, {"ok": True, "state": engine.state.value})
                            return

                        if self.path == "/tool":
                            t_name = str(data.get("name") or "").strip()
                            t_args = data.get("arguments") or {}
                            confirm_dangerous = not bool(data.get("allow_dangerous", False))
                            tool_def = engine.tools.get(t_name)
                            if tool_def is None:
                                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未找到工具 {t_name}"})
                                return
                            if tool_def.dangerous and confirm_dangerous:
                                self._send_json(
                                    HTTPStatus.FORBIDDEN,
                                    {
                                        "ok": False,
                                        "error": f"工具 {t_name} 属于敏感操作，请显式传入 allow_dangerous=true 后执行。",
                                    },
                                )
                                return
                            res = engine.tools.execute(
                                t_name,
                                t_args,
                                confirm_dangerous=False,
                            )
                            self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                            return

                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                    except Exception as e:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})

            try:
                server = ThreadingHTTPServer(("127.0.0.1", self._port), _Handler)
                server.daemon_threads = True
            except OSError as e:
                write_app_log("BRIDGE", f"Failed to bind 127.0.0.1:{self._port}: {e}")
                return False

            self._server = server
            self._thread = threading.Thread(
                target=server.serve_forever,
                name="LocalAssistantBridge",
                daemon=True,
            )
            self._thread.start()
            write_app_log("BRIDGE", f"Local bridge listening on http://127.0.0.1:{self._port}")
            return True

    def _stop_locked(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self._thread = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
