"""内置 llama-server.exe 进程管理器：零配置启动 GPU 推理、健康检查与闲置自动释放显存。"""

from __future__ import annotations

import collections
import contextlib
import os
import subprocess
import threading
import time
from typing import Callable, Iterator

import httpx

from app.config import AppConfig
from app.diagnostics import write_app_log
from app.paths import find_first_gguf, find_llama_server


class LlamaServerManager:
    """托管内置 llama-server.exe 生命周期，确保 8GB 显存可控且支持闲置自动卸载。"""

    def __init__(
        self,
        config: AppConfig,
        on_status_change: Callable[[str, str], None] | None = None,
    ) -> None:
        self._config = config
        self._on_status_change = on_status_change
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_requests: int = 0
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=120)
        self._status: str = "stopped"  # stopped | starting | running | error
        self._loaded_model: str = ""
        self._last_used_at: float = 0.0
        self._stop_watchdog = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._config.llm_port}/v1"

    def update_config(self, config: AppConfig) -> None:
        model_changed = (
            config.llm_model_file != self._config.llm_model_file
            or config.llm_ctx_size != self._config.llm_ctx_size
            or config.llm_gpu_layers != self._config.llm_gpu_layers
            or config.llm_port != self._config.llm_port
            or config.llm_enable_thinking != self._config.llm_enable_thinking
        )
        self._config = config
        if model_changed and self.is_running():
            self.stop()

    def _set_status(self, status: str, detail: str = "") -> None:
        self._status = status
        if self._on_status_change:
            try:
                self._on_status_change(status, detail)
            except Exception:
                pass

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def mark_used(self) -> None:
        self._last_used_at = time.monotonic()

    @contextlib.contextmanager
    def request_guard(self) -> Iterator[None]:
        """标记当前存在进行中的推理请求，防止闲置看门狗在流式生成中途卸载模型导致 WinError 10054。"""
        with self._active_lock:
            self._active_requests += 1
        self.mark_used()
        try:
            yield
        finally:
            self.mark_used()
            with self._active_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def _start_stderr_drain(self, proc: subprocess.Popen) -> None:
        """持续读取 llama-server 的 stderr 管道，彻底避免 Windows 管道缓冲区写满导致进程阻塞断连。"""
        stream = proc.stderr
        if stream is None:
            return

        def _reader() -> None:
            try:
                for raw in iter(stream.readline, b""):
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if line:
                        self._stderr_tail.append(line)
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        threading.Thread(target=_reader, name="LlamaStderrDrain", daemon=True).start()

    def start_watchdog(self) -> None:
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            return
        self._stop_watchdog.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="LlamaVRAMWatchdog", daemon=True
        )
        self._watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_watchdog.wait(10.0):
            timeout_min = int(self._config.llm_idle_unload_minutes)
            if timeout_min <= 0:
                continue
            with self._active_lock:
                if self._active_requests > 0:
                    self.mark_used()
                    continue
            if self.is_running() and self._last_used_at > 0:
                idle_sec = time.monotonic() - self._last_used_at
                if idle_sec >= timeout_min * 60:
                    self.stop(reason=f"已闲置 {timeout_min} 分钟，自动释放显存")

    def ensure_running(self, timeout_sec: float = 60.0, force_restart: bool = False) -> bool:
        """确保内置 llama-server 已就绪，若未启动或异常中断则自动拉起并等待健康检查通过。"""
        with self._lock:
            if not force_restart and self.is_running() and self._check_health():
                self.mark_used()
                return True

            server_exe = find_llama_server()
            if server_exe is None:
                self._set_status("error", "缺少内置 llama-server.exe 推理引擎")
                return False

            gguf_path = find_first_gguf(self._config.llm_model_file)
            if gguf_path is None:
                self._set_status("error", "models/llm 目录下未找到 GGUF 模型文件")
                return False

            if force_restart:
                write_app_log("LLAMA", "Force restarting local llama-server due to connection reset.")
            self._terminate_proc_locked()
            self._stderr_tail.clear()
            self._set_status("starting", f"正在将 {gguf_path.name} 加载到显卡...")

            cpu_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
            cmd = [
                str(server_exe),
                "--model",
                str(gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self._config.llm_port),
                "--ctx-size",
                str(self._config.llm_ctx_size),
                "--n-gpu-layers",
                str(self._config.llm_gpu_layers),
                "--threads",
                str(cpu_threads),
                "--jinja",
                "--flash-attn",
                "auto",
                "--parallel",
                "1",
                "--reasoning",
                "on" if self._config.llm_enable_thinking else "off",
            ]
            if not self._config.llm_enable_thinking:
                cmd.extend(["--reasoning-budget", "0"])

            try:
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(server_exe.parent),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except Exception as e:
                self._set_status("error", f"启动本地推理引擎失败: {e}")
                return False

            self._start_stderr_drain(self._proc)

            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    time.sleep(0.1)
                    err_tail = "\n".join(list(self._stderr_tail)[-10:])[-400:]
                    write_app_log("LLAMA", f"llama-server exited prematurely: {err_tail}")
                    self._set_status("error", f"推理引擎异常退出: {err_tail.strip()}")
                    return False
                if self._check_health():
                    self._loaded_model = gguf_path.name
                    self.mark_used()
                    self.start_watchdog()
                    self._set_status("running", f"已就绪：{gguf_path.name}")
                    self._warmup_kv_cache_async()
                    return True
                time.sleep(0.12)

            self._terminate_proc_locked()
            self._set_status("error", "等待本地大模型启动超时")
            return False

    def _warmup_kv_cache_async(self) -> None:
        """后台发送 1-token 轻量请求预热 System Prompt KV Cache，大幅降低首轮对话首字延迟。"""
        url = f"{self.base_url}/chat/completions"
        model_name = self._loaded_model or self._config.llm_model_file
        sys_prompt = self._config.effective_system_prompt

        def _worker() -> None:
            try:
                if not self.is_running():
                    return
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "hi"},
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                    "cache_prompt": True,
                }
                with self.request_guard():
                    with httpx.Client(trust_env=False, timeout=15.0) as client:
                        client.post(url, json=payload)
            except Exception:
                pass

        threading.Thread(target=_worker, name="LlamaKVWarmup", daemon=True).start()

    def _check_health(self) -> bool:
        try:
            # 强制 trust_env=False：禁止系统代理/HTTP_PROXY 劫持本机 127.0.0.1 回环连接
            with httpx.Client(trust_env=False, timeout=1.5) as client:
                r = client.get(f"http://127.0.0.1:{self._config.llm_port}/health")
            return r.status_code == 200
        except Exception:
            return False

    def _terminate_proc_locked(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=4.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None

    def stop(self, reason: str = "显存已释放") -> None:
        """停止 llama-server 进程并立刻释放全部 GPU 显存。"""
        with self._lock:
            was_running = self.is_running()
            self._terminate_proc_locked()
            if was_running or self._status != "stopped":
                self._set_status("stopped", reason)

    def shutdown(self) -> None:
        self._stop_watchdog.set()
        self.stop(reason="服务已关闭")
