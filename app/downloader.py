"""离线模型与内置推理引擎下载管理（支持断点续传、国内镜像加速与 GUI/CLI 进度回调）。"""

from __future__ import annotations

import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from app.paths import (
    ASR_DIR,
    KWS_DIR,
    LLAMA_DIR,
    LLM_DIR,
    TTS_DIR,
    VAD_DIR,
    ensure_runtime_dirs,
    find_first_gguf,
    find_llama_server,
)


@dataclass(frozen=True)
class AssetSpec:
    id: str
    name: str
    description: str
    size_mb: float
    urls: tuple[str, ...]
    target_dir: Path
    archive_type: str  # "zip" | "tar.bz2" | "file"
    filename: str
    marker_rel: str  # 解压/下载完成后用于校验是否存在的相对路径（支持 glob）


ASSET_SPECS: list[AssetSpec] = [
    AssetSpec(
        id="llama_server",
        name="内置大模型 GPU 推理引擎 (llama.cpp Vulkan)",
        description="免安装、跨 4060/5060 显卡通用的本地 GPU 推理引擎",
        size_mb=37.1,
        urls=(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12603/llama-b12603-bin-win-vulkan-x64.zip",
            "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/b12603/llama-b12603-bin-win-vulkan-x64.zip",
        ),
        target_dir=LLAMA_DIR,
        archive_type="zip",
        filename="llama-b12603-bin-win-vulkan-x64.zip",
        marker_rel="**/llama-server.exe",
    ),
    AssetSpec(
        id="kws",
        name="自定义中文唤醒词模型 (Sherpa-ONNX KWS)",
        description="支持随时自定义任意中文名字唤醒，CPU 极低占用常驻",
        size_mb=31.1,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2",
        ),
        target_dir=KWS_DIR,
        archive_type="tar.bz2",
        filename="sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2",
        marker_rel="**/tokens.txt",
    ),
    AssetSpec(
        id="vad",
        name="智能人声端点检测模型 (Silero VAD v5)",
        description="精准判断你什么时候说完话，并支持语音打断检测",
        size_mb=2.2,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
        ),
        target_dir=VAD_DIR,
        archive_type="file",
        filename="silero_vad_v5.onnx",
        marker_rel="silero_vad_v5.onnx",
    ),
    AssetSpec(
        id="asr",
        name="离线语音识别模型 (SenseVoice-Small Int8)",
        description="CPU 0.2秒级极速识别，精准支持中英混说与自动标点",
        size_mb=158.1,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        ),
        target_dir=ASR_DIR,
        archive_type="tar.bz2",
        filename="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        marker_rel="**/model.int8.onnx",
    ),
    AssetSpec(
        id="tts",
        name="离线多音色语音合成模型 (Kokoro v1.1 中英双语)",
        description="纯离线高自然度中文/英文语音播报，支持多种男女音色",
        size_mb=348.0,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2",
        ),
        target_dir=TTS_DIR,
        archive_type="tar.bz2",
        filename="kokoro-multi-lang-v1_1.tar.bz2",
        marker_rel="**/voices.bin",
    ),
    AssetSpec(
        id="llm",
        name="通义千问极致轻量离线大模型 (Qwen3-0.6B Q4_K_M)",
        description="仅约 397MB 超小体积，1GB 显存或纯 CPU 均可极速秒回，支持中文对话与电脑工具调用",
        size_mb=397.0,
        urls=(
            "https://modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/resolve/master/Qwen3-0.6B-Q4_K_M.gguf",
            "https://hf-mirror.com/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        ),
        target_dir=LLM_DIR,
        archive_type="file",
        filename="Qwen3-0.6B-Q4_K_M.gguf",
        marker_rel="Qwen3-0.6B-Q4_K_M.gguf",
    ),
]

# 可选高精度离线 ASR 升级模型（支持在需要极致中文准确率时按需下载至 models/asr/）
OPTIONAL_ASR_SPECS: dict[str, AssetSpec] = {
    "sense_voice_fp32": AssetSpec(
        id="asr_sense_voice_fp32",
        name="高精度离线识别模型 (SenseVoice-Small FP32)",
        description="全精度版本，较 Int8 在口音、专有名词与嘈杂环境下更稳健（约 890MB）",
        size_mb=894.0,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        ),
        target_dir=ASR_DIR,
        archive_type="tar.bz2",
        filename="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        marker_rel="**/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.onnx",
    ),
    "paraformer_zh_int8": AssetSpec(
        id="asr_paraformer_zh_int8",
        name="达摩院中文高精度识别模型 (Paraformer-zh Int8)",
        description="专注普通话与中英混说的高准确率离线模型，与 SenseVoice 可随时切换（约 226MB）",
        size_mb=226.0,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2",
            "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2",
        ),
        target_dir=ASR_DIR,
        archive_type="tar.bz2",
        filename="sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2",
        marker_rel="**/sherpa-onnx-paraformer-zh-2024-03-09/model.int8.onnx",
    ),
}


def is_asset_ready(spec: AssetSpec) -> bool:
    """检查某项资产是否已就绪。"""
    if spec.id == "llama_server":
        return find_llama_server() is not None
    if spec.id == "llm":
        return find_first_gguf() is not None
    if not spec.target_dir.exists():
        return False
    return any(spec.target_dir.glob(spec.marker_rel))


def get_missing_assets(include_llm: bool = True) -> list[AssetSpec]:
    """返回所有尚未准备好的必需资产列表。"""
    missing = []
    for spec in ASSET_SPECS:
        if not include_llm and spec.id in ("llm", "llama_server"):
            continue
        if not is_asset_ready(spec):
            missing.append(spec)
    return missing


ProgressCallback = Callable[[str, int, int, str], None]
# 参数: (asset_id, downloaded_bytes, total_bytes, status_message)


def _download_with_resume(
    urls: tuple[str, ...],
    dest_file: Path,
    asset_id: str,
    estimated_bytes: int,
    on_progress: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = dest_file.with_suffix(dest_file.suffix + ".part")
    last_err: Exception | None = None

    for url in urls:
        try:
            existing_size = part_file.stat().st_size if part_file.exists() else 0
            headers = {"User-Agent": "AIVoiceAssistant/1.0"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=60.0)) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416:
                        # 已下载完毕
                        part_file.replace(dest_file)
                        if on_progress:
                            on_progress(asset_id, existing_size, existing_size, "已完成")
                        return
                    resp.raise_for_status()

                    if resp.status_code == 206:
                        mode = "ab"
                        downloaded = existing_size
                        content_len = int(resp.headers.get("content-length") or 0)
                        total = existing_size + content_len if content_len else estimated_bytes
                    else:
                        mode = "wb"
                        downloaded = 0
                        content_len = int(resp.headers.get("content-length") or 0)
                        total = content_len if content_len else estimated_bytes

                    with open(part_file, mode) as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            if cancel_check and cancel_check():
                                raise InterruptedError("用户取消了下载")
                            if not chunk:
                                continue
                            f.write(chunk)
                            downloaded += len(chunk)
                            if on_progress:
                                on_progress(asset_id, downloaded, max(total, downloaded), "下载中")

            part_file.replace(dest_file)
            if on_progress:
                final_size = dest_file.stat().st_size
                on_progress(asset_id, final_size, final_size, "下载完成")
            return
        except InterruptedError:
            raise
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"下载 {asset_id} 失败: {last_err}")


def _extract_archive(archive_path: Path, target_dir: Path, archive_type: str) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive_type == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif archive_type == "tar.bz2":
        with tarfile.open(archive_path, "r:bz2") as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"不支持的压缩格式: {archive_type}")


def download_asset(
    spec: AssetSpec,
    on_progress: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    """下载并解压（如需要）单项资产。"""
    ensure_runtime_dirs()
    if is_asset_ready(spec):
        if on_progress:
            est = int(spec.size_mb * 1024 * 1024)
            on_progress(spec.id, est, est, "已就绪")
        return

    estimated_bytes = int(spec.size_mb * 1024 * 1024)
    if spec.archive_type == "file":
        dest_file = spec.target_dir / spec.filename
        _download_with_resume(
            spec.urls, dest_file, spec.id, estimated_bytes, on_progress, cancel_check
        )
    else:
        tmp_archive = spec.target_dir / spec.filename
        _download_with_resume(
            spec.urls, tmp_archive, spec.id, estimated_bytes, on_progress, cancel_check
        )
        if on_progress:
            on_progress(spec.id, estimated_bytes, estimated_bytes, "正在解压...")
        _extract_archive(tmp_archive, spec.target_dir, spec.archive_type)
        try:
            tmp_archive.unlink(missing_ok=True)
        except OSError:
            pass
        if on_progress:
            on_progress(spec.id, estimated_bytes, estimated_bytes, "安装完成")
