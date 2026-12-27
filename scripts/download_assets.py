"""命令行一键下载全部内置引擎与离线模型（支持断点续传）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.downloader import ASSET_SPECS, OPTIONAL_ASR_SPECS, download_asset, is_asset_ready


def main() -> None:
    if "--list" in sys.argv[1:]:
        print("默认资产 ID：")
        for s in ASSET_SPECS:
            print(f"  - {s.id:16s} ({s.size_mb:6.1f} MB)  {s.name}")
        print("\n可选高精度离线 ASR 升级模型 ID：")
        for k, s in OPTIONAL_ASR_SPECS.items():
            print(f"  - {k:16s} ({s.size_mb:6.1f} MB)  {s.name}")
        return

    only_ids = set(sys.argv[1:])
    last_print: dict[str, float] = {}

    def on_progress(asset_id: str, downloaded: int, total: int, status: str) -> None:
        now = time.monotonic()
        if status == "下载中" and now - last_print.get(asset_id, 0.0) < 1.5:
            return
        last_print[asset_id] = now
        pct = (downloaded / total * 100.0) if total > 0 else 0.0
        dl_mb = downloaded / (1024 * 1024)
        tot_mb = total / (1024 * 1024)
        print(f"[{asset_id}] {status}: {dl_mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%)", flush=True)

    selected = []
    if not only_ids:
        selected = list(ASSET_SPECS)
    else:
        for spec in ASSET_SPECS:
            if spec.id in only_ids:
                selected.append(spec)
        for key, spec in OPTIONAL_ASR_SPECS.items():
            if key in only_ids or spec.id in only_ids:
                selected.append(spec)

    for spec in selected:
        if is_asset_ready(spec):
            print(f"[{spec.id}] 已存在，跳过 ({spec.name})", flush=True)
            continue
        print(f"\n>>> 开始准备: {spec.name} (~{spec.size_mb:.1f} MB)", flush=True)
        download_asset(spec, on_progress=on_progress)
        print(f">>> 完成: {spec.name}", flush=True)

    print("\n所有选定资产已全部就绪！", flush=True)


if __name__ == "__main__":
    main()
