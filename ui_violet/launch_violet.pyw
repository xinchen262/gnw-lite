"""无控制台桌面启动入口（供 pythonw.exe / 快捷方式双击调用）。

异常会脱敏后写入 data/obs_v153/launcher_error.log，避免双击无反应时无法排查。
"""
from __future__ import annotations

import datetime
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

LOG_PATH = ROOT / "data" / "obs_v153" / "launcher_error.log"


def _build_default_argv(raw_args: list[str]) -> list[str]:
    if raw_args:
        return raw_args
    # 未显式传参时：有模型凭证则自动启用 v1.5.3 完整模式，否则回退离线演示模式
    if os.getenv("GNW_LLM_API_KEY"):
        has_embed = bool(os.getenv("GNW_RERANK_API_KEY") or os.getenv("GNW_EMBED_API_KEY"))
        scorer = "rerank" if has_embed else "auto"
        return ["--db", "data/live_v153.db", "--scorer", scorer]
    return ["--mock"]


if __name__ == "__main__":
    try:
        from ui_violet.app import main

        sys.exit(main(_build_default_argv(sys.argv[1:])))
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc()
        try:
            from ui_violet.obs_logger import scrub_sensitive

            tb = str(scrub_sensitive(tb))
        except Exception:
            pass
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {datetime.datetime.now().isoformat(timespec='seconds')} ===\n")
            fh.write(tb)
        raise
