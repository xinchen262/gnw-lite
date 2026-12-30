"""只追加 JSONL 观测日志与每日汇总（严禁写入任何 API 密钥）。"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OBS_ROOT = PROJECT_ROOT / "data" / "obs_v153"

_ENV_SECRET_KEYS = (
    "GNW_LLM_API_KEY",
    "GNW_EMBED_API_KEY",
    "GNW_RERANK_API_KEY",
)
_SUSPECT_KEY_TOKENS = ("key", "token", "authorization", "secret")


def _active_secret_values() -> list[str]:
    vals: list[str] = []
    for env_name in _ENV_SECRET_KEYS:
        val = os.getenv(env_name, "")
        if val:
            vals.append(val)
    return vals


def scrub_sensitive(value: Any) -> Any:
    """递归脱敏：丢弃疑似凭证键名，替换环境变量中的真实 API Key。"""
    secrets = _active_secret_values()

    def _walk(obj: Any) -> Any:
        if isinstance(obj, str):
            out = obj
            for sec in secrets:
                if sec in out:
                    out = out.replace(sec, "***")
            return out
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                ks = str(k).lower()
                if any(tok in ks for tok in _SUSPECT_KEY_TOKENS):
                    continue
                cleaned[str(k)] = _walk(v)
            return cleaned
        if isinstance(obj, (list, tuple)):
            return [_walk(item) for item in obj]
        return obj

    return _walk(value)


class ObsLogger:
    """线程安全的只追加 JSONL 观测记录器。"""

    def __init__(self, root: Path | str | None = None, session: str = "default") -> None:
        self.root = Path(root) if root is not None else DEFAULT_OBS_ROOT
        self.session = session
        self._lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for_date(self, date_str: str | None = None) -> Path:
        day = date_str or datetime.now().strftime("%Y%m%d")
        return self.root / f"events_{day}.jsonl"

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        now_epoch = time.time()
        local_dt = datetime.fromtimestamp(now_epoch)
        day = local_dt.strftime("%Y%m%d")
        payload: dict[str, Any] = {
            "ts": round(now_epoch, 3),
            "ts_local": local_dt.isoformat(timespec="seconds"),
            "event": event,
            "session": self.session,
        }
        cleaned_fields = scrub_sensitive(fields)
        if isinstance(cleaned_fields, dict):
            payload.update(cleaned_fields)
        line = json.dumps(payload, ensure_ascii=False)
        target = self.path_for_date(day)
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return payload

    def read_day(self, date_str: str | None = None) -> list[dict[str, Any]]:
        target = self.path_for_date(date_str)
        if not target.exists():
            return []
        records: list[dict[str, Any]] = []
        with self._lock:
            text = target.read_text(encoding="utf-8")
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except Exception:
                continue
        return records

    def summarize_day(self, date_str: str | None = None) -> dict[str, Any]:
        day = date_str or datetime.now().strftime("%Y%m%d")
        events = self.read_day(day)
        event_counts: Counter[str] = Counter()
        tick_ignited_by_track: Counter[str] = Counter()
        tick_triggered_records: list[dict[str, Any]] = []
        silent_reasons: Counter[str] = Counter()
        blocked_facts: list[dict[str, Any]] = []
        user_turns = 0
        due_mismatch_count = 0
        last_canary: dict[str, Any] | None = None

        for ev in events:
            name = str(ev.get("event", ""))
            event_counts[name] += 1
            if name == "user_turn":
                user_turns += 1
                for d in ev.get("due_audit") or []:
                    if isinstance(d, dict) and d.get("ok") is False:
                        due_mismatch_count += 1
            elif name == "tick":
                if ev.get("ignited"):
                    tick_ignited_by_track[str(ev.get("track") or "unknown")] += 1
                    tick_triggered_records.append(
                        {
                            "ts_local": ev.get("ts_local"),
                            "track": ev.get("track"),
                            "triggered_record_id": ev.get("triggered_record_id"),
                            "score": ev.get("score"),
                            "summary_30": ev.get("summary_30", ""),
                        }
                    )
                else:
                    reason = str(ev.get("cooldown_reason") or ev.get("reason") or "unknown")
                    silent_reasons[reason] += 1
            elif name == "blocked_fact":
                blocked_facts.append(
                    {
                        "ts_local": ev.get("ts_local"),
                        "content": ev.get("content", ""),
                        "importance": ev.get("importance"),
                        "floor": ev.get("floor"),
                        "turn_kind": ev.get("turn_kind"),
                    }
                )
            elif name == "canary":
                last_canary = {k: v for k, v in ev.items() if k not in ("event", "session")}

        return {
            "date": day,
            "session": self.session,
            "total_events": len(events),
            "event_counts": dict(event_counts),
            "user_turns": user_turns,
            "tick_ignited_by_track": dict(tick_ignited_by_track),
            "tick_triggered_records": tick_triggered_records,
            "silent_reasons": dict(silent_reasons),
            "blocked_facts": blocked_facts,
            "due_mismatch_count": due_mismatch_count,
            "last_canary": last_canary,
        }
