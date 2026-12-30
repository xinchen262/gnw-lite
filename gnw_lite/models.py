from __future__ import annotations

import math
import time
import uuid
from abc import ABC, abstractmethod
from datetime import date, datetime, timezone, tzinfo
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# v1.5.1 冻结固定停用词表（全局唯一真源）
STOPWORDS: frozenset[str] = frozenset(
    {
        "的", "了", "在", "是", "我", "你", "他", "她", "它", "们",
        "这", "那", "有", "和", "与", "就", "都", "而", "及", "着",
        "或", "吗", "呢", "吧", "啊", "哦",
    }
)

# v1.5.1 冻结状态变更 / 否定豁免词表
NEGATION_MARKERS: tuple[str, ...] = (
    "不", "没", "别", "戒", "取消", "改为", "换成", "搬到", "离开", "停止", "结束",
)


def clean_text(text: str) -> str:
    """全链路唯一文本清洗函数：剔除空白、标点符号与固定停用词，英文字母统一小写。"""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        if not ch.isalnum():
            continue
        low = ch.lower()
        if low in STOPWORDS:
            continue
        out.append(low)
    return "".join(out)


def has_negation_marker(raw_text: str) -> bool:
    """基于原始文本检测否定或状态变更标记（用于 MMR 0.45 相似跳过豁免）。"""
    return any(marker in raw_text for marker in NEGATION_MARKERS)


def _require_finite(value: float, name: str = "value") -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值，收到: {value}")
    return float(value)


def _assert_no_nonfinite_nested(value: Any, path: str = "meta") -> Any:
    """递归拦截任意嵌套层级的 NaN / Inf，补齐 Pydantic allow_inf_nan 对 dict[str, Any] 的盲区。"""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} 包含非法非有限浮点数: {value}")
        return value
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_no_nonfinite_nested(v, f"{path}.{k}")
        return value
    if isinstance(value, (list, tuple, set)):
        for idx, item in enumerate(value):
            _assert_no_nonfinite_nested(item, f"{path}[{idx}]")
        return value
    return value


def epoch_to_iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(_require_finite(epoch, "epoch"), tz=timezone.utc).isoformat()


def _epoch_to_local_dt(epoch: float, tz: tzinfo | None = None) -> datetime:
    ts = _require_finite(epoch, "epoch")
    if tz is not None:
        return datetime.fromtimestamp(ts, tz=tz)
    return datetime.fromtimestamp(ts).astimezone()


def _format_utc_offset(dt: datetime) -> str:
    offset = dt.utcoffset()
    if offset is None:
        return "UTC"
    total_minutes = int(round(offset.total_seconds() / 60.0))
    sign = "+" if total_minutes >= 0 else "-"
    abs_min = abs(total_minutes)
    hours, mins = divmod(abs_min, 60)
    if mins == 0:
        return f"UTC{sign}{hours}"
    return f"UTC{sign}{hours}:{mins:02d}"


def format_local_time_label(epoch: float, tz: tzinfo | None = None) -> str:
    """格式化本地时间 + 中文时段标签 + 时区（例：2026-12-14 11:22（上午，UTC+8））。"""
    dt = _epoch_to_local_dt(epoch, tz)
    hour = dt.hour
    if hour < 5:
        period = "凌晨"
    elif hour < 8:
        period = "清晨"
    elif hour < 12:
        period = "上午"
    elif hour < 14:
        period = "中午"
    elif hour < 18:
        period = "下午"
    elif hour < 23:
        period = "晚上"
    else:
        period = "深夜"
    return f"{dt.strftime('%Y-%m-%d %H:%M')}（{period}，{_format_utc_offset(dt)}）"


def format_local_hhmm(epoch: float, tz: tzinfo | None = None) -> str:
    return _epoch_to_local_dt(epoch, tz).strftime("%H:%M")


def local_calendar_date(epoch: float, tz: tzinfo | None = None) -> date:
    return _epoch_to_local_dt(epoch, tz).date()


class Clock(ABC):
    @abstractmethod
    def now(self) -> float:
        """返回当前 UTC epoch 秒数。"""


class SystemClock(Clock):
    def now(self) -> float:
        return time.time()


class VirtualClock(Clock):
    def __init__(self, initial_epoch: float = 1_767_225_600.0) -> None:
        self._current: float = _require_finite(initial_epoch, "initial_epoch")

    def now(self) -> float:
        return self._current

    def advance(self, *, seconds: float = 0.0, minutes: float = 0.0, hours: float = 0.0) -> float:
        delta = (
            _require_finite(seconds, "seconds")
            + _require_finite(minutes, "minutes") * 60.0
            + _require_finite(hours, "hours") * 3600.0
        )
        if delta < 0:
            raise ValueError("VirtualClock 不允许时间倒流")
        self._current += delta
        return self._current

    def set_time(self, epoch: float) -> float:
        target = _require_finite(epoch, "epoch")
        if target < self._current:
            raise ValueError("VirtualClock 不允许时间倒流")
        self._current = target
        return self._current


class TrackType(str, Enum):
    USER_INPUT = "user_input"
    ALARM = "alarm"
    BACKGROUND = "background"


class DialogueRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class RecordKind(str, Enum):
    FACT = "fact"
    TASK = "task"
    DIALOGUE = "dialogue"
    IGNITION_LOG = "ignition_log"


class RecordStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DONE = "done"


class DiscardReason(str, Enum):
    EXPIRED_24H = "expired_24h"
    INACTIVE_STATUS = "inactive_status"
    IN_COOLDOWN = "in_cooldown"
    TOPIC_COOLDOWN = "topic_cooldown"
    BG_MUTED = "bg_muted"
    NOT_NOVEL = "not_novel"
    QUEUE_OVERFLOW = "queue_overflow"


class StrictModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class PendingBgItem(StrictModel):
    record_id: str = Field(min_length=1)
    content: str
    score: float = Field(ge=0.0)
    source_goal: str
    enqueued_at: float

    def sort_key(self) -> tuple[float, float, str]:
        return (-self.score, self.enqueued_at, self.record_id)


class WorkspaceSlot(StrictModel):
    record_id: str = Field(min_length=1)
    kind: RecordKind
    content: str
    score: float = Field(ge=0.0)
    due_at: float | None = None


class Workspace(StrictModel):
    session_id: str = Field(min_length=1)
    current_goal: str = ""
    next_focus: list[str] = Field(default_factory=list)
    active_slots: list[WorkspaceSlot] = Field(default_factory=list, max_length=3)
    pending_bg_queue: list[PendingBgItem] = Field(default_factory=list, max_length=5)
    ignition_count: int = Field(default=0, ge=0)
    last_ignition_at: float | None = None
    last_bg_broadcast_at: float | None = None
    version: int = Field(default=1, ge=1)
    updated_at: float = 0.0


def compute_bg_backoff_hours(bg_surface_count: int) -> float:
    if bg_surface_count <= 0:
        return 0.0
    exponent = min(bg_surface_count - 1, 10)
    return min(24.0 * (2**exponent), 168.0)


def compute_bg_cooldown_until(last_surfaced_at: float | None, bg_surface_count: int) -> float:
    if last_surfaced_at is None:
        return 0.0
    effective_hours = max(24.0, compute_bg_backoff_hours(bg_surface_count))
    return last_surfaced_at + effective_hours * 3600.0


def compute_alarm_cooldown_hours(reminder_count: int) -> float:
    if reminder_count <= 0:
        return 0.0
    exponent = min(reminder_count - 1, 10)
    return min(4.0 * (2**exponent), 16.0)


class Record(StrictModel):
    id: str = Field(default_factory=lambda: f"rec_{uuid.uuid4().hex[:12]}", min_length=1)
    session_id: str = Field(min_length=1)
    kind: RecordKind
    status: RecordStatus = RecordStatus.ACTIVE
    content: str
    keywords: list[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    due_at: float | None = None
    last_accessed_at: float
    raw_prompt: str | None = None
    raw_response: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: float

    @field_validator("keywords")
    @classmethod
    def _strip_empty_keywords(cls, value: list[str]) -> list[str]:
        return [k.strip() for k in value if k and k.strip()]

    @field_validator("meta")
    @classmethod
    def _validate_meta_finite(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _assert_no_nonfinite_nested(value, "meta")

    @property
    def reminder_count(self) -> int:
        return int(self.meta.get("reminder_count", 0))

    @property
    def last_reminded_at(self) -> float | None:
        val = self.meta.get("last_reminded_at")
        return float(val) if val is not None else None

    @property
    def bg_surface_count(self) -> int:
        return int(self.meta.get("bg_surface_count", 0))

    @property
    def last_surfaced_at(self) -> float | None:
        val = self.meta.get("last_surfaced_at")
        return float(val) if val is not None else None

    @property
    def alarm_wrapup_sent(self) -> bool:
        return bool(self.meta.get("alarm_wrapup_sent", False))

    @property
    def bg_muted(self) -> bool:
        return bool(self.meta.get("bg_muted", False))

    def is_bg_in_cooldown(self, now_epoch: float) -> bool:
        _require_finite(now_epoch, "now_epoch")
        until = compute_bg_cooldown_until(self.last_surfaced_at, self.bg_surface_count)
        return now_epoch < until

    def is_alarm_in_cooldown(self, now_epoch: float) -> bool:
        _require_finite(now_epoch, "now_epoch")
        if self.last_reminded_at is None or self.reminder_count <= 0:
            return False
        until = self.last_reminded_at + compute_alarm_cooldown_hours(self.reminder_count) * 3600.0
        return now_epoch < until

    def is_alarm_overdue_24h(self, now_epoch: float) -> bool:
        _require_finite(now_epoch, "now_epoch")
        if self.due_at is None:
            return False
        return (now_epoch - self.due_at) >= 24.0 * 3600.0

    def is_alarm_retired(self, now_epoch: float) -> bool:
        """
        v1.6.0 Phase A 过期任务平滑退场：
        - 过期 < 24h：正常 4h→8h→16h 退避；
        - 过期 24h~72h：最多允许 1 次收口提醒（alarm_wrapup_sent=True 后退场）；
        - 过期 > 72h：自动移出弹窗队列（记录保持 active，不静默删除）。
        """
        _require_finite(now_epoch, "now_epoch")
        if self.due_at is None:
            return False
        overdue_sec = now_epoch - self.due_at
        if overdue_sec < 24.0 * 3600.0:
            return False
        if self.alarm_wrapup_sent:
            return True
        if overdue_sec > 72.0 * 3600.0:
            return True
        return False


IMPORTANCE_TIER_MAP: dict[str, float] = {
    "noise": 0.25,
    "ephemeral": 0.45,
    "normal": 0.70,
    "critical": 0.90,
}


class MemoryProposal(StrictModel):
    kind: Literal["fact", "task"] = "fact"
    content: str = Field(min_length=1)
    keywords: list[str] = Field(default_factory=list)
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    due_at: float | None = None
    # v1.5.3：优先用相对分钟数，内核按 now_epoch + minutes*60 确定性换算，
    # 避免模型自己把「两小时后」算成错误的绝对 epoch。
    due_in_minutes: float | None = Field(default=None, ge=0.0)

    @field_validator("importance", mode="before")
    @classmethod
    def _parse_importance_tier_or_float(cls, value: Any) -> Any:
        """v1.6.0 离散重要度映射，同时向后兼容 0.0~1.0 旧浮点。"""
        if isinstance(value, str):
            key = value.strip().lower()
            if key in IMPORTANCE_TIER_MAP:
                return IMPORTANCE_TIER_MAP[key]
            try:
                return float(key)
            except ValueError as exc:
                raise ValueError(
                    f"importance 仅支持 {sorted(IMPORTANCE_TIER_MAP)} 或 0.0~1.0 数值，收到: {value!r}"
                ) from exc
        return value


class WorkspaceUpdateProposal(StrictModel):
    goal: str | None = None
    next_focus: list[str] = Field(default_factory=list)
    invalidate_ids: list[str] = Field(default_factory=list)
    complete_task_ids: list[str] = Field(default_factory=list)
    memory_candidates: list[MemoryProposal] = Field(default_factory=list)