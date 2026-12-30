"""离线视觉演示剧本、种子数据与逐步演示驱动器。"""
from __future__ import annotations

import json
import re
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from gnw_lite.llm import BroadcastContext
from gnw_lite.models import Record, RecordKind, TrackType
from gnw_lite.store import GNWStore

DEMO_GOAL = "推进飞控姿态解算调试"

DEMO_STEPS: list[tuple[str, ...]] = [
    ("chat", "今天通勤又堵了一个小时，天气也闷。"),
    ("chat", "我把主力环境从 Keil 换成 VSCode 了。"),
    ("chat", "刚把原理图发去评审了，两小时后提醒我复查线束。"),
    ("tick",),
    ("tick",),
]

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3}
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_HOURS_RE = re.compile(r"(\d+|两|二|一|三)\s*小时后")
_REMIND_CONTENT_RE = re.compile(r"提醒我(.+?)[。.!！]?$")


def _wrap_response(proposal: dict[str, Any], reply: str) -> str:
    payload = json.dumps(proposal, ensure_ascii=False)
    return f"<workspace_update>\n{payload}\n</workspace_update>\n{reply}"


def _empty_proposal() -> dict[str, Any]:
    return {
        "goal": None,
        "next_focus": [],
        "invalidate_ids": [],
        "complete_task_ids": [],
        "memory_candidates": [],
    }


def violet_mock_handler(ctx: BroadcastContext) -> str:
    """确定性离线剧本处理器（供 --mock 与单元测试使用）。"""
    proposal = _empty_proposal()

    if ctx.track == TrackType.ALARM:
        names = "、".join(s.content for s in ctx.slots) or "约定事项"
        return _wrap_response(
            proposal,
            f"此前约好的时间快到了，{names}的事项现在方便处理吗？",
        )

    if ctx.track == TrackType.BACKGROUND:
        hint = ctx.slots[0].content if ctx.slots else "之前的线索"
        return _wrap_response(
            proposal,
            f"之前您提过{hint}，调试前或许能派上用场。",
        )

    msg = (ctx.user_message or "").strip()

    # 1. 流水账/通勤/天气（故意给 importance=0.30，触发内核 0.50 写入门禁）
    if any(k in msg for k in ("天气", "通勤", "堵")):
        proposal["memory_candidates"] = [
            {
                "kind": "fact",
                "content": "今天通勤堵车一小时",
                "keywords": ["通勤", "堵车"],
                "importance": 0.3,
                "due_at": None,
                "due_in_minutes": None,
            }
        ]
        return _wrap_response(proposal, "辛苦了，路上慢一点。")

    # 2. 改口 / 更换工具或偏好
    if any(k in msg for k in ("换成", "改用", "不用")):
        ascii_words = [w.lower() for w in _ASCII_WORD_RE.findall(msg)]
        matched_ids: list[str] = []
        for s in ctx.slots:
            if s.kind == RecordKind.FACT:
                lowered = s.content.lower()
                if any(w in lowered for w in ascii_words):
                    matched_ids.append(s.record_id)
        if matched_ids:
            proposal["invalidate_ids"] = matched_ids
            lower_msg = msg.lower()
            if "keil" in lower_msg and "vscode" in lower_msg:
                reply = "已经为您把主力环境从 Keil 换成 VSCode 了。从前那条旧记录我已顺手划去。"
            else:
                reply = "好，按你说的改过来了，旧记录我已顺手划去。"
            return _wrap_response(proposal, reply)

    # 3. 定时提醒（相对分钟）
    hours_match = _HOURS_RE.search(msg)
    if "提醒" in msg and hours_match:
        raw_num = hours_match.group(1)
        hours = _CN_NUM.get(raw_num)
        if hours is None:
            hours = int(raw_num)
        content_match = _REMIND_CONTENT_RE.search(msg)
        task_content = content_match.group(1).strip() if content_match else "待办事项"
        proposal["memory_candidates"] = [
            {
                "kind": "task",
                "content": task_content,
                "keywords": [task_content],
                "importance": 0.8,
                "due_at": None,
                "due_in_minutes": float(hours * 60),
            }
        ]
        return _wrap_response(proposal, f"好，{raw_num}小时后我会提醒你{task_content}。")

    # 4. 任务销号
    if any(k in msg for k in ("办完", "做完", "已办")):
        task_ids = [s.record_id for s in ctx.slots if s.kind == RecordKind.TASK]
        if task_ids:
            proposal["complete_task_ids"] = task_ids
            return _wrap_response(proposal, "好，这件事我已经替你划掉了。")

    return _wrap_response(proposal, "嗯，我记下了。")


def seed_demo(store: GNWStore, session_id: str) -> bool:
    """仅当库中无任何活跃 fact/task 时播种演示数据，返回是否实际写入。"""
    if store.list_active_memories(session_id):
        return False

    now = store.clock.now()
    store.mutate_workspace_with_retry(
        session_id,
        lambda w: w.model_copy(update={"current_goal": DEMO_GOAL}),
    )

    facts = [
        ("原主力用 Keil MDK 开发飞控固件", ["Keil", "主力环境"], 0.70, 72 * 3600),
        ("卡尔曼过程噪声未做温漂标定", ["卡尔曼", "温漂"], 0.85, 30 * 3600),
        ("主控板周末重新走线", ["主控板", "走线"], 0.70, 20 * 3600),
        ("卡尔曼的 R 矩阵还没做飞行验证", [DEMO_GOAL, "R 矩阵"], 0.90, 48 * 3600),
    ]
    for content, keywords, importance, age_sec in facts:
        ts = now - age_sec
        store.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.FACT,
                content=content,
                keywords=keywords,
                importance=importance,
                last_accessed_at=ts,
                created_at=ts,
            )
        )
    return True


class DemoRunner(QObject):
    """逐步驱动 DEMO_STEPS：等上一轮 turn_ready 落定后再发下一步。"""

    finished = Signal()

    def __init__(self, main_window, controller, steps: list[tuple[str, ...]] | None = None, parent=None) -> None:
        super().__init__(parent)
        self._win = main_window
        self._ctrl = controller
        self._steps = list(steps or DEMO_STEPS)
        self._idx = 0
        self._started = False
        self._waiting_kind: str | None = None
        self._ctrl.turn_ready.connect(self._on_turn_ready)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        QTimer.singleShot(120, self._advance)

    def _advance(self) -> None:
        if self._idx >= len(self._steps):
            self.finished.emit()
            return
        step = self._steps[self._idx]
        self._idx += 1
        kind = step[0]
        self._waiting_kind = kind
        if kind == "chat":
            self._win.send_text(step[1])
        elif kind == "tick":
            self._ctrl.submit_tick()
        else:
            self._waiting_kind = None
            QTimer.singleShot(50, self._advance)

    def _on_turn_ready(self, turn) -> None:
        if not self._started or self._waiting_kind is None:
            return
        if getattr(turn, "kind", None) != self._waiting_kind:
            return
        self._waiting_kind = None
        if self._idx >= len(self._steps):
            QTimer.singleShot(150, self.finished.emit)
        else:
            QTimer.singleShot(150, self._advance)
