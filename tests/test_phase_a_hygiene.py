"""v1.6.0 Phase A 专项测试：时间与上下文隔离、后台防复读、过期退场与 tick 遥测。"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from gnw_lite.attention import (
    AttentionEngine,
    RelevanceScorer,
    compute_urgency,
    is_bg_ineligible_fact,
)
from gnw_lite.engine import (
    DESKTOP_BG_DAILY_BUDGET,
    DESKTOP_BG_PACE_SECONDS,
    GNWEngine,
)
from gnw_lite.llm import (
    DEFAULT_SEED_GOAL,
    ScriptedMockAdapter,
    build_broadcast_prompt,
)
from gnw_lite.models import (
    DialogueRole,
    Record,
    RecordKind,
    RecordStatus,
    TrackType,
    VirtualClock,
)
from gnw_lite.store import GNWStore
from ui_violet.controller import StudyController
from ui_violet.mock_script import violet_mock_handler
from ui_violet.obs_logger import ObsLogger
from ui_violet.widgets.drawers import NotesDrawer

TZ_CST = timezone(timedelta(hours=8))


def _ts_cst(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=TZ_CST).timestamp()


class _RecordingScorer(RelevanceScorer):
    """可控打分器：记录收到的 query，并按预设相关性字典返回。"""

    def __init__(self, rel_map: dict[str, float], *, bg_and: bool = False) -> None:
        self.rel_map = dict(rel_map)
        self.queries: list[str] = []
        self.background_gate_mode = "and" if bg_and else "product"

    def retrieve_and_score_relevance(self, store, session_id, query, *, limit=30):
        self.queries.append(query)
        out = []
        for rec in store.list_active_memories(session_id):
            rel = self.rel_map.get(rec.id, 0.0)
            if rel > 0.0:
                out.append((rec, rel))
        return out

    def score_background(self, store, session_id, query):
        return self.retrieve_and_score_relevance(store, session_id, query)


# ------------------------------------------------------------------
# 1. 时间与上下文隔离（昨夜 00:06 建单 -> 次日 11:22 触发 alarm）
# ------------------------------------------------------------------


def test_alarm_overnight_truncates_bedtime_chat_and_shows_morning_local_header(tmp_path: Path) -> None:
    t_night = _ts_cst(2026, 12, 14, 0, 6)
    clock = VirtualClock(t_night)
    store = GNWStore(tmp_path / "alarm_overnight.db", clock=clock)
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter, local_tz=TZ_CST)
    sid = "s_overnight"

    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)
    store.insert_dialogue(sid, role=DialogueRole.USER, content="我准备睡觉了，晚安", track=TrackType.USER_INPUT)
    store.insert_dialogue(sid, role=DialogueRole.ASSISTANT, content="晚安，早点休息。", track=TrackType.USER_INPUT)

    # 凌晨 00:06 建单，10 小时后（10:06）到期
    store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="过一遍控制电机题库",
            importance=0.80,
            due_at=_ts_cst(2026, 12, 14, 10, 6),
            last_accessed_at=t_night,
            created_at=t_night,
        )
    )

    # 推进至上午 11:22（距上一轮用户发言超过 11 小时）
    clock.set_time(_ts_cst(2026, 12, 14, 11, 22))
    res = engine.tick(sid)
    assert res.ignited is True
    assert res.track == TrackType.ALARM

    ctx = adapter.call_history[-1]
    assert ctx.user_dialogues == []

    _, user_prompt = build_broadcast_prompt(ctx)
    assert "当前本地时间: 2026-12-14 11:22（上午，UTC+8）" in user_prompt
    assert "当前UTC时间:" not in user_prompt
    assert "我准备睡觉了，晚安" not in user_prompt


def test_alarm_within_2h_same_day_keeps_dialogues_with_hhmm_prefix(tmp_path: Path) -> None:
    t_chat = _ts_cst(2026, 12, 14, 10, 30)
    clock = VirtualClock(t_chat)
    store = GNWStore(tmp_path / "alarm_same_day.db", clock=clock)
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter, local_tz=TZ_CST)
    sid = "s_same_day"

    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)
    store.insert_dialogue(sid, role=DialogueRole.USER, content="上午先看两章题库", track=TrackType.USER_INPUT)
    store.insert_dialogue(sid, role=DialogueRole.ASSISTANT, content="好，我记着时间。", track=TrackType.USER_INPUT)
    store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="复查电机题库标红题",
            importance=0.80,
            due_at=_ts_cst(2026, 12, 14, 12, 0),
            last_accessed_at=t_chat,
            created_at=t_chat,
        )
    )

    # 52 分钟后（同一自然日且 <= 2h）
    clock.set_time(_ts_cst(2026, 12, 14, 11, 22))
    res = engine.tick(sid)
    assert res.ignited and res.track == TrackType.ALARM
    ctx = adapter.call_history[-1]
    assert len(ctx.user_dialogues) == 2

    _, user_prompt = build_broadcast_prompt(ctx)
    assert "[10:30] 用户: 上午先看两章题库" in user_prompt
    assert "[10:30] 薇尔莉特: 好，我记着时间。" in user_prompt


def test_alarm_crossed_local_day_under_2h_truncates_but_user_input_never_truncates(tmp_path: Path) -> None:
    t_late = _ts_cst(2026, 12, 14, 23, 30)
    clock = VirtualClock(t_late)
    store = GNWStore(tmp_path / "cross_day.db", clock=clock)
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter, local_tz=TZ_CST)
    sid = "s_cross"

    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)
    store.insert_dialogue(sid, role=DialogueRole.USER, content="今晚太困了", track=TrackType.USER_INPUT)
    store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="零点提交实验数据",
            importance=0.85,
            due_at=_ts_cst(2026, 12, 15, 0, 30),
            last_accessed_at=t_late,
            created_at=t_late,
        )
    )

    # 仅过 50 分钟，但已跨本地自然日（12-14 23:30 -> 12-15 00:20）
    clock.set_time(_ts_cst(2026, 12, 15, 0, 20))
    res_alarm = engine.tick(sid)
    assert res_alarm.ignited and res_alarm.track == TrackType.ALARM
    assert adapter.call_history[-1].user_dialogues == []

    # 次日上午 10:00 用户主动说话：USER_INPUT 轨道绝不截断历史，且头部带本地上午时间
    clock.set_time(_ts_cst(2026, 12, 15, 10, 0))
    res_user = engine.handle_user_input(sid, "昨晚那个数据我补传好了")
    assert res_user.ignited and res_user.track == TrackType.USER_INPUT
    ctx_user = adapter.call_history[-1]
    assert any("今晚太困了" in d.content for d in ctx_user.user_dialogues)
    _, usr_prompt = build_broadcast_prompt(ctx_user)
    assert "当前本地时间: 2026-12-15 10:00（上午，UTC+8）" in usr_prompt


# ------------------------------------------------------------------
# 2. background 主题向量冷却 + 全局不应期 + 不再回灌自主提醒 + 默认目标不稀释
# ------------------------------------------------------------------


def test_background_topic_vector_cooldown_pace_budget_and_no_reminder_echo(tmp_path: Path) -> None:
    t0 = _ts_cst(2026, 12, 14, 9, 0)
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "bg_hygiene.db", clock=clock)
    adapter = ScriptedMockAdapter()
    sid = "s_bg"
    store.get_or_create_workspace(sid, seed_goal="推进硬件联调与测试")

    # 两条同主题分身（cos ≈ 0.95 >= 0.78）+ 一条正交主题（cos = 0.0）
    f1 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="头显无线串流在空场景运行一段时间会掉线",
            importance=0.90,
            last_accessed_at=t0 - 48 * 3600,
            created_at=t0 - 48 * 3600,
            meta={"embedding": [1.0, 0.0, 0.0]},
        )
    )
    f2_dup = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="串流机身发热后怀疑过热降频导致画面断开",
            importance=0.90,
            last_accessed_at=t0 - 47 * 3600,
            created_at=t0 - 47 * 3600,
            meta={"embedding": [0.95, 0.31225, 0.0]},  # cos(f1, f2_dup) = 0.95 >= 0.78
        )
    )
    f3_other = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="多导仪电极片需要在正式实验前校准基线",
            importance=0.85,
            last_accessed_at=t0 - 46 * 3600,
            created_at=t0 - 46 * 3600,
            meta={"embedding": [0.0, 0.0, 1.0]},  # cos = 0.0
        )
    )
    f4_muted = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="头显电池续航大约两小时需要充电",
            importance=0.95,
            last_accessed_at=t0 - 45 * 3600,
            created_at=t0 - 45 * 3600,
            meta={"embedding": [0.0, 1.0, 0.0], "bg_muted": True},
        )
    )
    f5_terminal = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="客户端图片粘贴和引用功能已改造完成",
            importance=0.95,
            last_accessed_at=t0 - 44 * 3600,
            created_at=t0 - 44 * 3600,
            meta={"embedding": [0.0, 1.0, 0.0]},
        )
    )
    assert is_bg_ineligible_fact(f4_muted) is True
    assert is_bg_ineligible_fact(f5_terminal) is True

    scorer = _RecordingScorer(
        {
            f1.id: 1.0,
            f2_dup.id: 0.99,
            f3_other.id: 0.90,
            f4_muted.id: 1.0,
            f5_terminal.id: 1.0,
        }
    )
    engine = GNWEngine(
        store,
        adapter,
        attention=AttentionEngine(scorer=scorer),
        bg_pace_seconds=DESKTOP_BG_PACE_SECONDS,  # 150 分钟
        bg_daily_budget=2,
        local_tz=TZ_CST,
    )

    # 预先写入一条 10 分钟前的自主提醒，验证 BACKGROUND 绝不回灌它
    store.insert_dialogue(
        sid,
        role=DialogueRole.ASSISTANT,
        content="此前播报过的自主提醒哨兵句",
        track=TrackType.BACKGROUND,
    )

    # 第 1 次 tick：应播报 f1（f4_muted 和 f5_terminal 被过滤）
    r1 = engine.tick(sid)
    assert r1.ignited and r1.track == TrackType.BACKGROUND
    assert r1.slots[0].record_id == f1.id
    ctx1 = adapter.call_history[-1]
    assert ctx1.latest_autonomous_reminder is None
    _, p1 = build_broadcast_prompt(ctx1)
    assert "此前播报过的自主提醒哨兵句" not in p1

    # 推进 149 分钟（未满 150 分钟全局不应期）：静默
    clock.advance(minutes=149)
    r_pace = engine.tick(sid)
    assert r_pace.ignited is False
    assert r_pace.reason == "bg_pacing_cooldown"

    # 再推进 2 分钟（满 151 分钟）：f2_dup 因与 f1 cos=0.95>=0.78 被主题冷却跳过，轮到正交主题 f3_other！
    clock.advance(minutes=2)
    r2 = engine.tick(sid)
    assert r2.ignited and r2.track == TrackType.BACKGROUND
    assert r2.slots[0].record_id == f3_other.id
    assert adapter.call_history[-1].latest_autonomous_reminder is None

    # 再推进 160 分钟：单日预算（2 条）已用满，静默
    clock.advance(minutes=160)
    r3 = engine.tick(sid)
    assert r3.ignited is False
    assert r3.reason == "bg_daily_budget_exhausted"


def test_bg_topic_cooldown_blocks_only_sibling_and_reports_reason(tmp_path: Path) -> None:
    t0 = _ts_cst(2026, 12, 14, 9, 0)
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "bg_topic_only.db", clock=clock)
    adapter = ScriptedMockAdapter()
    sid = "s_topic_only"
    store.get_or_create_workspace(sid, seed_goal="测试主题冷却")

    f1 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="传感器供电线需要重新压接端子",
            importance=0.90,
            last_accessed_at=t0 - 48 * 3600,
            created_at=t0 - 48 * 3600,
            meta={"embedding": [1.0, 0.0]},
        )
    )
    f2 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="供电线束端子松动待重新压紧",
            importance=0.90,
            last_accessed_at=t0 - 47 * 3600,
            created_at=t0 - 47 * 3600,
            meta={"embedding": [0.92, 0.39]},  # cos = 0.92 >= 0.78
        )
    )
    scorer = _RecordingScorer({f1.id: 1.0, f2.id: 0.99})
    engine = GNWEngine(
        store,
        adapter,
        attention=AttentionEngine(scorer=scorer),
        bg_pace_seconds=60.0,
        bg_daily_budget=4,
    )

    r1 = engine.tick(sid)
    assert r1.ignited and r1.slots[0].record_id == f1.id

    clock.advance(minutes=10)
    r2 = engine.tick(sid)
    assert r2.ignited is False
    assert r2.reason == "bg_topic_cooldown"


def test_default_seed_goal_stripped_from_bg_query_when_next_focus_present(tmp_path: Path) -> None:
    t0 = _ts_cst(2026, 12, 14, 14, 0)
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "bg_query.db", clock=clock)
    adapter = ScriptedMockAdapter()
    scorer = _RecordingScorer({})
    engine = GNWEngine(store, adapter, attention=AttentionEngine(scorer=scorer))
    sid = "s_bgq"

    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)
    store.mutate_workspace_with_retry(
        sid,
        lambda w: w.model_copy(update={"next_focus": ["核对电机题库", "复查线束"]}),
    )
    engine.tick(sid)
    assert scorer.queries[-1] == "核对电机题库 复查线束"
    assert DEFAULT_SEED_GOAL not in scorer.queries[-1]

    # 若人工设定了自定义 current_goal，则保留拼接
    store.mutate_workspace_with_retry(
        sid,
        lambda w: w.model_copy(update={"current_goal": "冲刺电赛国奖"}),
    )
    engine.tick(sid)
    assert "冲刺电赛国奖" in scorer.queries[-1]
    assert "核对电机题库" in scorer.queries[-1]


# ------------------------------------------------------------------
# 3. 过期超 24h 任务收口后停止自动弹窗 + U_i 平滑衰减
# ------------------------------------------------------------------


def test_overdue_task_wrapup_once_then_retires_without_deleting(tmp_path: Path) -> None:
    t_due = _ts_cst(2026, 12, 14, 10, 0)
    clock = VirtualClock(t_due + 25 * 3600)  # 已过期 25 小时（在 24h~72h 窗口内）
    store = GNWStore(tmp_path / "overdue_retire.db", clock=clock)
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter, local_tz=TZ_CST)
    sid = "s_overdue"

    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)
    task = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="控制电机期末考试",
            importance=0.85,
            due_at=t_due,
            last_accessed_at=t_due - 3600,
            created_at=t_due - 3600,
        )
    )

    # 1. 第 1 次（超期 25h）：触发最后一次收口提醒
    r1 = engine.tick(sid)
    assert r1.ignited and r1.track == TrackType.ALARM
    assert r1.slots[0].record_id == task.id
    ctx1 = adapter.call_history[-1]
    assert ctx1.overdue_wrapup_ids == [task.id]
    _, p1 = build_broadcast_prompt(ctx1)
    assert "超期收口提示" in p1

    updated = store.get_record(task.id)
    assert updated is not None
    assert updated.status == RecordStatus.ACTIVE  # 绝不静默删记录
    assert updated.alarm_wrapup_sent is True
    assert updated.is_alarm_retired(clock.now()) is True

    # 2. 推进 20 小时（过完冷却，超期 45h）：已退场，不再自动弹窗
    clock.advance(hours=20)
    assert store.list_due_alarms(sid, clock.now()) == []
    r2 = engine.tick(sid)
    assert r2.track != TrackType.ALARM or not r2.ignited
    still_there = store.get_record(task.id)
    assert still_there is not None and still_there.status == RecordStatus.ACTIVE

    # 3. 另一条超期 > 72h 且从未提醒过的任务：直接退场不骚扰，保留 active
    t_old = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="四天前的旧待办",
            importance=0.70,
            due_at=clock.now() - 80 * 3600,
            last_accessed_at=clock.now() - 90 * 3600,
            created_at=clock.now() - 90 * 3600,
        )
    )
    assert t_old.is_alarm_retired(clock.now()) is True
    assert store.list_due_alarms(sid, clock.now()) == []


def test_compute_urgency_smooth_decay_after_24h_overdue() -> None:
    due = 1_800_000_000.0
    assert compute_urgency(due, due - 24 * 3600) == pytest.approx(0.20 + 0.80 * math.exp(-1.0), abs=1e-6)
    assert compute_urgency(due, due + 12 * 3600) == pytest.approx(1.0, abs=1e-9)
    assert compute_urgency(due, due + 24 * 3600) == pytest.approx(1.0, abs=1e-9)
    u48 = compute_urgency(due, due + 48 * 3600)
    u96 = compute_urgency(due, due + 96 * 3600)
    assert 0.20 < u96 < u48 < 1.0


# ------------------------------------------------------------------
# 4. ui_violet 桌面端默认节流、tick 遥测字段与手记抽屉操作闭环
# ------------------------------------------------------------------


def _wait_for(cond, timeout_s: float = 5.0) -> None:
    app = QApplication.instance()
    assert app is not None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("等待 Qt 信号超时")


def test_controller_desktop_defaults_tick_obs_fields_and_notes_actions(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    obs = ObsLogger(root=tmp_path / "obs", session="s_ui_phase_a")
    cfg = {
        "mode": "mock",
        "db": str(tmp_path / "ui_phase_a.db"),
        "scorer": "lexical",
        "session": "s_ui_phase_a",
        "tick_interval": 0,
        "tick_enabled": False,
        "seed_demo": True,
    }
    ctrl = StudyController(cfg, adapter=ScriptedMockAdapter(handler=violet_mock_handler), obs=obs)
    turns: list = []
    snaps: list[dict] = []
    ctrl.turn_ready.connect(turns.append)
    ctrl.snapshot_ready.connect(snaps.append)

    try:
        ctrl.start()
        _wait_for(lambda: len(snaps) >= 1)

        # 验证桌面端生产默认：150min / 每日 4 条
        assert ctrl.worker.engine is not None
        assert ctrl.worker.engine.bg_pace_seconds == pytest.approx(DESKTOP_BG_PACE_SECONDS)
        assert ctrl.worker.engine.bg_daily_budget == DESKTOP_BG_DAILY_BUDGET
        assert snaps[-1]["budget"] == DESKTOP_BG_DAILY_BUDGET

        # 先发一句带待办的话（由 mock 剧本创建 1 条临期任务），再触发 alarm + bg + silent 三次 tick
        before_chat = len(turns)
        ctrl.submit_chat("刚把原理图发去评审了，两小时后提醒我复查线束。")
        _wait_for(lambda b=before_chat: len(turns) > b)

        for _ in range(3):
            before = len(turns)
            ctrl.submit_tick()
            _wait_for(lambda b=before: len(turns) > b)

        tick_evs = [e for e in obs.read_day() if e.get("event") == "tick"]
        assert len(tick_evs) == 3
        ignited_ticks = [e for e in tick_evs if e.get("ignited")]
        silent_ticks = [e for e in tick_evs if not e.get("ignited")]
        assert len(ignited_ticks) >= 1
        assert len(silent_ticks) >= 1

        for ev in ignited_ticks:
            assert ev["triggered_record_id"] is not None
            assert ev["score"] is not None
            assert ev["cooldown_reason"] == ""
            assert isinstance(ev["summary_30"], str) and len(ev["summary_30"]) > 0
            assert len(ev["summary_30"]) <= 31  # 30 chars + optional '…'

        for ev in silent_ticks:
            assert ev["triggered_record_id"] is None
            assert ev["score"] is None
            assert ev["cooldown_reason"] != ""
            assert ev["summary_30"] == ""

        # 手记抽屉手动操作：bg_muted 切换、划去与销号
        mems = snaps[-1]["memories"]
        facts = [m for m in mems if m["kind"] == "fact"]
        tasks = [m for m in mems if m["kind"] == "task"]
        assert facts and tasks

        fid = facts[0]["id"]
        tid = tasks[0]["id"]

        ctrl.set_record_bg_muted(fid, True)
        _wait_for(lambda: any(m["id"] == fid and m["bg_muted"] for m in snaps[-1]["memories"]))
        muted_fact = next(m for m in snaps[-1]["memories"] if m["id"] == fid)
        assert muted_fact["bg_muted"] is True

        # 渲染 NotesDrawer 无异常
        drawer = NotesDrawer()
        drawer.update_snapshot(snaps[-1])
        assert drawer.fact_list.count() >= 1
        assert drawer.todo_list.count() >= 1
        drawer.close()

        ctrl.mark_record_done(tid)
        _wait_for(lambda: all(m["id"] != tid for m in snaps[-1]["memories"]))
        assert all(m["id"] != tid for m in snaps[-1]["memories"])

        ctrl.supersede_record(fid)
        _wait_for(lambda: all(m["id"] != fid for m in snaps[-1]["memories"]))
        assert all(m["id"] != fid for m in snaps[-1]["memories"])

        summary = obs.summarize_day()
        assert len(summary["tick_triggered_records"]) == len(ignited_ticks)
    finally:
        ctrl.shutdown()
        app.processEvents()
