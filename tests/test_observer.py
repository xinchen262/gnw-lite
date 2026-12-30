"""L1-B 专项测试：桌面旁观器、今日见闻环、垂帘静默与动态轨道三共振。"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from gnw_lite.attention import AttentionEngine, RelevanceScorer
from gnw_lite.engine import DESKTOP_BG_PACE_SECONDS, GNWEngine
from gnw_lite.llm import (
    DEFAULT_SEED_GOAL,
    HARD_CONSTRAINT,
    SEED_PERSONA_VIOLET,
    SYSTEM_PERSONA_V153,
    BroadcastContext,
    ScriptedMockAdapter,
    build_broadcast_prompt,
)
from gnw_lite.models import Record, RecordKind, TrackType, VirtualClock
from gnw_lite.store import GNWStore
from ui_violet.controller import StudyController
from ui_violet.main_window import MainWindow
from ui_violet.mock_script import violet_mock_handler
from ui_violet.obs_logger import ObsLogger
from ui_violet.observer import (
    DesktopObserver,
    ForegroundSample,
    ObserverRules,
    SensoryRing,
    clean_browser_title,
    clean_desktop_title,
    classify_sample,
)

TZ_CST = timezone(timedelta(hours=8))


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _ts_cst(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=TZ_CST).timestamp()


class _FakeClock:
    def __init__(self, start: float) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


# ------------------------------------------------------------------
# 1. 三层归类与标题清洗（社交隐私折叠、浏览器清洗、自身与系统壳过滤）
# ------------------------------------------------------------------


@pytest.mark.parametrize("proc", ["WeChat.exe", "weixin.exe", "QQ.exe", "TIM.exe", "Telegram.exe", "Discord.exe"])
def test_social_apps_folded_with_zero_title_residue(proc: str, qapp) -> None:
    secret_title = "张三 - 私密聊天群 - 密码12345"
    sample = ForegroundSample(pid=9999, process_name=proc, title=secret_title, idle_seconds=0.0)
    ctx = classify_sample(sample, self_pid=1000)
    assert ctx is not None
    assert ctx.category == "social"
    assert ctx.label == "正在使用社交软件"
    assert "张三" not in ctx.label and "私密" not in ctx.label

    # 连续驻留 120s（超过 90s 门禁）也绝不发射 context_stabilized 动态共振，且 snapshot/ring 无原始标题
    fc = _FakeClock(_ts_cst(2026, 12, 21, 14, 0))
    obs = DesktopObserver(
        dwell_threshold_sec=90.0,
        ring_focus_sec=100.0,
        sampler_fn=lambda: sample,
        now_fn=fc.now,
        self_pid=1000,
        local_tz=TZ_CST,
    )
    emitted: list[tuple[str, str]] = []
    obs.context_stabilized.connect(lambda lbl, cat: emitted.append((lbl, cat)))

    obs.poll_once()
    for _ in range(30):  # 30 * 4s = 120s
        fc.advance(4.0)
        obs.poll_once()

    assert emitted == []  # social 严禁触发轨道三动态共振
    snap_json = json.dumps(obs.snapshot(), ensure_ascii=False)
    assert "张三" not in snap_json and "私密" not in snap_json
    assert "正在使用社交软件" in snap_json
    note = obs.get_ambient_note() or ""
    assert "社交软件" in note and "张三" not in note


def test_browser_title_cleaning_unread_badges_blank_tabs_and_rules_override(tmp_path: Path) -> None:
    assert (
        clean_browser_title("(3) [12] STM32 HAL 库 PWM 占空比配置 - 个人 - Microsoft Edge")
        == "STM32 HAL 库 PWM 占空比配置"
    )
    assert clean_browser_title("(99+) PySide6 QSystemTrayIcon — Mozilla Firefox") == "PySide6 QSystemTrayIcon"
    assert clean_browser_title("DeepSeek API 文档 - Google Chrome") == "DeepSeek API 文档"
    assert clean_browser_title("新标签页 - Microsoft Edge") == ""
    assert clean_browser_title("New Tab - Google Chrome") == ""
    assert clean_browser_title("扩展程序 - Microsoft Edge") == ""
    assert clean_browser_title("设置 - Google Chrome") == ""

    # 超 40 字优雅截断
    long_title = "这是一个非常非常非常非常非常非常非常非常非常非常长的浏览器页面技术文档标题测试内容 - Google Chrome"
    cleaned = clean_browser_title(long_title)
    assert len(cleaned) <= 40 and cleaned.endswith("…")

    # 浏览器有效页归为 browser，空白页返回 None
    c_ok = classify_sample(
        ForegroundSample(pid=2000, process_name="msedge.exe", title="(2) 卡尔曼滤波调参笔记 - Microsoft Edge"),
        self_pid=1000,
    )
    assert c_ok is not None and c_ok.category == "browser" and c_ok.label == "浏览器 · 卡尔曼滤波调参笔记"
    c_blank = classify_sample(
        ForegroundSample(pid=2000, process_name="chrome.exe", title="新标签页 - Google Chrome"),
        self_pid=1000,
    )
    assert c_blank is None

    # 工程路径与版本号清洗
    assert "C:\\" not in clean_desktop_title(r"C:\Users\dev\proj\main.py - Visual Studio Code")
    c_work = classify_sample(
        ForegroundSample(pid=2001, process_name="unity.exe", title="ShipBridge - Unity 2022.3.18f1"),
        self_pid=1000,
    )
    assert c_work is not None and c_work.category == "work" and c_work.label.startswith("Unity")

    # 可选外部 data/observer_rules.json 覆盖
    rules_file = tmp_path / "observer_rules.json"
    rules_file.write_text(
        json.dumps({"social_processes": ["mychat.exe"], "work_processes": {"kicad.exe": "KiCad"}}),
        encoding="utf-8",
    )
    rules = ObserverRules(rules_file)
    c_custom_social = classify_sample(
        ForegroundSample(pid=2002, process_name="mychat.exe", title="私聊窗口"),
        self_pid=1000,
        rules=rules,
    )
    assert c_custom_social is not None and c_custom_social.category == "social"
    assert c_custom_social.label == "正在使用社交软件"


def test_self_pid_and_system_shells_ignored_without_overwriting_context(qapp) -> None:
    fc = _FakeClock(_ts_cst(2026, 12, 21, 10, 0))
    cur_sample = {
        "s": ForegroundSample(pid=3001, process_name="code.exe", title="gnw-lite - Visual Studio Code", idle_seconds=0.0)
    }
    obs = DesktopObserver(
        dwell_threshold_sec=90.0,
        sampler_fn=lambda: cur_sample["s"],
        now_fn=fc.now,
        self_pid=1000,
        local_tz=TZ_CST,
    )
    obs.poll_once()
    assert obs.current_context is not None and obs.current_context.category == "work"
    saved_label = obs.current_context.label

    # 切到本应用自身 PID、系统壳、无标题 explorer 均不覆盖上一个有效语境
    for noisy in [
        ForegroundSample(pid=1000, process_name="python.exe", title="薇尔莉特 · 自动手记书房"),
        ForegroundSample(pid=4001, process_name="ShellExperienceHost.exe", title="开始"),
        ForegroundSample(pid=4002, process_name="SearchHost.exe", title="搜索"),
        ForegroundSample(pid=4003, process_name="StartMenuExperienceHost.exe", title="开始"),
        ForegroundSample(pid=4004, process_name="LockApp.exe", title="Windows 默认锁屏界面"),
        ForegroundSample(pid=4005, process_name="explorer.exe", title="Program Manager"),
        ForegroundSample(pid=4006, process_name="explorer.exe", title=""),
    ]:
        cur_sample["s"] = noisy
        fc.advance(4.0)
        obs.poll_once()
        assert obs.current_context is not None
        assert obs.current_context.label == saved_label


# ------------------------------------------------------------------
# 2. 消抖门禁（<90s 不触发、>=90s 触发、60m 防重、空闲 >300s 暂停）
# ------------------------------------------------------------------


def test_hysteresis_90s_cooldown_60m_and_idle_300s_pause(qapp) -> None:
    fc = _FakeClock(_ts_cst(2026, 12, 21, 15, 0))
    s_unity = ForegroundSample(pid=5001, process_name="unity.exe", title="ShipBridge - Unity", idle_seconds=0.0)
    s_edge = ForegroundSample(pid=5002, process_name="msedge.exe", title="卡尔曼滤波文档 - Microsoft Edge", idle_seconds=0.0)
    box = {"s": s_unity}

    obs = DesktopObserver(
        dwell_threshold_sec=90.0,
        resonance_cooldown_sec=3600.0,
        idle_threshold_sec=300.0,
        sampler_fn=lambda: box["s"],
        now_fn=fc.now,
        self_pid=1000,
        local_tz=TZ_CST,
    )
    emitted: list[tuple[str, str]] = []
    obs.context_stabilized.connect(lambda lbl, cat: emitted.append((lbl, cat)))

    # 1. 快速切换（< 90s）：不触发
    obs.poll_once()
    for _ in range(10):  # 40s
        fc.advance(4.0)
        obs.poll_once()
    assert emitted == []

    # 切去 Edge 40s 再切回 Unity：仍不触发
    box["s"] = s_edge
    for _ in range(10):
        fc.advance(4.0)
        obs.poll_once()
    assert emitted == []

    # 2. 空闲 > 300s 期间暂停累计驻留时长，不得误触发
    box["s"] = ForegroundSample(pid=5002, process_name="msedge.exe", title="卡尔曼滤波文档 - Microsoft Edge", idle_seconds=305.0)
    for _ in range(30):  # 120s 空闲
        fc.advance(4.0)
        obs.poll_once()
    assert emitted == []
    assert obs.snapshot()["status_text"] == "离席暂停"

    # 3. 恢复活跃并稳定满 90s：触发 1 次 context_stabilized
    box["s"] = s_edge
    for _ in range(20):  # 80s（此前已 36s，这里超过 90s）
        fc.advance(4.0)
        obs.poll_once()
    assert len(emitted) == 1
    assert emitted[0] == ("浏览器 · 卡尔曼滤波文档", "browser")

    # 4. 60 分钟内切走再切回同一语境满 90s：防重，不再发射
    box["s"] = s_unity
    fc.advance(4.0)
    obs.poll_once()
    box["s"] = s_edge
    for _ in range(26):  # 104s
        fc.advance(4.0)
        obs.poll_once()
    assert len(emitted) == 1

    # 5. 推进 61 分钟后再切回满 90s：允许再次发射
    fc.advance(61 * 60.0)
    obs.poll_once()
    assert len(emitted) == 2


# ------------------------------------------------------------------
# 3. SensoryRing 上限 5 条、跨自然日清空与无钟点自然体感
# ------------------------------------------------------------------


def test_sensory_ring_cap_5_cross_day_clear_and_no_clock_timestamps() -> None:
    ring = SensoryRing(max_entries=5, local_tz=TZ_CST)
    t_day1 = _ts_cst(2026, 12, 21, 14, 15)

    for i in range(6):
        ring.record(f"工程项目_{i + 1}", "work", 1800.0, t_day1 + i * 600)

    entries = ring.entries(t_day1 + 3600)
    assert len(entries) == 5
    assert entries[0].label == "工程项目_2"
    assert entries[-1].label == "工程项目_6"

    note = ring.format_ambient_note(t_day1 + 3700)
    assert note is not None
    # 严禁出现 14:15 这类精确钟点监控日志格式
    assert re.search(r"\d{1,2}:\d{2}", note) is None

    # 跨本地自然日自动清空
    t_day2 = _ts_cst(2026, 12, 22, 8, 30)
    assert ring.entries(t_day2) == []
    assert ring.format_ambient_note(t_day2) is None


# ------------------------------------------------------------------
# 4. 垂帘静默物理停表、双向联动与透视抽屉清空见闻
# ------------------------------------------------------------------


def test_curtain_toggle_stops_observer_blocks_ambient_note_and_syncs_ui(tmp_path: Path, qapp) -> None:
    obs_log = ObsLogger(root=tmp_path / "obs", session="s_l1b_curtain")
    cfg = {
        "mode": "mock",
        "db": str(tmp_path / "l1b_curtain.db"),
        "scorer": "lexical",
        "session": "s_l1b_curtain",
        "tick_interval": 0,
        "tick_enabled": False,
        "seed_demo": False,
        "tray_enabled": True,
        "observer_enabled": True,
    }
    captured_contexts: list[BroadcastContext] = []

    def _spy_handler(ctx: BroadcastContext) -> str:
        captured_contexts.append(ctx)
        return violet_mock_handler(ctx)

    adapter = ScriptedMockAdapter(handler=_spy_handler)
    ctrl = StudyController(cfg, adapter=adapter, obs=obs_log)
    win = MainWindow(ctrl, cfg, bg_path=tmp_path / "missing.jpg")

    try:
        ctrl.start()
        # 旁观器已启动轮询
        assert win.observer.is_polling is True
        assert win.observer.is_curtained is False

        # 手动沉淀一条今日见闻
        now = time.time()
        win.observer.ring.record("Unity · ShipBridge", "work", 1900.0, now)
        win.persp_drawer.update_observer_state(win.observer.snapshot())
        assert "Unity · ShipBridge" in win.persp_drawer.ambient_lbl.text()

        # 未垂帘发对话 -> ambient_note 透传到内核
        before = len(captured_contexts)
        win.send_text("今天先歇会儿")
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(captured_contexts) <= before:
            qapp.processEvents()
            time.sleep(0.01)
        assert len(captured_contexts) > before
        assert captured_contexts[-1].ambient_note is not None
        assert "Unity · ShipBridge" in captured_contexts[-1].ambient_note

        # 从顶栏开启「垂帘静默」-> 物理停表 + 托盘菜单同步勾选 + 透视显示「已垂帘」
        win.header_bar.curtain_btn.setChecked(True)
        qapp.processEvents()
        assert win.observer.is_curtained is True
        assert win.observer.is_polling is False
        assert win.act_tray_curtain is not None and win.act_tray_curtain.isChecked() is True
        assert "已垂帘" in win.persp_drawer.ambient_lbl.text()
        assert win.observer.get_ambient_note() is None

        # 垂帘态下发对话 -> ambient_note 恒为 None
        before = len(captured_contexts)
        win.send_text("再来一句闲聊")
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(captured_contexts) <= before:
            qapp.processEvents()
            time.sleep(0.01)
        assert captured_contexts[-1].ambient_note is None

        # 从托盘菜单取消勾选「垂帘静默」-> 顶栏同步取消 + 恢复轮询
        win.act_tray_curtain.setChecked(False)
        qapp.processEvents()
        assert win.observer.is_curtained is False
        assert win.observer.is_polling is True
        assert win.header_bar.curtain_btn.isChecked() is False

        # 透视抽屉 [清空见闻] 按钮清空环
        win.persp_drawer.clear_ring_btn.click()
        qapp.processEvents()
        assert win.observer.ring.entries() == []
        assert "暂无" in win.persp_drawer.ambient_lbl.text()
    finally:
        win._allow_quit = True
        win.observer.stop()
        win.floating_manager.dismiss_all()
        if win.tray_icon is not None:
            win.tray_icon.hide()
        win.close()
        ctrl.shutdown()
        qapp.processEvents()


# ------------------------------------------------------------------
# 5. 内核零回归：ambient_note=None 逐字一致，ambient_bg_query 严格受既有护栏约束
# ------------------------------------------------------------------


class _StubBgScorer(RelevanceScorer):
    def __init__(self, rel_map: dict[str, float]) -> None:
        self.rel_map = rel_map
        self.last_query = ""

    def retrieve_and_score_relevance(self, store, session_id, query, *, limit=30):
        self.last_query = query
        return [(r, self.rel_map[r.id]) for r in store.list_active_memories(session_id) if r.id in self.rel_map]


def test_kernel_optional_ambient_passthrough_zero_regression_and_guardrails(tmp_path: Path) -> None:
    # 1. 字符串与人设不变量 100% 未动
    assert SYSTEM_PERSONA_V153 == SEED_PERSONA_VIOLET + HARD_CONSTRAINT
    assert len(HARD_CONSTRAINT) == 87

    # 2. ambient_note=None 时与无参数完全逐字一致；非空时出现环境底色段与防监控提示
    t0 = _ts_cst(2026, 12, 21, 16, 0)
    ctx_none = BroadcastContext(
        session_id="s_k",
        track=TrackType.USER_INPUT,
        now_epoch=t0,
        current_goal=DEFAULT_SEED_GOAL,
        next_focus=[],
        slots=[],
        user_dialogues=[],
        user_message="今天好累",
        local_tz=TZ_CST,
        ambient_note=None,
    )
    ctx_with = BroadcastContext(
        session_id="s_k",
        track=TrackType.USER_INPUT,
        now_epoch=t0,
        current_goal=DEFAULT_SEED_GOAL,
        next_focus=[],
        slots=[],
        user_dialogues=[],
        user_message="今天好累",
        local_tz=TZ_CST,
        ambient_note="下午在「Unity · ShipBridge」忙了约半小时。",
    )
    sys_a, usr_a = build_broadcast_prompt(ctx_none)
    sys_b, usr_b = build_broadcast_prompt(ctx_with)
    assert sys_a == sys_b
    assert "[案头近况（环境底色，不占工作台槽位）]" not in usr_a
    assert "[案头近况（环境底色，不占工作台槽位）]" in usr_b
    assert "严禁流露监控感" in usr_b
    assert "下午在「Unity · ShipBridge」忙了约半小时。" in usr_b

    # 3. 动态 ambient_bg_query 仍严格受 150m 全局不应期与 24h 主题向量冷却约束
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "ambient_bg.db", clock=clock)
    sid = "s_amb_bg"
    store.get_or_create_workspace(sid, seed_goal=DEFAULT_SEED_GOAL)

    f1 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="Unity 空场景串流十分钟会发热掉线",
            importance=0.90,
            last_accessed_at=t0 - 48 * 3600,
            created_at=t0 - 48 * 3600,
            meta={"embedding": [1.0, 0.0]},
        )
    )
    f2_same_topic = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="头显远程渲染过热降频导致连接中断",
            importance=0.90,
            last_accessed_at=t0 - 47 * 3600,
            created_at=t0 - 47 * 3600,
            meta={"embedding": [0.95, 0.31]},  # cos = 0.95 >= 0.78
        )
    )
    scorer = _StubBgScorer({f1.id: 1.0, f2_same_topic.id: 0.99})
    engine = GNWEngine(
        store,
        ScriptedMockAdapter(),
        attention=AttentionEngine(scorer=scorer),
        bg_pace_seconds=DESKTOP_BG_PACE_SECONDS,  # 150 分钟
        bg_daily_budget=4,
    )

    # 首次动态共振触发 f1，且检索词为传入的 ambient_bg_query
    r1 = engine.tick(sid, ambient_bg_query="Unity · ShipBridge")
    assert scorer.last_query == "Unity · ShipBridge"
    assert r1.ignited and r1.track == TrackType.BACKGROUND
    assert r1.slots[0].record_id == f1.id

    # 60 分钟后（未满 150m 全局不应期）再次动态共振 -> 被全局不应期拦下
    clock.advance(minutes=60)
    r2 = engine.tick(sid, ambient_bg_query="Unity · ShipBridge")
    assert r2.ignited is False
    assert r2.reason == "bg_pacing_cooldown"

    # 再过 100 分钟（满 160m > 150m 全局不应期）：f2_same_topic 与 f1 余弦 0.95>=0.78 -> 被 24h 主题冷却拦下
    clock.advance(minutes=100)
    r3 = engine.tick(sid, ambient_bg_query="Unity · ShipBridge")
    assert r3.ignited is False
    assert r3.reason == "bg_topic_cooldown"
