"""L1-A 专项测试：系统托盘常驻 + 应用外桌面浮笺（Floating Note）。"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QCloseEvent, QEnterEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from gnw_lite.llm import ScriptedMockAdapter
from ui_violet.app import build_arg_parser
from ui_violet.controller import StudyController, StudyTurn
from ui_violet.main_window import MainWindow, StudyWindow, create_tray_icon
from ui_violet.mock_script import violet_mock_handler
from ui_violet.obs_logger import ObsLogger
from ui_violet.widgets.floating_note import (
    NOTE_WIDTH,
    QUNS_ACCEPTS_NOTIFICATIONS,
    QUNS_BUSY,
    QUNS_PRESENTATION_MODE,
    QUNS_QUIET_TIME,
    QUNS_RUNNING_D3D_FULL_SCREEN,
    RIGHT_MARGIN,
    STACK_GAP,
    TOP_MARGIN,
    FloatingNote,
    FloatingNoteManager,
    compute_stack_positions,
    should_suppress_floating_note,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _wait_until(cond, timeout: float = 4.0) -> None:
    app = QApplication.instance()
    assert app is not None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("等待条件超时")


# ------------------------------------------------------------------
# 1. 右边偏上坐标计算（顶部避让 >= 56px、多卡片向下堆叠不重叠）
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "avail",
    [
        QRect(0, 0, 1920, 1040),
        QRect(0, 0, 1280, 680),  # 模拟 150% DPI 缩放后的逻辑可用区
        QRect(100, 40, 2560, 1400),  # 非零起点可用区
    ],
)
def test_stack_positions_top_right_clearance_and_non_overlapping(avail: QRect) -> None:
    heights = [92, 110, 84]
    pts = compute_stack_positions(avail, heights)
    assert len(pts) == 3

    expected_x = avail.x() + avail.width() - NOTE_WIDTH - RIGHT_MARGIN
    assert pts[0].x() == expected_x
    assert pts[0].y() - avail.y() == TOP_MARGIN
    assert TOP_MARGIN >= 56  # 避开 Windows 最大化窗口右上角 — □ × 按钮区

    for idx in range(len(heights) - 1):
        assert pts[idx + 1].x() == expected_x
        assert pts[idx + 1].y() == pts[idx].y() + heights[idx] + STACK_GAP
        # 严格不重叠
        assert pts[idx + 1].y() >= pts[idx].y() + heights[idx]


def test_manager_max_3_notes_stacking_and_eviction(qapp) -> None:
    avail = QRect(0, 0, 1600, 900)
    mgr = FloatingNoteManager(
        max_notes=3,
        background_stay_ms=60_000,
        fade_in_ms=0,
        fade_out_ms=0,
        notification_state_fn=lambda: QUNS_ACCEPTS_NOTIFICATIONS,
        screen_geometry_fn=lambda: avail,
    )
    try:
        n1 = mgr.show_note("background", "第一条顺口一提")
        n2 = mgr.show_note("alarm", "第二条时间到了")
        n3 = mgr.show_note("background", "第三条顺口一提")
        assert n1 is not None and n2 is not None and n3 is not None
        assert len(mgr.active_notes) == 3
        # 严格向下顺延堆叠不重叠
        assert n1.y() >= TOP_MARGIN
        assert n2.y() >= n1.y() + n1.height() + STACK_GAP - 2
        assert n3.y() >= n2.y() + n2.height() + STACK_GAP - 2

        # 第 4 条到来时上限保持 3 张，优先淘汰最早的 background（n1）而非 alarm（n2）
        n4 = mgr.show_note("background", "第四条顺口一提")
        assert n4 is not None
        assert len(mgr.active_notes) == 3
        assert n1 not in mgr.active_notes
        assert n2 in mgr.active_notes
        assert n4 in mgr.active_notes
    finally:
        mgr.dismiss_all()
        qapp.processEvents()


# ------------------------------------------------------------------
# 2. 「顺口一提」自动淡出 + 悬停暂停，「时间到了」常驻 + 左右键交互
# ------------------------------------------------------------------


def test_background_auto_close_and_hover_pause_vs_alarm_persistent(qapp) -> None:
    avail = QRect(0, 0, 1600, 900)
    mgr = FloatingNoteManager(
        background_stay_ms=160,
        fade_in_ms=0,
        fade_out_ms=0,
        notification_state_fn=lambda: QUNS_ACCEPTS_NOTIFICATIONS,
        screen_geometry_fn=lambda: avail,
    )
    activated_hits: list[object] = []
    mgr.note_activated.connect(lambda w, p: activated_hits.append((w, p)))

    try:
        # 1. 顺口一提：校验标签、无焦点标志、悬停暂停与移出后自动关闭
        bg_note = mgr.show_note("background", "刚想起之前那份参数记录还没复核。")
        assert bg_note is not None
        assert bg_note.tag_text == "顺口一提"
        flags = bg_note.windowFlags()
        assert bool(flags & Qt.WindowType.Tool)
        assert bool(flags & Qt.WindowType.FramelessWindowHint)
        assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
        assert bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus)
        assert bg_note.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        assert bg_note.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert bg_note.close_btn.isVisible() is False

        # 鼠标移入：显现 × 按钮并暂停倒计时
        enter_ev = QEnterEvent(QPointF(10, 10), QPointF(10, 10), QPointF(10, 10))
        bg_note.enterEvent(enter_ev)
        qapp.processEvents()
        assert bg_note.close_btn.isVisible() is True
        assert bg_note.is_auto_close_paused is True

        # 悬停超过 stay_ms（240ms > 160ms）期间绝不消失
        deadline = time.monotonic() + 0.24
        while time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert bg_note in mgr.active_notes

        # 鼠标移出：隐藏 × 并恢复倒计时，很快自动淡出关闭
        bg_note.leaveEvent(QEvent(QEvent.Type.Leave))
        qapp.processEvents()
        assert bg_note.close_btn.isVisible() is False
        _wait_until(lambda: bg_note not in mgr.active_notes, timeout=1.5)

        # 2. 时间到了：常驻不自动消失；右键安静收起不唤主窗；左键唤主窗
        alarm_note = mgr.show_note("alarm", "约好十点复查线束，时间到了。", payload="alarm_1")
        assert alarm_note is not None
        assert alarm_note.tag_text == "时间到了"

        deadline = time.monotonic() + 0.28
        while time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert alarm_note in mgr.active_notes  # 仍常驻

        # 右键单击：安静收起，不触发 activated
        rclick = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(20, 20),
            QPointF(20, 20),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        alarm_note.mousePressEvent(rclick)
        _wait_until(lambda: alarm_note not in mgr.active_notes, timeout=1.0)
        assert activated_hits == []

        # 再弹一张并左键单击：触发 activated 并收起
        alarm_note2 = mgr.show_note("alarm", "第二条定时提醒", payload="alarm_2")
        assert alarm_note2 is not None
        lclick = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(20, 20),
            QPointF(20, 20),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        alarm_note2.mousePressEvent(lclick)
        _wait_until(lambda: alarm_note2 not in mgr.active_notes, timeout=1.0)
        assert len(activated_hits) == 1
        assert activated_hits[0][1] == "alarm_2"
    finally:
        mgr.dismiss_all()
        qapp.processEvents()


# ------------------------------------------------------------------
# 3. 全屏 / 演示 / 勿扰避让（被抑制时不弹窗但主窗口照常留痕）
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "state",
    [QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE, QUNS_QUIET_TIME],
)
def test_fullscreen_and_busy_states_suppress_popup(state: int) -> None:
    assert should_suppress_floating_note(lambda: state) is True


def test_accepts_notifications_and_error_fallback_allow_popup() -> None:
    assert should_suppress_floating_note(lambda: QUNS_ACCEPTS_NOTIFICATIONS) is False

    def _boom() -> int:
        raise OSError("shell32 unavailable")

    assert should_suppress_floating_note(_boom) is False


def test_mainwindow_dual_track_routing_respects_fullscreen_suppression_and_keeps_chat_trace(
    tmp_path: Path, qapp
) -> None:
    obs = ObsLogger(root=tmp_path / "obs", session="s_l1a_sup")
    cfg = {
        "mode": "mock",
        "db": str(tmp_path / "l1a_sup.db"),
        "scorer": "lexical",
        "session": "s_l1a_sup",
        "tick_interval": 0,
        "tick_enabled": False,
        "seed_demo": False,
        "tray_enabled": True,
    }
    ctrl = StudyController(cfg, adapter=ScriptedMockAdapter(handler=violet_mock_handler), obs=obs)
    win = MainWindow(ctrl, cfg, bg_path=tmp_path / "missing.jpg")
    state_box = {"quns": QUNS_RUNNING_D3D_FULL_SCREEN}
    win.floating_manager._notification_state_fn = lambda: state_box["quns"]
    win.floating_manager.fade_in_ms = 0
    win.floating_manager.fade_out_ms = 0

    try:
        # 主窗口处于隐藏态（托盘中）
        win.hide()
        qapp.processEvents()
        assert not win.isVisible()

        # 全屏游戏态下收到 alarm 与 background：不弹窗，但主窗口对话流必须留痕！
        win._on_turn_ready(
            StudyTurn(
                kind="tick",
                track="alarm",
                reply="约好复查线束时间到了。",
                ignited=True,
                msg_state="alarm",
                ts=time.time(),
            )
        )
        win._on_turn_ready(
            StudyTurn(
                kind="tick",
                track="background",
                reply="顺口提一句卡尔曼参数。",
                ignited=True,
                msg_state="recall",
                ts=time.time(),
            )
        )
        qapp.processEvents()
        assert len(win._bubbles) == 2
        assert len(win.floating_manager.active_notes) == 0

        # 退出全屏后再次收到提醒：主窗口在托盘中 -> 正常弹出两张浮笺
        state_box["quns"] = QUNS_ACCEPTS_NOTIFICATIONS
        win._on_turn_ready(
            StudyTurn(
                kind="tick",
                track="alarm",
                reply="新的定时约定到了。",
                ignited=True,
                msg_state="alarm",
                ts=time.time(),
            )
        )
        win._on_turn_ready(
            StudyTurn(
                kind="tick",
                track="background",
                reply="新的顺口一提。",
                ignited=True,
                msg_state="recall",
                ts=time.time(),
            )
        )
        qapp.processEvents()
        assert len(win._bubbles) == 4
        assert [n.tag_text for n in win.floating_manager.active_notes] == ["时间到了", "顺口一提"]

        # 左键点击浮笺 -> 唤起主窗口并收起浮笺
        target_note = win.floating_manager.active_notes[0]
        lclick = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(15, 15),
            QPointF(15, 15),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        target_note.mousePressEvent(lclick)
        qapp.processEvents()
        assert win.isVisible() is True
    finally:
        win._allow_quit = True
        win.floating_manager.dismiss_all()
        if win.tray_icon is not None:
            win.tray_icon.hide()
        win.close()
        ctrl.shutdown()
        qapp.processEvents()


# ------------------------------------------------------------------
# 4. 关闭即最小化到托盘，托盘菜单「退出」才真正终止 + --test-bubble 参数
# ------------------------------------------------------------------


def test_close_hides_to_tray_and_tray_menu_quit_terminates(tmp_path: Path, qapp, monkeypatch) -> None:
    assert StudyWindow is MainWindow
    assert not create_tray_icon().isNull()

    obs = ObsLogger(root=tmp_path / "obs", session="s_l1a_tray")
    cfg = {
        "mode": "mock",
        "db": str(tmp_path / "l1a_tray.db"),
        "scorer": "lexical",
        "session": "s_l1a_tray",
        "tick_interval": 0,
        "tick_enabled": False,
        "seed_demo": False,
        "tray_enabled": True,
    }
    ctrl = StudyController(cfg, adapter=ScriptedMockAdapter(handler=violet_mock_handler), obs=obs)
    win = StudyWindow(ctrl, cfg, bg_path=tmp_path / "missing.jpg")
    win.floating_manager.fade_in_ms = 0
    win.floating_manager.fade_out_ms = 0

    quit_called = {"n": 0}
    monkeypatch.setattr(qapp, "quit", lambda: quit_called.__setitem__("n", quit_called["n"] + 1))

    try:
        ctrl.start()
        _wait_until(lambda: ctrl.thread.isRunning())
        win.show()
        qapp.processEvents()
        assert win.isVisible() is True

        # 校验托盘右键菜单 5 项文案（含 L1-B 垂帘静默双向开关）
        assert win.tray_menu is not None
        menu_texts = [a.text() for a in win.tray_menu.actions() if not a.isSeparator()]
        assert menu_texts == [
            "打开书房",
            "垂帘静默",
            "测试浮笺（顺口一提）",
            "测试浮笺（时间到了）",
            "退出",
        ]

        # 点击右上角 ×（closeEvent）：拦截关闭转为隐藏到托盘，后台线程继续运行
        close_ev = QCloseEvent()
        win.closeEvent(close_ev)
        qapp.processEvents()
        assert close_ev.isAccepted() is False
        assert win.isVisible() is False
        assert ctrl.thread.isRunning() is True
        assert quit_called["n"] == 0

        # 托盘菜单「打开书房」恢复主窗口
        act_open = next(a for a in win.tray_menu.actions() if a.text() == "打开书房")
        act_open.trigger()
        qapp.processEvents()
        assert win.isVisible() is True

        # 托盘菜单「退出」：真正停止后台线程并调用 app.quit()
        act_quit = next(a for a in win.tray_menu.actions() if a.text() == "退出")
        act_quit.trigger()
        qapp.processEvents()
        assert win._allow_quit is True
        assert ctrl.thread.isRunning() is False
        assert quit_called["n"] == 1
    finally:
        win._allow_quit = True
        win.floating_manager.dismiss_all()
        if win.tray_icon is not None:
            win.tray_icon.hide()
        ctrl.shutdown()
        qapp.processEvents()


def test_cli_parser_supports_test_bubble_flag() -> None:
    args = build_arg_parser().parse_args(["--test-bubble"])
    assert args.test_bubble is True


def test_tray_menu_hides_debug_items_in_production_mode(tmp_path: Path, qapp) -> None:
    obs = ObsLogger(root=tmp_path / "obs", session="s_l1a_prod_tray")
    cfg = {
        "mode": "openai",
        "debug_tray_items": False,
        "db": str(tmp_path / "l1a_prod_tray.db"),
        "scorer": "lexical",
        "session": "s_l1a_prod_tray",
        "tick_interval": 0,
        "tick_enabled": False,
        "seed_demo": False,
        "tray_enabled": True,
    }
    ctrl = StudyController(cfg, adapter=ScriptedMockAdapter(handler=violet_mock_handler), obs=obs)
    win = StudyWindow(ctrl, cfg, bg_path=tmp_path / "missing.jpg")
    try:
        assert win.tray_menu is not None
        menu_texts = [a.text() for a in win.tray_menu.actions() if not a.isSeparator()]
        assert menu_texts == ["打开书房", "垂帘静默", "退出"]
    finally:
        win._allow_quit = True
        win.floating_manager.dismiss_all()
        if win.tray_icon is not None:
            win.tray_icon.hide()
        win.close()
        ctrl.shutdown()
        qapp.processEvents()


def test_single_instance_guard_wakes_existing_instance(tmp_path: Path, qapp) -> None:
    from ui_violet.single_instance import SingleInstanceGuard, make_instance_key

    key = make_instance_key(tmp_path / "single.db", "default")
    g1 = SingleInstanceGuard(key)
    g2 = SingleInstanceGuard(key)
    woke = {"n": 0}
    g1.wake_requested.connect(lambda: woke.__setitem__("n", woke["n"] + 1))

    try:
        assert g1.try_acquire_or_wake() is True
        # 第二次启动检测到已有实例：返回 False 并唤醒第一个实例
        assert g2.try_acquire_or_wake() is False
        _wait_until(lambda: woke["n"] == 1, timeout=2.0)
        assert woke["n"] == 1
    finally:
        g1.release()
        g2.release()
        qapp.processEvents()

    # 释放后可重新获取主实例锁
    g3 = SingleInstanceGuard(key)
    try:
        assert g3.try_acquire_or_wake() is True
    finally:
        g3.release()
        qapp.processEvents()
