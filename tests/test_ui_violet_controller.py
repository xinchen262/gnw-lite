"""「薇尔莉特 · 自动手记书房」离线控制与界面无头测试。"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QColor, QFocusEvent, QImage, QInputMethodEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel

from ui_violet import theme
from ui_violet.controller import (
    StudyController,
    StudyTurn,
    map_history_state,
    map_message_state,
)
from ui_violet.main_window import MainWindow
from ui_violet.mock_script import DEMO_STEPS
from ui_violet.obs_logger import ObsLogger


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def wait_until(pred, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    QApplication.processEvents()
    assert pred(), f"等待超时 ({timeout}s)"


@pytest.fixture()
def ctrl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qapp):
    monkeypatch.setenv("GNW_LLM_API_KEY", "sk-test-SECRET-123")
    monkeypatch.setenv("GNW_EMBED_API_KEY", "sk-embed-SECRET-456")
    db_path = tmp_path / "study_test.db"
    obs = ObsLogger(root=tmp_path / "obs", session="default")
    cfg = {
        "mode": "mock",
        "db": str(db_path),
        "scorer": "lexical",
        "session": "default",
        "seed_demo": True,
        "tick_interval": 0,
        "tick_enabled": False,
    }
    controller = StudyController(cfg, obs=obs)
    yield controller
    controller.shutdown()
    assert not controller.thread.isRunning()


def test_signal_flow_and_states(ctrl: StudyController) -> None:
    turns: list[StudyTurn] = []
    snaps: list[dict] = []
    canaries: list[dict] = []
    busy_seq: list[bool] = []
    event_order: list[str] = []

    ctrl.turn_ready.connect(lambda t: (turns.append(t), event_order.append("turn")))
    ctrl.snapshot_ready.connect(lambda s: (snaps.append(s), event_order.append("snap")))
    ctrl.canary_ready.connect(canaries.append)
    ctrl.busy_changed.connect(busy_seq.append)

    ctrl.start()
    wait_until(lambda: len(snaps) >= 1 and len(canaries) >= 1)
    assert canaries[-1]["state"] == "off"

    def _run_step(action):
        prev_t = len(turns)
        prev_s = len(snaps)
        prev_b = len(busy_seq)
        mark = len(event_order)
        action()
        wait_until(lambda: len(turns) > prev_t and len(snaps) > prev_s and len(busy_seq) >= prev_b + 2)
        seg = event_order[mark:]
        assert seg.index("turn") < seg.index("snap")
        assert busy_seq[prev_b : prev_b + 2] == [True, False]
        return turns[-1]

    # 1. 通勤流水账（被 0.50 拦截）
    t1 = _run_step(lambda: ctrl.submit_chat(DEMO_STEPS[0][1]))
    assert t1.msg_state == "reply"
    assert len(t1.blocked) == 1

    # 2. Keil -> VSCode 改口（划线旧记录）
    t2 = _run_step(lambda: ctrl.submit_chat(DEMO_STEPS[1][1]))
    assert t2.msg_state == "reply"
    assert any("Keil" in s["content"] for s in t2.struck)

    # 3. 两小时后提醒复查线束（due_in_minutes 核对）
    t3 = _run_step(lambda: ctrl.submit_chat(DEMO_STEPS[2][1]))
    assert t3.msg_state == "reply"
    assert len(t3.due_audit) == 1
    assert t3.due_audit[0]["due_in_minutes"] == 120.0
    assert t3.due_audit[0]["ok"] is True

    # 4. tick -> 约期将至（alarm）
    t4 = _run_step(ctrl.submit_tick)
    assert t4.msg_state == "alarm"
    assert len(t4.alarm_task_ids) >= 1

    # 5. tick -> 忽而记起（recall）
    t5 = _run_step(ctrl.submit_tick)
    assert t5.msg_state == "recall"

    # 6. 再 tick -> 静默
    t6 = _run_step(ctrl.submit_tick)
    assert t6.msg_state == ""
    assert not t6.ignited


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        (StudyTurn(kind="chat", track="user_input", ignited=True, error="RuntimeError: bad"), "note"),
        (StudyTurn(kind="tick", track="background", ignited=False), ""),
        (StudyTurn(kind="chat", track="user_input", ignited=True), "reply"),
        (StudyTurn(kind="tick", track="alarm", ignited=True), "alarm"),
        (StudyTurn(kind="tick", track="background", ignited=True), "recall"),
    ],
)
def test_map_message_state(turn: StudyTurn, expected: str) -> None:
    assert map_message_state(turn) == expected


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"role": "user", "track": "user_input"}, "user"),
        ({"role": "assistant", "track": "user_input"}, "reply"),
        ({"role": "assistant", "track": "alarm"}, "alarm"),
        ({"role": "assistant", "track": "background"}, "recall"),
    ],
)
def test_map_history_state(row: dict, expected: str) -> None:
    assert map_history_state(row) == expected


def test_blocked_fact_logged(ctrl: StudyController) -> None:
    turns: list[StudyTurn] = []
    snaps: list[dict] = []
    ctrl.turn_ready.connect(turns.append)
    ctrl.snapshot_ready.connect(snaps.append)

    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    ctrl.submit_chat(DEMO_STEPS[0][1])
    wait_until(lambda: len(turns) >= 1)

    t = turns[-1]
    assert len(t.blocked) == 1
    assert t.blocked[0]["importance"] == 0.3
    assert t.blocked[0]["floor"] == 0.5

    events = ctrl.obs.read_day()
    blocked_evs = [e for e in events if e.get("event") == "blocked_fact"]
    assert len(blocked_evs) >= 1
    assert blocked_evs[-1]["content"] == t.blocked[0]["content"]

    raw_jsonl = ctrl.obs.path_for_date().read_text(encoding="utf-8")
    assert "SECRET-123" not in raw_jsonl
    assert "SECRET-456" not in raw_jsonl


def test_alarm_done_and_defer(ctrl: StudyController) -> None:
    turns: list[StudyTurn] = []
    snaps: list[dict] = []
    ctrl.turn_ready.connect(turns.append)
    ctrl.snapshot_ready.connect(snaps.append)

    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 创建两小时后任务并触发闹钟
    ctrl.submit_chat(DEMO_STEPS[2][1])
    wait_until(lambda: len(turns) >= 1)
    ctrl.submit_tick()
    wait_until(lambda: len(turns) >= 2 and len(snaps) >= 3)

    alarm_turn = turns[-1]
    assert alarm_turn.msg_state == "alarm"
    tids = alarm_turn.alarm_task_ids
    assert tids

    # 1. 稍后再提：写观测日志且任务保持 active
    prev_snaps = len(snaps)
    ctrl.defer_alarm(tids, "复查线束")
    wait_until(lambda: len(snaps) > prev_snaps)
    defer_evs = [e for e in ctrl.obs.read_day() if e.get("event") == "alarm_defer"]
    assert len(defer_evs) == 1
    active_ids = {m["id"] for m in snaps[-1]["memories"]}
    assert set(tids).issubset(active_ids)

    # 2. 此事已办：触发对话完成销号并从活跃记忆移除
    prev_turns = len(turns)
    prev_snaps2 = len(snaps)
    ctrl.confirm_task_done(tids, "复查线束")
    wait_until(lambda: len(turns) > prev_turns and len(snaps) > prev_snaps2)
    done_turn = turns[-1]
    assert any(c["id"] in tids for c in done_turn.completed)
    active_ids_after = {m["id"] for m in snaps[-1]["memories"]}
    assert not (set(tids) & active_ids_after)


def test_window_headless_init(ctrl: StudyController, tmp_path: Path, qapp) -> None:
    snaps: list[dict] = []
    turns: list[StudyTurn] = []
    ctrl.snapshot_ready.connect(snaps.append)
    ctrl.turn_ready.connect(turns.append)

    win = MainWindow(ctrl, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 触发一次带活跃槽位的检索，便于随后验证透视态工作台文案
    win.send_text("卡尔曼温漂标定进展如何")
    wait_until(lambda: len(turns) >= 1 and len(snaps) >= 2)

    for w, h in ((1280, 720), (2560, 1440)):
        win.resize(w, h)
        win.show()
        QApplication.processEvents()

        split = round(w * theme.SPLIT_RATIO)
        assert win.header_bar.height() == theme.HEADER_H
        assert win.input_bar.geometry().right() <= split
        assert win.workbench.x() >= split
        assert abs(win.input_bar.geometry().bottom() - win.workbench.geometry().bottom()) <= 1

        # 正常模式下严禁出现任何工程黑话
        visible_texts: list[str] = []
        for widget in [*win.findChildren(QLabel), *win.findChildren(QAbstractButton)]:
            if widget.isVisible():
                txt = widget.text().strip()
                if txt:
                    visible_texts.append(txt)
        visible_texts.extend(win.workbench.visible_texts())

        joined = "\n".join(visible_texts).lower()
        for banned in theme.BANNED_FRONT_WORDS:
            assert banned.lower() not in joined, f"正常模式出现禁用工程词 {banned!r}: {visible_texts}"

    # 切到透视模式后，工作台可见文本应出现 lex 或 cos
    win.set_perspective_mode(True)
    QApplication.processEvents()
    wb_persp = " ".join(win.workbench.visible_texts()).lower()
    assert ("lex" in wb_persp) or ("cos" in wb_persp)

    win.close()


def test_smooth_scroll_auto_bottom_and_wheel(ctrl: StudyController, tmp_path: Path, qapp) -> None:
    snaps: list[dict] = []
    ctrl.snapshot_ready.connect(snaps.append)

    win = MainWindow(ctrl, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    win.resize(1280, 720)
    win.show()
    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 连续灌入多条消息使聊天区高度超过视口，验证自动贴底
    from ui_violet.widgets.message_item import create_message

    for idx in range(18):
        win._append_message(
            create_message("reply", content=f"第 {idx + 1} 条测试手记内容，用来撑开聊天区高度并验证自动贴底。")
        )
    sb = win.chat_scroll.verticalScrollBar()
    wait_until(lambda: sb.maximum() > 100 and sb.value() == sb.maximum(), timeout=5.0)
    bottom_before = sb.value()

    # 模拟鼠标滚轮向上滚动 3 格，验证平滑上移
    pos = QPointF(100.0, 100.0)
    for _ in range(3):
        ev = QWheelEvent(
            pos,
            pos,
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        win.chat_scroll.wheelEvent(ev)
    wait_until(lambda: sb.value() < bottom_before - 50, timeout=5.0)

    # 再次收到新消息时自动拉回底部
    win._append_message(create_message("user", content="新发的一条消息，应当自动滚动到底部。"))
    wait_until(lambda: sb.value() == sb.maximum() and sb.maximum() > bottom_before, timeout=5.0)

    win.close()


def test_workbench_pinned_fallback_when_no_active_slots(ctrl: StudyController, tmp_path: Path, qapp) -> None:
    snaps: list[dict] = []
    turns: list[StudyTurn] = []
    ctrl.snapshot_ready.connect(snaps.append)
    ctrl.turn_ready.connect(turns.append)

    win = MainWindow(ctrl, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    win.resize(1600, 900)
    win.show()
    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 初始无活跃槽位但种子库已有 4 条活跃记忆 -> 工作台应展示「案头常记」而非全部静默
    texts = win.workbench.visible_texts()
    joined = "\n".join(texts)
    assert "常记" in joined
    for banned in theme.BANNED_FRONT_WORDS:
        assert banned.lower() not in joined.lower()

    # 当真正命中记忆后，切回本轮激活纸笺（不再标「常记」）
    win.send_text("卡尔曼温漂标定进展如何")
    wait_until(lambda: len(turns) >= 1 and len(snaps) >= 2)
    texts_active = "\n".join(win.workbench.visible_texts())
    assert "常记" not in texts_active
    assert "卡尔曼" in texts_active

    win.close()


def _make_sample_qimage(w: int = 80, h: int = 60, color: str = "#8C5A3C") -> QImage:
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(QColor(color))
    return img


def test_paste_and_drop_images_persist_in_history(ctrl: StudyController, tmp_path: Path, qapp) -> None:
    snaps: list[dict] = []
    turns: list[StudyTurn] = []
    ctrl.snapshot_ready.connect(snaps.append)
    ctrl.turn_ready.connect(turns.append)

    win = MainWindow(ctrl, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    win.resize(1600, 900)
    win.show()
    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 1. 模拟 Ctrl+V 粘贴剪贴板图片
    mime_paste = QMimeData()
    mime_paste.setImageData(_make_sample_qimage(90, 60, "#A88752"))
    win.input_bar.edit.insertFromMimeData(mime_paste)
    QApplication.processEvents()
    assert win.input_bar.tray.isVisible()
    assert win.input_bar.img_strip.isVisible()
    assert len(win.input_bar.pending_attachments) == 1

    # 2. 模拟拖入外部图片文件，并随后删除源文件验证不丢图
    ext_img = tmp_path / "dropped_photo.png"
    assert _make_sample_qimage(100, 80, "#1F3A5F").save(str(ext_img), "PNG")
    mime_drop = QMimeData()
    mime_drop.setUrls([QUrl.fromLocalFile(str(ext_img))])
    win.input_bar.edit.insertFromMimeData(mime_drop)
    QApplication.processEvents()
    assert len(win.input_bar.pending_attachments) == 2

    # 删除源文件：已复制到媒体目录，不应受影响
    ext_img.unlink()

    # 移除第一张，保留第二张发出去
    win.input_bar.remove_attachment(0)
    assert len(win.input_bar.pending_attachments) == 1
    saved_abs = Path(win.input_bar.pending_attachments[0]["abs_path"])
    assert saved_abs.exists()

    # 发出带图消息
    win.input_bar.edit.setPlainText("看看这张板子实拍图")
    win.input_bar._try_submit()
    wait_until(lambda: len(turns) >= 1 and len(snaps) >= 2)
    assert not win.input_bar.tray.isVisible()
    assert len(win.input_bar.pending_attachments) == 0

    win.close()

    # 3. 重启全新控制器与窗口，验证历史记录完整还原图片且不丢
    obs2 = ObsLogger(root=tmp_path / "obs2", session="default")
    ctrl2 = StudyController(ctrl.cfg, obs=obs2)
    snaps2: list[dict] = []
    ctrl2.snapshot_ready.connect(snaps2.append)
    win2 = MainWindow(ctrl2, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    win2.resize(1600, 900)
    win2.show()
    ctrl2.start()
    try:
        wait_until(lambda: len(snaps2) >= 1)
        user_rows = [r for r in snaps2[-1]["history"] if r["role"] == "user"]
        assert len(user_rows) >= 1
        last_u = user_rows[-1]
        assert last_u["content"] == "看看这张板子实拍图"
        assert len(last_u["attachments"]) == 1
        assert last_u["attachments"][0]["exists"] is True
        assert Path(last_u["attachments"][0]["abs_path"]).exists()
    finally:
        win2.close()
        ctrl2.shutdown()


def test_quote_whole_and_selection_with_unified_tray_and_bubble_order(
    ctrl: StudyController, tmp_path: Path, qapp
) -> None:
    from ui_violet.widgets.message_item import ReplyMessage, UserMessage

    snaps: list[dict] = []
    turns: list[StudyTurn] = []
    ctrl.snapshot_ready.connect(snaps.append)
    ctrl.turn_ready.connect(turns.append)

    win = MainWindow(ctrl, ctrl.cfg, bg_path=tmp_path / "nonexistent_bg.jpg")
    win.resize(1600, 900)
    win.show()
    ctrl.start()
    wait_until(lambda: len(snaps) >= 1)

    # 先发一轮拿到回复
    win.send_text("我把主力环境从 Keil 换成 VSCode 了。")
    wait_until(lambda: len(turns) >= 1 and len(snaps) >= 2)
    replies = [b for b in win._bubbles if isinstance(b, ReplyMessage)]
    assert replies
    reply_msg = replies[-1]

    # 1. 整条消息引用 -> 缩略条显示且可删除
    reply_msg._emit_whole_quote()
    QApplication.processEvents()
    assert win.input_bar.tray.isVisible()
    assert win.input_bar.quote_bar.isVisible()
    assert win.input_bar.current_quote is not None
    assert "Keil" in win.input_bar.current_quote["text"]
    win.input_bar.clear_quote()
    QApplication.processEvents()
    assert not win.input_bar.tray.isVisible()

    # 2. 选中一段文字引用（划词弹出药丸 -> 点击）
    reply_msg.selection_quote_popup.emit("薇尔莉特", "主力环境从 Keil 换成 VSCode", QPoint(300, 300))
    QApplication.processEvents()
    assert win.sel_quote_btn.isVisible()
    win.sel_quote_btn.click()
    QApplication.processEvents()
    assert not win.sel_quote_btn.isVisible()
    assert win.input_bar.current_quote is not None
    assert win.input_bar.current_quote["text"] == "主力环境从 Keil 换成 VSCode"
    assert win.input_bar.current_quote["mode"] == "selection"

    # 3. 缩略条同时容纳图片预览和引用提示
    assert win.input_bar.add_qimage(_make_sample_qimage(120, 90, "#5F86B3"))
    QApplication.processEvents()
    assert win.input_bar.tray.isVisible()
    assert win.input_bar.quote_bar.isVisible()
    assert win.input_bar.img_strip.isVisible()

    # 4. 发出带引用 + 正文 + 图片的消息，校验几何顺序：先引用，再正文，再图片
    prev_turns = len(turns)
    prev_snaps = len(snaps)
    win.input_bar.edit.setPlainText("顺便附上新的工作区截图")
    win.input_bar._try_submit()
    wait_until(lambda: len(turns) > prev_turns and len(snaps) > prev_snaps)
    QApplication.processEvents()

    user_bubbles = [b for b in win._bubbles if isinstance(b, UserMessage)]
    sent_msg = user_bubbles[-1]
    assert sent_msg._quote_banner is not None
    assert sent_msg._body is not None
    assert sent_msg._img_grid is not None
    # 引用在气泡上方，正文在图片上方
    assert sent_msg._quote_banner.geometry().bottom() <= sent_msg._bubble.geometry().top()
    assert sent_msg._body.geometry().bottom() <= sent_msg._img_grid.geometry().top()

    # 5. 校验持久化记录：引用与纯正文（不含拼给模型的引用前缀）与图片都已落库
    user_rows = [r for r in snaps[-1]["history"] if r["role"] == "user"]
    assert user_rows[-1]["content"] == "顺便附上新的工作区截图"
    assert user_rows[-1]["quote"]["text"] == "主力环境从 Keil 换成 VSCode"
    assert len(user_rows[-1]["attachments"]) == 1

    # 6. 正常模式下无工程黑话
    visible_texts = [
        w.text().strip()
        for w in [*win.findChildren(QLabel), *win.findChildren(QAbstractButton)]
        if w.isVisible() and w.text().strip()
    ]
    joined = "\n".join(visible_texts).lower()
    for banned in theme.BANNED_FRONT_WORDS:
        assert banned.lower() not in joined

    win.close()


def test_ime_preedit_hides_and_restores_placeholder(qapp) -> None:
    from ui_violet.widgets.input_bar import InputBar

    bar = InputBar()
    edit = bar.edit
    orig = edit.placeholderText()
    assert orig

    # 输入法组字中：隐藏占位文字，避免与拼音字母重叠
    edit.inputMethodEvent(QInputMethodEvent("sadasd", []))
    assert edit._preedit is True
    assert edit.placeholderText() == ""

    # 拼音上屏或取消：立即恢复占位文字
    edit.inputMethodEvent(QInputMethodEvent("", []))
    assert edit._preedit is False
    assert edit.placeholderText() == orig

    # 组字中途失焦：兜底恢复
    edit.inputMethodEvent(QInputMethodEvent("nihao", []))
    assert edit.placeholderText() == ""
    edit.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    assert edit._preedit is False
    assert edit.placeholderText() == orig


def test_multimodal_adapter_payload_and_text_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qapp
) -> None:
    import base64
    import httpx
    from gnw_lite.llm import BroadcastContext
    from gnw_lite.models import TrackType
    from ui_violet.controller import StudyMultimodalAdapter
    from ui_violet.media_store import encode_image_for_llm

    # 1. 验证超大图等比缩放 <= 1536 且正确产出 JPEG data URL
    big_path = tmp_path / "big.png"
    assert _make_sample_qimage(2400, 1600, "#35C27E").save(str(big_path), "PNG")
    data_url = encode_image_for_llm(big_path, max_edge=1536)
    assert data_url is not None and data_url.startswith("data:image/jpeg;base64,")
    raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
    decoded = QImage.fromData(raw_bytes, "JPEG")
    assert not decoded.isNull()
    assert max(decoded.width(), decoded.height()) == 1536

    # 2. 拦截 httpx.Client.post 校验多模态与纯文本两种 payload
    sent_payloads: list[dict] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": '<workspace_update>{"goal":null,"next_focus":[],"invalidate_ids":[],"complete_task_ids":[],"memory_candidates":[]}</workspace_update>\n我看到图了。'
                        }
                    }
                ]
            }

    def _fake_post(self, url, *, headers=None, json=None, **kwargs):
        sent_payloads.append(json)
        return _FakeResp()

    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    adapter = StudyMultimodalAdapter(api_key="sk-fake-unit-test", model_name="deepseek-flash")
    ctx_user = BroadcastContext(
        session_id="s",
        track=TrackType.USER_INPUT,
        now_epoch=1700000000.0,
        current_goal="调试",
        next_focus=[],
        slots=[],
        user_dialogues=[],
        user_message="帮我看看这张图",
    )

    # 2a. 带图片的 user_input -> content 为 list[text, image_url]，且 raw_prompt 不含 base64
    adapter.set_turn_images([str(big_path)])
    res_img = adapter.generate(ctx_user)
    assert res_img.model_name == "deepseek-flash"
    assert "base64," not in res_img.raw_prompt
    assert "+ 1 image(s)" in res_img.raw_prompt
    msg_content = sent_payloads[-1]["messages"][1]["content"]
    assert isinstance(msg_content, list)
    assert msg_content[0]["type"] == "text"
    assert msg_content[1]["type"] == "image_url"
    assert msg_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # 2b. alarm 轨道即使有待发图也不发图，走纯字符串
    ctx_alarm = BroadcastContext(
        session_id="s",
        track=TrackType.ALARM,
        now_epoch=1700000000.0,
        current_goal="调试",
        next_focus=[],
        slots=[],
        user_dialogues=[],
    )
    adapter.generate(ctx_alarm)
    assert isinstance(sent_payloads[-1]["messages"][1]["content"], str)

    # 2c. 清空待发图后的纯文本 user_input -> 走纯字符串
    adapter.clear_turn_images()
    adapter.generate(ctx_user)
    assert isinstance(sent_payloads[-1]["messages"][1]["content"], str)
