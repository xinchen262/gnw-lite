"""L1-A 桌面浮笺（Floating Note）与多卡片管理器。

设计要点：
- 两类卡片：`alarm`（「时间到了」，暖羊皮纸+1px绯红细边，常驻不自动消失）与
  `background`（「顺口一提」，半透明深胡桃+1px淡紫银细边，9 秒自动淡出、悬停暂停）。
- 锚点位于主屏右边偏上（右距 18px，顶距 64px 避开 Windows 最大化窗口右上角按钮区），
  多张向下顺延堆叠（间距 10px，上限 3 张）。
- 绝对不抢焦点：Qt 无焦点顶层窗口标志 + Win32 WS_EX_NOACTIVATE (0x08000000)。
- 全屏/演示/勿扰避让：弹出前查询 shell32.SHQueryUserNotificationState。
"""
from __future__ import annotations

import ctypes
import sys
import time
from typing import Any, Callable

from PySide6.QtCore import (
    QEasingCurve,
    QParallelAnimationGroup,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFontMetrics, QGuiApplication, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ui_violet import theme

# ---- 布局与动效常量 ----
NOTE_WIDTH: int = 330
RIGHT_MARGIN: int = 18
TOP_MARGIN: int = 64  # 刻意避开 Windows 最大化窗口右上角「— □ ×」按钮区
STACK_GAP: int = 10
MAX_CONCURRENT_NOTES: int = 3
SLIDE_OFFSET_X: int = 20
FADE_IN_MS: int = 250
FADE_OUT_MS: int = 220
REFLOW_MS: int = 200
BACKGROUND_STAY_MS: int = 9000
MAX_BODY_LINES: int = 4

# ---- Win32 常量 ----
GWL_EXSTYLE: int = -20
WS_EX_NOACTIVATE: int = 0x08000000

# QUERY_USER_NOTIFICATION_STATE 枚举值（Windows shell32）
QUNS_NOT_PRESENT: int = 1
QUNS_BUSY: int = 2
QUNS_RUNNING_D3D_FULL_SCREEN: int = 3
QUNS_PRESENTATION_MODE: int = 4
QUNS_ACCEPTS_NOTIFICATIONS: int = 5
QUNS_QUIET_TIME: int = 6
QUNS_APP: int = 7

SUPPRESSED_QUNS_STATES: frozenset[int] = frozenset(
    {
        QUNS_BUSY,
        QUNS_RUNNING_D3D_FULL_SCREEN,
        QUNS_PRESENTATION_MODE,
        QUNS_QUIET_TIME,
    }
)


def query_user_notification_state() -> int:
    """查询 Windows 用户通知状态；非 Windows 或异常时安全降级为允许弹出（QUNS_ACCEPTS_NOTIFICATIONS）。"""
    if sys.platform != "win32":
        return QUNS_ACCEPTS_NOTIFICATIONS
    try:
        shell32 = ctypes.windll.shell32
        state = ctypes.c_int(QUNS_ACCEPTS_NOTIFICATIONS)
        hr = int(shell32.SHQueryUserNotificationState(ctypes.byref(state)))
        if hr == 0:
            return int(state.value)
    except Exception:
        pass
    return QUNS_ACCEPTS_NOTIFICATIONS


def should_suppress_floating_note(state_provider: Callable[[], int] | None = None) -> bool:
    """处于全屏游戏/全屏视频/演示模式/勿扰忙碌态时抑制应用外弹窗。"""
    fn = state_provider or query_user_notification_state
    try:
        state = int(fn())
    except Exception:
        return False
    return state in SUPPRESSED_QUNS_STATES


def apply_no_activate_style(hwnd: int) -> bool:
    """在 Windows 下为浮窗 HWND 补加 WS_EX_NOACTIVATE (0x08000000)，确保绝对不抢焦点。"""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        if ptr_size == 8 and hasattr(user32, "GetWindowLongPtrW") and hasattr(user32, "SetWindowLongPtrW"):
            get_fn = user32.GetWindowLongPtrW
            set_fn = user32.SetWindowLongPtrW
            get_fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_fn.restype = ctypes.c_ssize_t
            set_fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            set_fn.restype = ctypes.c_ssize_t
        else:
            get_fn = user32.GetWindowLongW
            set_fn = user32.SetWindowLongW
            get_fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_fn.restype = ctypes.c_long
            set_fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
            set_fn.restype = ctypes.c_long

        cur_style = int(get_fn(ctypes.c_void_p(hwnd), GWL_EXSTYLE))
        if (cur_style & WS_EX_NOACTIVATE) == 0:
            set_fn(ctypes.c_void_p(hwnd), GWL_EXSTYLE, cur_style | WS_EX_NOACTIVATE)
        return True
    except Exception:
        return False


def compute_stack_positions(
    avail_geom: QRect,
    heights: list[int],
    *,
    width: int = NOTE_WIDTH,
    right_margin: int = RIGHT_MARGIN,
    top_margin: int = TOP_MARGIN,
    gap: int = STACK_GAP,
) -> list[QPoint]:
    """计算主屏右边偏上、向下顺延堆叠的逻辑坐标列表。"""
    x = avail_geom.x() + max(0, avail_geom.width() - width - right_margin)
    y = avail_geom.y() + top_margin
    out: list[QPoint] = []
    for h in heights:
        out.append(QPoint(x, y))
        y += max(1, int(h)) + gap
    return out


def elide_multiline(text: str, font_metrics: QFontMetrics, max_width: int, max_lines: int = MAX_BODY_LINES) -> str:
    """将正文折行裁剪到最多 max_lines 行，超长时末尾优雅省略。"""
    normalized = " ".join((text or "").split())
    if not normalized:
        return ""
    if max_width <= 20 or max_lines <= 0:
        return normalized

    lines: list[str] = []
    pos = 0
    n = len(normalized)
    while pos < n and len(lines) < max_lines:
        if len(lines) == max_lines - 1:
            rest = normalized[pos:]
            lines.append(font_metrics.elidedText(rest, Qt.TextElideMode.ElideRight, max_width))
            break
        # 逐字符探测本行可容纳的最大片段
        end = pos
        while end < n:
            cand = normalized[pos : end + 1]
            if font_metrics.horizontalAdvance(cand) > max_width:
                break
            end += 1
        if end == pos:
            end = pos + 1
        lines.append(normalized[pos:end].rstrip())
        pos = end
        while pos < n and normalized[pos] == " ":
            pos += 1
    return "\n".join(lines)


class FloatingNote(QWidget):
    """单张无焦点桌面浮笺（支持「时间到了」常驻与「顺口一提」9 秒淡出+悬停暂停）。"""

    activated = Signal(object)  # 左键点击：传回 self
    dismissed = Signal(object)  # 收起完成：传回 self

    def __init__(
        self,
        kind: str,
        text: str,
        *,
        target_widget: Any = None,
        payload: Any = None,
        stay_ms: int = BACKGROUND_STAY_MS,
        fade_in_ms: int = FADE_IN_MS,
        fade_out_ms: int = FADE_OUT_MS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.kind: str = "alarm" if kind == "alarm" else "background"
        self.raw_text: str = str(text or "").strip()
        self.target_widget: Any = target_widget
        self.payload: Any = payload
        self._fade_in_ms: int = max(0, int(fade_in_ms))
        self._fade_out_ms: int = max(0, int(fade_out_ms))
        self._dismissing: bool = False
        self._hovered: bool = False
        self._no_activate_applied: bool = False

        # 自动消失计时器（仅 background 启用，alarm 常驻）
        self._auto_close_enabled: bool = self.kind == "background" and stay_ms > 0
        self._remaining_ms: int = max(0, int(stay_ms)) if self._auto_close_enabled else 0
        self._timer_started_at: float | None = None
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self.dismiss_animated)

        self._enter_anim: QParallelAnimationGroup | None = None
        self._exit_anim: QPropertyAnimation | None = None
        self._move_anim: QPropertyAnimation | None = None

        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(NOTE_WIDTH)

        self._build_ui()

    @property
    def tag_text(self) -> str:
        return "时间到了" if self.kind == "alarm" else "顺口一提"

    @property
    def is_auto_close_paused(self) -> bool:
        return self._auto_close_enabled and self._hovered and not self._auto_timer.isActive()

    @property
    def remaining_ms(self) -> int:
        if not self._auto_close_enabled:
            return 0
        if self._auto_timer.isActive() and self._timer_started_at is not None:
            elapsed = int(round((time.monotonic() - self._timer_started_at) * 1000.0))
            return max(0, self._remaining_ms - elapsed)
        return self._remaining_ms

    def _build_ui(self) -> None:
        is_alarm = self.kind == "alarm"
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 14, 14)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        dot = QLabel("●", self)
        dot.setFont(theme.font("sans", 8))
        dot_color = theme.CRIMSON if is_alarm else "#C6BCDB"
        dot.setStyleSheet(f"color: {dot_color}; background: transparent;")

        self.tag_label = QLabel(self.tag_text, self)
        self.tag_label.setFont(theme.font("serif", 12, bold=True))
        tag_color = theme.CRIMSON if is_alarm else theme.VIOLET_TITLE
        self.tag_label.setStyleSheet(f"color: {tag_color}; background: transparent;")

        self.close_btn = QPushButton("×", self)
        self.close_btn.setFixedSize(20, 20)
        self.close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setFont(theme.font("sans", 13))
        btn_fg = "rgba(122, 29, 26, 0.72)" if is_alarm else "rgba(216, 207, 230, 0.75)"
        btn_hover_bg = "rgba(168, 50, 45, 0.14)" if is_alarm else "rgba(196, 186, 222, 0.18)"
        btn_hover_fg = theme.CRIMSON if is_alarm else theme.INK
        self.close_btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {btn_fg};
                background: transparent;
                border: none;
                border-radius: 4px;
                padding: 0px;
            }}
            QPushButton:hover {{
                color: {btn_hover_fg};
                background: {btn_hover_bg};
            }}
            """
        )
        self.close_btn.clicked.connect(self.dismiss_animated)
        self.close_btn.hide()

        header.addWidget(dot)
        header.addWidget(self.tag_label)
        header.addStretch(1)
        header.addWidget(self.close_btn)
        root.addLayout(header)

        body_font = theme.font("sans", 13)
        body_max_w = NOTE_WIDTH - 16 - 14 - 2
        elided = elide_multiline(self.raw_text, QFontMetrics(body_font), body_max_w, MAX_BODY_LINES)

        self.body_label = QLabel(elided, self)
        self.body_label.setFont(body_font)
        self.body_label.setWordWrap(True)
        body_color = theme.PARCHMENT_TEXT if is_alarm else theme.INK
        self.body_label.setStyleSheet(f"color: {body_color}; background: transparent;")
        self.body_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        root.addWidget(self.body_label)

        self.adjustSize()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._no_activate_applied:
            try:
                hwnd = int(self.winId())
            except Exception:
                hwnd = 0
            self._no_activate_applied = apply_no_activate_style(hwnd)

    def start_presentation(self, target_pos: QPoint) -> None:
        """从右侧偏移 20px 平移并 250ms 淡入显示（不抢焦点）。"""
        start_pos = QPoint(target_pos.x() + SLIDE_OFFSET_X, target_pos.y())
        self.move(start_pos)
        self.setWindowOpacity(0.0 if self._fade_in_ms > 0 else 1.0)
        self.show()

        if self._fade_in_ms > 0:
            group = QParallelAnimationGroup(self)
            pos_anim = QPropertyAnimation(self, b"pos", group)
            pos_anim.setDuration(self._fade_in_ms)
            pos_anim.setStartValue(start_pos)
            pos_anim.setEndValue(target_pos)
            pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            op_anim = QPropertyAnimation(self, b"windowOpacity", group)
            op_anim.setDuration(self._fade_in_ms)
            op_anim.setStartValue(0.0)
            op_anim.setEndValue(1.0)
            op_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            group.addAnimation(pos_anim)
            group.addAnimation(op_anim)
            self._enter_anim = group
            group.start()
        else:
            self.move(target_pos)
            self.setWindowOpacity(1.0)

        if self._auto_close_enabled and not self._hovered:
            self._start_countdown()

    def move_to_slot(self, target_pos: QPoint) -> None:
        """堆叠重排时平滑上移至新锚点。"""
        if self._dismissing:
            return
        if self._enter_anim is not None and self._enter_anim.state() == QParallelAnimationGroup.State.Running:
            self._enter_anim.stop()
            self.setWindowOpacity(1.0)
        if self._move_anim is not None:
            self._move_anim.stop()
        if self._fade_in_ms <= 0:
            self.move(target_pos)
            return
        anim = QPropertyAnimation(self, b"pos", self)
        anim.setDuration(REFLOW_MS)
        anim.setStartValue(self.pos())
        anim.setEndValue(target_pos)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._move_anim = anim
        anim.start()

    def _start_countdown(self) -> None:
        if not self._auto_close_enabled or self._dismissing:
            return
        if self._remaining_ms <= 0:
            self.dismiss_animated()
            return
        self._timer_started_at = time.monotonic()
        self._auto_timer.start(self._remaining_ms)

    def _pause_countdown(self) -> None:
        if not self._auto_close_enabled or not self._auto_timer.isActive():
            return
        if self._timer_started_at is not None:
            elapsed = int(round((time.monotonic() - self._timer_started_at) * 1000.0))
            self._remaining_ms = max(1, self._remaining_ms - elapsed)
        self._timer_started_at = None
        self._auto_timer.stop()

    def dismiss_animated(self) -> None:
        """平滑淡出后关闭并通知管理器重排。"""
        if self._dismissing:
            return
        self._dismissing = True
        self._auto_timer.stop()
        if self._enter_anim is not None:
            self._enter_anim.stop()
        if self._move_anim is not None:
            self._move_anim.stop()

        if self._fade_out_ms <= 0:
            self._finish_dismiss()
            return

        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(self._fade_out_ms)
        anim.setStartValue(self.windowOpacity())
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        anim.finished.connect(self._finish_dismiss)
        self._exit_anim = anim
        anim.start()

    def _finish_dismiss(self) -> None:
        self.hide()
        self.dismissed.emit(self)
        self.deleteLater()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.close_btn.show()
        self._pause_countdown()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.close_btn.hide()
        if self._auto_close_enabled and not self._dismissing:
            self._start_countdown()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.dismiss_animated()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self)
            self.dismiss_animated()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 8.0, 8.0)

        if self.kind == "alarm":
            bg = QColor(theme.PARCHMENT)
            bg.setAlpha(248)
            border = QColor(theme.CRIMSON)
        else:
            bg = QColor(28, 22, 18, 232)
            border = QColor(196, 186, 222, 185)

        p.fillPath(path, bg)
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)


class FloatingNoteManager(QWidget):
    """桌面浮笺总管：负责全屏避让、右上角堆叠、上限 3 张与点击回调。"""

    note_activated = Signal(object, object)  # (target_widget, payload)
    note_suppressed = Signal(str, str)  # (kind, text)

    def __init__(
        self,
        *,
        max_notes: int = MAX_CONCURRENT_NOTES,
        background_stay_ms: int = BACKGROUND_STAY_MS,
        fade_in_ms: int = FADE_IN_MS,
        fade_out_ms: int = FADE_OUT_MS,
        notification_state_fn: Callable[[], int] | None = None,
        screen_geometry_fn: Callable[[], QRect] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.hide()
        self.max_notes = max(1, int(max_notes))
        self.background_stay_ms = int(background_stay_ms)
        self.fade_in_ms = int(fade_in_ms)
        self.fade_out_ms = int(fade_out_ms)
        self._notification_state_fn = notification_state_fn
        self._screen_geometry_fn = screen_geometry_fn
        self._notes: list[FloatingNote] = []

    @property
    def active_notes(self) -> list[FloatingNote]:
        return list(self._notes)

    def available_screen_geometry(self) -> QRect:
        if self._screen_geometry_fn is not None:
            return self._screen_geometry_fn()
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRect(0, 0, 1920, 1080)

    def show_note(
        self,
        kind: str,
        text: str,
        *,
        target_widget: Any = None,
        payload: Any = None,
        bypass_suppression: bool = False,
    ) -> FloatingNote | None:
        """尝试在主屏右边偏上弹出一张浮笺；若系统处于全屏/勿扰态则静默抑制并返回 None。"""
        clean_kind = "alarm" if kind == "alarm" else "background"
        clean_text = str(text or "").strip()
        if not clean_text:
            return None

        if not bypass_suppression and should_suppress_floating_note(self._notification_state_fn):
            self.note_suppressed.emit(clean_kind, clean_text)
            return None

        # 上限 3 张：满员时优先收起最早的一张「顺口一提」，否则收起最早的一张
        while len(self._notes) >= self.max_notes:
            victim = next((n for n in self._notes if n.kind == "background"), self._notes[0])
            self._notes.remove(victim)
            victim.dismiss_animated()

        note = FloatingNote(
            clean_kind,
            clean_text,
            target_widget=target_widget,
            payload=payload,
            stay_ms=self.background_stay_ms,
            fade_in_ms=self.fade_in_ms,
            fade_out_ms=self.fade_out_ms,
        )
        note.activated.connect(self._on_note_activated)
        note.dismissed.connect(self._on_note_dismissed)

        self._notes.append(note)
        positions = self._compute_positions()
        # 已有卡片若因满员剔除而位置上移，顺滑更新
        for existing, pos in zip(self._notes[:-1], positions[:-1]):
            existing.move_to_slot(pos)
        note.start_presentation(positions[-1])
        return note

    def _compute_positions(self) -> list[QPoint]:
        avail = self.available_screen_geometry()
        heights = [max(68, n.sizeHint().height()) for n in self._notes]
        return compute_stack_positions(avail, heights)

    def _reflow(self) -> None:
        if not self._notes:
            return
        for note, pos in zip(self._notes, self._compute_positions()):
            note.move_to_slot(pos)

    def _on_note_activated(self, note: FloatingNote) -> None:
        self.note_activated.emit(note.target_widget, note.payload)

    def _on_note_dismissed(self, note: FloatingNote) -> None:
        if note in self._notes:
            self._notes.remove(note)
        self._reflow()

    def dismiss_all(self) -> None:
        for note in list(self._notes):
            self._notes.remove(note)
            note.dismiss_animated()
