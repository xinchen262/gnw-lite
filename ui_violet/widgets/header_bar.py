"""顶眉悬浮栏：金丝雀状态灯 + 案头委办标题 + 右侧幽灵按钮组。"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy, QWidget

from ui_violet import theme

_LAMP_TOOLTIPS = {
    "ok": "回忆校准已通过",
    "off": "未启用深度回忆校准",
    "fail": "回忆校准未通过，后台联想暂停",
    "booting": "书房准备中…",
}


class _StatusLamp(QWidget):
    """自绘 8px 带柔和光晕的状态灯。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = "booting"
        self._busy = False
        self._pulse_step = 0
        self.setFixedSize(20, 20)
        self.setToolTip(_LAMP_TOOLTIPS["booting"])
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(120)
        self._pulse_timer.timeout.connect(self._on_pulse)

    def set_state(self, state: str, detail: str = "") -> None:
        self._state = state if state in _LAMP_TOOLTIPS else "off"
        tip = _LAMP_TOOLTIPS[self._state]
        if detail and self._state == "fail":
            tip = f"{tip}"
        self.setToolTip(tip)
        self._sync_timer()
        self.update()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._sync_timer()
        self.update()

    def _sync_timer(self) -> None:
        if self._state == "booting" or self._busy:
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse_step = 0

    def _on_pulse(self) -> None:
        self._pulse_step = (self._pulse_step + 1) % 12
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        color_hex = {
            "ok": theme.EMERALD,
            "off": theme.AMBER,
            "fail": theme.ALERT,
            "booting": theme.LAMP_IDLE,
        }.get(self._state, theme.LAMP_IDLE)
        base = QColor(color_hex)

        breath = 1.0
        if self._state == "booting" or self._busy:
            # 轻柔呼吸：0.55 ~ 1.0
            phase = abs(self._pulse_step - 6) / 6.0
            breath = 0.55 + 0.45 * phase

        cx, cy = self.width() / 2.0, self.height() / 2.0
        halo = QRadialGradient(cx, cy, 9.0)
        halo_c = QColor(base)
        halo_c.setAlpha(int(120 * breath))
        halo.setColorAt(0.0, halo_c)
        halo_out = QColor(base)
        halo_out.setAlpha(0)
        halo.setColorAt(1.0, halo_out)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawEllipse(QRectF(cx - 9.0, cy - 9.0, 18.0, 18.0))

        core = QColor(base)
        core.setAlpha(int(240 * breath))
        p.setBrush(core)
        p.drawEllipse(QRectF(cx - 4.0, cy - 4.0, 8.0, 8.0))


class _GoalLabel(QLabel):
    """按可用宽度自动省略显示的案头委办标题。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._goal = ""
        self.setFont(theme.font("serif", 15, bold=True))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(120)
        self.setStyleSheet(f"color: {theme.INK}; background: transparent;")
        self.set_goal("")

    def set_goal(self, goal: str) -> None:
        self._goal = goal.strip()
        self.setToolTip(self._goal or "暂无案头委办")
        self._refresh_elided()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_elided()

    def _refresh_elided(self) -> None:
        full = f"案头委办 · {self._goal}" if self._goal else "案头委办 · 静候交代"
        fm = QFontMetrics(self.font())
        avail = max(80, self.width() - 4)
        self.setText(fm.elidedText(full, Qt.TextElideMode.ElideRight, avail))


class HeaderBar(QWidget):
    """单行 40px 透明悬浮顶眉。"""

    notes_clicked = Signal()
    perspective_clicked = Signal()
    tick_requested = Signal()
    perspective_toggled = Signal(bool)
    export_requested = Signal()
    auto_tick_toggled = Signal(bool)
    canary_requested = Signal()
    curtain_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(theme.HEADER_H)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(theme.MARGIN - 4, 4, theme.MARGIN - 4, 4)
        layout.setSpacing(10)

        self.lamp = _StatusLamp(self)
        self.goal_label = _GoalLabel(self)

        self.curtain_btn = self._make_ghost_btn("垂帘静默", is_symbol=False)
        self.curtain_btn.setCheckable(True)
        self.curtain_btn.setToolTip("开启后立即暂停桌面旁观，也不再附带今日见闻")
        self.notes_btn = self._make_ghost_btn("手记", is_symbol=False)
        self.persp_btn = self._make_ghost_btn("透视", is_symbol=False)
        self.gear_btn = self._make_ghost_btn("⚙", is_symbol=True)
        self.gear_btn.setToolTip("书房选项")

        self.curtain_btn.toggled.connect(self._on_curtain_btn_toggled)
        self.notes_btn.clicked.connect(self.notes_clicked)
        self.persp_btn.clicked.connect(self.perspective_clicked)
        self.gear_btn.clicked.connect(self._open_menu)

        layout.addWidget(self.lamp)
        layout.addWidget(self.goal_label, 1)
        layout.addWidget(self.curtain_btn)
        layout.addWidget(self.notes_btn)
        layout.addWidget(self.persp_btn)
        layout.addWidget(self.gear_btn)

        self._menu = QMenu(self)
        self._menu.setStyleSheet(
            f"""
            QMenu {{
                background-color: #211914;
                color: {theme.INK};
                border: 1px solid rgba(168, 135, 82, 0.7);
                border-radius: 6px;
                padding: 6px 4px;
            }}
            QMenu::item {{
                padding: 7px 18px 7px 14px;
                border-radius: 4px;
            }}
            QMenu::item:selected {{
                background-color: rgba(168, 135, 82, 0.25);
                color: {theme.BRASS_LIGHT};
            }}
            QMenu::separator {{
                height: 1px;
                background: rgba(168, 135, 82, 0.28);
                margin: 4px 10px;
            }}
            """
        )
        self._menu.setFont(theme.font("sans", 13))

        self.act_tick = self._menu.addAction("立即巡视一次")
        self.act_tick.triggered.connect(self.tick_requested)

        self.act_persp = self._menu.addAction("透视显示")
        self.act_persp.setCheckable(True)
        self.act_persp.toggled.connect(self.perspective_toggled)

        self.act_auto = self._menu.addAction("定时巡视")
        self.act_auto.setCheckable(True)
        self.act_auto.setChecked(True)
        self.act_auto.toggled.connect(self.auto_tick_toggled)

        self._menu.addSeparator()

        self.act_canary = self._menu.addAction("重新校准回忆")
        self.act_canary.triggered.connect(self.canary_requested)

        self.act_export = self._menu.addAction("导出今日手记汇总")
        self.act_export.triggered.connect(self.export_requested)

    def _make_ghost_btn(self, text: str, *, is_symbol: bool) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFont(theme.font("symbol" if is_symbol else "sans", 15 if is_symbol else 13))
        btn.setFlat(True)
        self._apply_btn_style(btn, active=False)
        return btn

    def _apply_btn_style(self, btn: QPushButton, *, active: bool) -> None:
        color = theme.BRASS_LIGHT if active else theme.INK_DIM
        bg = "rgba(168, 135, 82, 0.16)" if active else "transparent"
        btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {color};
                background-color: {bg};
                border: none;
                border-radius: 4px;
                padding: 4px 10px;
            }}
            QPushButton:hover {{
                color: {theme.BRASS_LIGHT};
                background-color: rgba(168, 135, 82, 0.14);
            }}
            """
        )

    def _open_menu(self) -> None:
        pos = self.gear_btn.mapToGlobal(self.gear_btn.rect().bottomRight())
        pos.setX(pos.x() - self._menu.sizeHint().width())
        self._menu.popup(pos)

    def set_goal(self, goal: str) -> None:
        self.goal_label.set_goal(goal)

    def set_canary_state(self, state: str, detail: str = "") -> None:
        self.lamp.set_state(state, detail)

    def set_busy(self, busy: bool) -> None:
        self.lamp.set_busy(busy)

    def set_drawer_active(self, which: str | None) -> None:
        self._apply_btn_style(self.notes_btn, active=(which == "notes"))
        self._apply_btn_style(self.persp_btn, active=(which == "perspective"))

    def set_perspective_checked(self, checked: bool) -> None:
        self.act_persp.blockSignals(True)
        self.act_persp.setChecked(checked)
        self.act_persp.blockSignals(False)

    def _on_curtain_btn_toggled(self, checked: bool) -> None:
        self._apply_btn_style(self.curtain_btn, active=checked)
        self.curtain_toggled.emit(checked)

    def set_curtain_checked(self, checked: bool) -> None:
        self.curtain_btn.blockSignals(True)
        self.curtain_btn.setChecked(bool(checked))
        self._apply_btn_style(self.curtain_btn, active=bool(checked))
        self.curtain_btn.blockSignals(False)

    def set_auto_tick_checked(self, checked: bool) -> None:
        self.act_auto.blockSignals(True)
        self.act_auto.setChecked(checked)
        self.act_auto.blockSignals(False)
