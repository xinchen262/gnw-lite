"""右侧平滑滑出抽屉：[手记] 抽屉与 [透视] 抽屉。"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui_violet import theme


def _fmt_dt(ts: float | None) -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(float(ts)).strftime("%m-%d %H:%M")


def _importance_dots(imp: float) -> str:
    filled = max(1, min(5, int(round(float(imp) * 5))))
    return "●" * filled + "○" * (5 - filled)


class SlideDrawer(QFrame):
    """右侧平滑滑出的通用抽屉容器。"""

    closed_signal = Signal()

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_open = False
        self._parent_w = 1600
        self._parent_h = 900
        self.setObjectName("SlideDrawer")
        self.setStyleSheet(
            f"""
            QFrame#SlideDrawer {{
                background-color: rgba(24, 18, 15, 242);
                border-left: 1px solid {theme.BRASS};
            }}
            """
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(18, 14, 14, 10)
        top_bar.setSpacing(8)

        self.title_label = QLabel(title, self)
        self.title_label.setFont(theme.font("serif", 16, bold=True))
        self.title_label.setStyleSheet(f"color: {theme.INK}; background: transparent;")

        close_btn = QPushButton("收起", self)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setFont(theme.font("sans", 12))
        close_btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {theme.INK_DIM};
                background: transparent;
                border: 1px solid rgba(168, 135, 82, 0.45);
                border-radius: 4px;
                padding: 3px 10px;
            }}
            QPushButton:hover {{
                color: {theme.BRASS_LIGHT};
                background: rgba(168, 135, 82, 0.16);
            }}
            """
        )
        close_btn.clicked.connect(self.close_animated)

        top_bar.addWidget(self.title_label, 1)
        top_bar.addWidget(close_btn)
        outer.addLayout(top_bar)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setStyleSheet(
            f"""
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollBar:vertical {{
                width: 6px;
                background: transparent;
                margin: 2px 0px;
            }}
            QScrollBar::handle:vertical {{
                background: rgba(168, 135, 82, 0.45);
                border-radius: 3px;
                min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: rgba(212, 181, 122, 0.78);
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
                background: none;
            }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: none;
            }}
            """
        )
        self.scroll.viewport().setStyleSheet("background: transparent;")

        self.body = QWidget(self.scroll)
        self.body.setStyleSheet("background: transparent;")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(18, 6, 18, 18)
        self.body_layout.setSpacing(14)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)

        self._anim = QPropertyAnimation(self, b"pos", self)
        self._anim.setDuration(theme.ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._on_anim_finished)
        self.hide()

    @property
    def is_open(self) -> bool:
        return self._is_open

    def reposition(self, win_w: int, win_h: int) -> None:
        self._parent_w = win_w
        self._parent_h = win_h
        dw = theme.drawer_width(win_w)
        dh = max(200, win_h - theme.HEADER_H)
        self.resize(dw, dh)
        target_x = win_w - dw if self._is_open else win_w
        self.move(target_x, theme.HEADER_H)

    def open_animated(self) -> None:
        dw = theme.drawer_width(self._parent_w)
        dh = max(200, self._parent_h - theme.HEADER_H)
        self.resize(dw, dh)
        if not self.isVisible():
            self.move(self._parent_w, theme.HEADER_H)
            self.show()
        self.raise_()
        self._is_open = True
        self._anim.stop()
        self._anim.setStartValue(self.pos())
        self._anim.setEndValue(QPoint(self._parent_w - dw, theme.HEADER_H))
        self._anim.start()

    def close_animated(self) -> None:
        if not self._is_open and not self.isVisible():
            return
        self._is_open = False
        self._anim.stop()
        self._anim.setStartValue(self.pos())
        self._anim.setEndValue(QPoint(self._parent_w, theme.HEADER_H))
        self._anim.start()
        self.closed_signal.emit()

    def _on_anim_finished(self) -> None:
        if not self._is_open:
            self.hide()


class NotesDrawer(SlideDrawer):
    """[手记] 抽屉：案头委办编辑、活跃待办清单、活跃所记之事。"""

    goal_submitted = Signal(str)
    task_done_clicked = Signal(str)
    record_struck_clicked = Signal(str)
    fact_mute_toggled = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("手记簿", parent)

        # 1. 案头委办
        sec1 = QLabel("案头委办", self.body)
        sec1.setFont(theme.font("serif", 13, bold=True))
        sec1.setStyleSheet(f"color: {theme.BRASS_LIGHT};")
        self.body_layout.addWidget(sec1)

        goal_row = QHBoxLayout()
        goal_row.setSpacing(8)
        self.goal_edit = QLineEdit(self.body)
        self.goal_edit.setFont(theme.font("sans", 13))
        self.goal_edit.setPlaceholderText("写下近来聚焦的事项…")
        self.goal_edit.setStyleSheet(
            f"""
            QLineEdit {{
                background-color: rgba(40, 30, 22, 0.72);
                color: {theme.INK};
                border: 1px solid rgba(168, 135, 82, 0.55);
                border-radius: 4px;
                padding: 6px 10px;
            }}
            """
        )
        self.goal_btn = QPushButton("改定", self.body)
        self.goal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.goal_btn.setFont(theme.font("sans", 12))
        self.goal_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {theme.PRUSSIAN};
                color: #E9E2D2;
                border: none;
                border-radius: 4px;
                padding: 6px 14px;
            }}
            QPushButton:hover {{
                background-color: {theme.PRUSSIAN_HOVER};
            }}
            """
        )
        self.goal_btn.clicked.connect(self._emit_goal)
        self.goal_edit.returnPressed.connect(self._emit_goal)
        goal_row.addWidget(self.goal_edit, 1)
        goal_row.addWidget(self.goal_btn)
        self.body_layout.addLayout(goal_row)

        # 2. 待办清单
        self.todo_title = QLabel("待办（0）", self.body)
        self.todo_title.setFont(theme.font("serif", 13, bold=True))
        self.todo_title.setStyleSheet(f"color: {theme.BRASS_LIGHT};")
        self.body_layout.addWidget(self.todo_title)

        self.todo_list = self._make_list_widget(min_h=140)
        self.body_layout.addWidget(self.todo_list)

        # 3. 所记之事
        self.fact_title = QLabel("所记之事（0）", self.body)
        self.fact_title.setFont(theme.font("serif", 13, bold=True))
        self.fact_title.setStyleSheet(f"color: {theme.BRASS_LIGHT};")
        self.body_layout.addWidget(self.fact_title)

        self.fact_list = self._make_list_widget(min_h=220)
        self.body_layout.addWidget(self.fact_list, 1)

    def _make_list_widget(self, *, min_h: int) -> QListWidget:
        lw = QListWidget(self.body)
        lw.setFont(theme.font("sans", 13))
        lw.setWordWrap(True)
        lw.setMinimumHeight(min_h)
        lw.setStyleSheet(
            f"""
            QListWidget {{
                background-color: rgba(34, 25, 19, 0.55);
                color: {theme.INK};
                border: 1px solid rgba(168, 135, 82, 0.32);
                border-radius: 4px;
                padding: 4px;
            }}
            QListWidget::item {{
                padding: 6px 8px;
                border-bottom: 1px solid rgba(168, 135, 82, 0.14);
            }}
            QListWidget::item:selected {{
                background-color: rgba(168, 135, 82, 0.22);
                color: {theme.INK};
            }}
            """
        )
        return lw

    def _emit_goal(self) -> None:
        text = self.goal_edit.text().strip()
        if text:
            self.goal_submitted.emit(text)

    def _make_inline_btn(self, label: str, *, accent: bool = False) -> QPushButton:
        btn = QPushButton(label)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFont(theme.font("sans", 11))
        border_col = "rgba(168, 135, 82, 0.55)" if accent else "rgba(168, 135, 82, 0.32)"
        text_col = theme.BRASS_LIGHT if accent else theme.INK_DIM
        btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {text_col};
                background: transparent;
                border: 1px solid {border_col};
                border-radius: 3px;
                padding: 1px 7px;
            }}
            QPushButton:hover {{
                color: {theme.INK};
                background: rgba(168, 135, 82, 0.22);
                border-color: rgba(212, 181, 122, 0.75);
            }}
            """
        )
        return btn

    def _add_record_row(
        self,
        lw: QListWidget,
        text: str,
        actions: list[tuple[str, bool, Any]],
        *,
        dimmed: bool = False,
    ) -> None:
        row_widget = QWidget()
        row_widget.setStyleSheet("background: transparent;")
        vbox = QVBoxLayout(row_widget)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(5)

        lbl = QLabel(text, row_widget)
        lbl.setWordWrap(True)
        lbl.setFont(theme.font("sans", 12))
        lbl.setStyleSheet(f"color: {theme.INK_DIM if dimmed else theme.INK}; background: transparent;")
        vbox.addWidget(lbl)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        btn_row.addStretch(1)
        for label, is_accent, cb in actions:
            btn = self._make_inline_btn(label, accent=is_accent)
            btn.clicked.connect(cb)
            btn_row.addWidget(btn)
        vbox.addLayout(btn_row)

        item = QListWidgetItem(lw)
        avail_w = max(240, lw.viewport().width() - 16)
        row_widget.setFixedWidth(avail_w)
        row_widget.adjustSize()
        hint = row_widget.sizeHint()
        item.setSizeHint(hint)
        lw.addItem(item)
        lw.setItemWidget(item, row_widget)

    def update_snapshot(self, snap: dict[str, Any]) -> None:
        if not self.goal_edit.hasFocus():
            self.goal_edit.setText(str(snap.get("goal", "")))

        memories = snap.get("memories") or []
        tasks = [m for m in memories if m.get("kind") == "task"]
        facts = [m for m in memories if m.get("kind") == "fact"]

        self.todo_title.setText(f"待办（{len(tasks)}）")
        self.fact_title.setText(f"所记之事（{len(facts)}）")

        todo_scroll = self.todo_list.verticalScrollBar().value()
        self.todo_list.clear()
        if not tasks:
            self.todo_list.addItem("眼下暂无待办约定")
        else:
            for t in tasks:
                rid = str(t.get("id") or "")
                due_s = _fmt_dt(t.get("due_at"))
                rc = int(t.get("reminder_count") or 0)
                line = f"{t.get('content', '')} · 到期 {due_s} · 已提醒 {rc} 次"
                if t.get("alarm_retired"):
                    line += " · 已过期（不再自动提醒）"
                elif t.get("overdue_24h"):
                    line += " · 已过期"
                elif t.get("deferred"):
                    line += " · 暂缓提醒"
                elif t.get("cd_alarm"):
                    line += " · 冷却中"
                self._add_record_row(
                    self.todo_list,
                    line,
                    [
                        ("销号", True, lambda _checked=False, _id=rid: self.task_done_clicked.emit(_id)),
                        ("划去", False, lambda _checked=False, _id=rid: self.record_struck_clicked.emit(_id)),
                    ],
                    dimmed=bool(t.get("alarm_retired") or t.get("overdue_24h")),
                )
        self.todo_list.verticalScrollBar().setValue(todo_scroll)

        fact_scroll = self.fact_list.verticalScrollBar().value()
        self.fact_list.clear()
        if not facts:
            self.fact_list.addItem("尚未记下长期事实")
        else:
            for f in facts:
                rid = str(f.get("id") or "")
                muted = bool(f.get("bg_muted"))
                dots = _importance_dots(float(f.get("importance") or 0.5))
                if muted:
                    tail = "（不再后台提醒）"
                elif f.get("cd_bg"):
                    tail = "（近日已提过）"
                else:
                    tail = ""
                mute_label = "恢复提醒" if muted else "不再提醒"
                self._add_record_row(
                    self.fact_list,
                    f"{dots}  {f.get('content', '')}{tail}",
                    [
                        (
                            mute_label,
                            False,
                            lambda _checked=False, _id=rid, _m=not muted: self.fact_mute_toggled.emit(_id, _m),
                        ),
                        ("划去", False, lambda _checked=False, _id=rid: self.record_struck_clicked.emit(_id)),
                    ],
                    dimmed=muted,
                )
        self.fact_list.verticalScrollBar().setValue(fact_scroll)


class PerspectiveDrawer(SlideDrawer):
    """[透视] 抽屉：承载全部底层数值、Top-3 分数、0.50 废纸篓、due_in_minutes 核对与外周感知。"""

    clear_ring_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("内核透视", parent)

        self.counters_lbl = self._mono_block()
        self.body_layout.addWidget(self._section_title("1. 校准与计数"))
        self.body_layout.addWidget(self.counters_lbl)

        self.body_layout.addWidget(self._section_title("2. Top-3 原始分"))
        self.top3_table = QTableWidget(0, 5, self.body)
        self.top3_table.setHorizontalHeaderLabels(["id", "kind", "rel", "I", "score"])
        self.top3_table.setFont(theme.font("mono", 11))
        self.top3_table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.top3_table.verticalHeader().setVisible(False)
        self.top3_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.top3_table.setMinimumHeight(112)
        self.top3_table.setMaximumHeight(136)
        hdr = self.top3_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 52), (2, 74), (3, 52), (4, 74)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.top3_table.setColumnWidth(col, width)
        self.top3_table.setStyleSheet(
            f"""
            QTableWidget {{
                background-color: rgba(34, 25, 19, 0.65);
                color: {theme.INK};
                gridline-color: rgba(168, 135, 82, 0.25);
                border: 1px solid rgba(168, 135, 82, 0.35);
            }}
            QHeaderView::section {{
                background-color: rgba(45, 34, 26, 0.9);
                color: {theme.BRASS_LIGHT};
                border: none;
                padding: 4px;
            }}
            """
        )
        self.body_layout.addWidget(self.top3_table)

        self.body_layout.addWidget(self._section_title("3. 0.50 废纸篓（被拦提案）"))
        self.blocked_lbl = self._mono_block()
        self.body_layout.addWidget(self.blocked_lbl)

        self.body_layout.addWidget(self._section_title("4. due_in_minutes 核对"))
        self.due_lbl = self._mono_block()
        self.body_layout.addWidget(self.due_lbl)

        self.body_layout.addWidget(self._section_title("5. 静默统计与异常"))
        self.silent_lbl = self._mono_block()
        self.body_layout.addWidget(self.silent_lbl)

        amb_hdr = QHBoxLayout()
        amb_hdr.setContentsMargins(0, 0, 0, 0)
        amb_hdr.setSpacing(8)
        amb_hdr.addWidget(self._section_title("6. 外周感知（今日见闻环）"), 1)
        self.clear_ring_btn = QPushButton("清空见闻", self.body)
        self.clear_ring_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_ring_btn.setFont(theme.font("sans", 11))
        self.clear_ring_btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {theme.INK_DIM};
                background: transparent;
                border: 1px solid rgba(168, 135, 82, 0.45);
                border-radius: 4px;
                padding: 2px 9px;
            }}
            QPushButton:hover {{
                color: {theme.BRASS_LIGHT};
                background: rgba(168, 135, 82, 0.16);
            }}
            """
        )
        self.clear_ring_btn.clicked.connect(self.clear_ring_requested)
        amb_hdr.addWidget(self.clear_ring_btn)
        self.body_layout.addLayout(amb_hdr)

        self.ambient_lbl = self._mono_block()
        self.ambient_lbl.setText("状态: 旁观中\n当前语境: —\n今日见闻: 暂无")
        self.body_layout.addWidget(self.ambient_lbl)
        self.body_layout.addStretch(1)

    def _section_title(self, text: str) -> QLabel:
        lbl = QLabel(text, self.body)
        lbl.setFont(theme.font("serif", 13, bold=True))
        lbl.setStyleSheet(f"color: {theme.BRASS_LIGHT};")
        return lbl

    def _mono_block(self) -> QLabel:
        lbl = QLabel("—", self.body)
        lbl.setFont(theme.font("mono", 12))
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"""
            QLabel {{
                background-color: rgba(34, 25, 19, 0.58);
                color: {theme.INK};
                border: 1px solid rgba(168, 135, 82, 0.28);
                border-radius: 4px;
                padding: 8px 10px;
            }}
            """
        )
        return lbl

    def update_snapshot(self, snap: dict[str, Any]) -> None:
        audit = snap.get("audit") or {}
        canary = audit.get("canary") or {}
        c_state = canary.get("state", "off")
        c_line = (
            f"state={c_state} pos={canary.get('positive', '—')} "
            f"neg={canary.get('negative', '—')} gate={canary.get('gate', '—')}"
        )
        counters_text = "\n".join(
            [
                f"scorer_mode : {audit.get('scorer_mode', '—')}",
                f"canary      : {c_line}",
                f"rerank      : req={audit.get('rerank_requests', '—')} hit={audit.get('rerank_cache_hits', '—')} deg={audit.get('rerank_degraded', '—')}",
                f"embed       : http={audit.get('embed_http_requests', '—')} reject={audit.get('embed_floor_rejects', '—')}",
                f"workspace   : daily_bg={snap.get('daily_bg', 0)}/{snap.get('budget', 8)} | ver={snap.get('version', 1)} | ign={snap.get('ignition_count', 0)}",
            ]
        )
        self.counters_lbl.setText(counters_text)

        top3 = audit.get("last_top3") or []
        self.top3_table.setRowCount(len(top3))
        for row_idx, item in enumerate(top3):
            rel = item.get("rel")
            imp = item.get("importance")
            sc = item.get("score")
            vals = [
                str(item.get("id", "")),
                str(item.get("kind", "")),
                f"{float(rel):.4f}" if rel is not None else "—",
                f"{float(imp):.2f}" if imp is not None else "—",
                f"{float(sc):.4f}" if sc is not None else "—",
            ]
            for col_idx, v in enumerate(vals):
                self.top3_table.setItem(row_idx, col_idx, QTableWidgetItem(v))

        blocked = audit.get("blocked") or []
        if not blocked:
            self.blocked_lbl.setText("暂无被 0.50 门禁拦下的提案")
        else:
            lines = [
                f"[{b.get('ts_local', '')}] I={b.get('importance')} (<{b.get('floor', 0.5)}) | {b.get('content', '')}"
                for b in reversed(blocked[-12:])
            ]
            self.blocked_lbl.setText("\n".join(lines))

        due_list = audit.get("due_audit_recent") or []
        if not due_list:
            self.due_lbl.setText("暂无定时任务换算记录")
        else:
            lines = []
            for d in reversed(due_list[-8:]):
                mark = "✓" if d.get("ok") is True else ("✗" if d.get("ok") is False else "·")
                k_dt = _fmt_dt(d.get("kernel_due_at"))
                lines.append(
                    f"{mark} {d.get('content', '')} | in={d.get('due_in_minutes')}m "
                    f"raw={d.get('due_at_raw')} -> {k_dt} (Δ={d.get('delta_min')}m)"
                )
            self.due_lbl.setText("\n".join(lines))

        silent = audit.get("silent_reasons") or {}
        silent_str = ", ".join(f"{k}={v}" for k, v in silent.items()) if silent else "无"
        last_err = audit.get("last_error") or "无"
        self.silent_lbl.setText(f"silent_reasons: {silent_str}\nlast_error    : {last_err}")

    def update_observer_state(self, obs_snap: dict[str, Any]) -> None:
        status_text = str(obs_snap.get("status_text") or "旁观中")
        cur_label = str(obs_snap.get("current_label") or "—")
        entries = obs_snap.get("ring_entries") or []
        ambient_note = str(obs_snap.get("ambient_note") or "")

        lines = [
            f"状态    : {status_text}",
            f"当前语境: {cur_label}",
        ]
        if not entries:
            lines.append("今日见闻: 暂无")
        else:
            lines.append(f"今日见闻（{len(entries)}/5）:")
            for item in entries:
                lines.append(
                    f"  - [{item.get('period', '')}] {item.get('label', '')}（{item.get('duration_phrase', '')}）"
                )
        if ambient_note:
            lines.append(f"环境底色: {ambient_note}")
        self.ambient_lbl.setText("\n".join(lines))
