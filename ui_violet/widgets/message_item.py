"""四态消息组件：主回复 / 用户发言 / 约期将至卡 / 忽而记起卡 / 轻量提示行（支持引用与图片）。"""
from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui_violet import theme


def _fmt_hhmm(ts: float | None) -> str:
    if not ts:
        return datetime.now().strftime("%H:%M")
    return datetime.fromtimestamp(float(ts)).strftime("%H:%M")


def _make_context_menu_style() -> str:
    return f"""
        QMenu {{
            background-color: #211914;
            color: {theme.INK};
            border: 1px solid rgba(168, 135, 82, 0.72);
            border-radius: 6px;
            padding: 5px 4px;
        }}
        QMenu::item {{
            padding: 6px 16px 6px 12px;
            border-radius: 4px;
        }}
        QMenu::item:selected {{
            background-color: rgba(168, 135, 82, 0.25);
            color: {theme.BRASS_LIGHT};
        }}
        QMenu::separator {{
            height: 1px;
            background: rgba(168, 135, 82, 0.25);
            margin: 4px 8px;
        }}
    """


def _make_quote_ghost_btn(parent: QWidget, *, light_bg: bool = False) -> QPushButton:
    btn = QPushButton("引用", parent)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFont(theme.font("sans", 11))
    btn.setToolTip("引用此条消息")
    fg = "#7A5B44" if light_bg else theme.MUTED
    hover_fg = theme.PARCHMENT_TEXT if light_bg else theme.BRASS_LIGHT
    hover_bg = "rgba(168, 135, 82, 0.22)" if light_bg else "rgba(168, 135, 82, 0.16)"
    btn.setStyleSheet(
        f"""
        QPushButton {{
            color: {fg};
            background: transparent;
            border: none;
            border-radius: 3px;
            padding: 1px 6px;
        }}
        QPushButton:hover {{
            color: {hover_fg};
            background-color: {hover_bg};
        }}
        """
    )
    btn.hide()
    return btn


class _SelectableLabel(QLabel):
    """支持鼠标划词触发悬浮引用、以及右键菜单引用选中/整条消息的正文标签。"""

    selection_made = Signal(str, object)   # selected_text, QPoint(global)
    selection_cleared = Signal()
    quote_selection = Signal(str)
    quote_whole = Signal()

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            sel = self.selectedText().strip() if self.hasSelectedText() else ""
            if sel:
                self.selection_made.emit(sel, event.globalPosition().toPoint())
            else:
                self.selection_cleared.emit()

    def _open_context_menu(self, pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_make_context_menu_style())
        menu.setFont(theme.font("sans", 12))

        sel = self.selectedText().strip() if self.hasSelectedText() else ""
        if sel:
            act_q_sel = menu.addAction("引用选中内容")
            act_q_sel.triggered.connect(lambda: self.quote_selection.emit(sel))
            act_copy_sel = menu.addAction("复制选中文字")
            act_copy_sel.triggered.connect(lambda: QApplication.clipboard().setText(sel))
            menu.addSeparator()

        act_q_all = menu.addAction("引用此条消息")
        act_q_all.triggered.connect(self.quote_whole)
        act_copy_all = menu.addAction("复制全文")
        act_copy_all.triggered.connect(lambda: QApplication.clipboard().setText(self.text()))

        menu.exec(self.mapToGlobal(pos))


class _QuoteBanner(QFrame):
    """显示在消息气泡上方的引用块（先引用，再正文和图片）。"""

    def __init__(self, quote: dict[str, Any], *, align_right: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sender = str(quote.get("sender") or "对方")
        self._raw_text = str(quote.get("text") or "").strip()
        self._single_line = " ".join(self._raw_text.split())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setToolTip(f"引用 {self._sender}：\n{self._raw_text}")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(2)

        preview = self._single_line
        if len(preview) > 76:
            preview = preview[:75] + "…"
        self._lbl = QLabel(f"{self._sender}：{preview}", self)
        self._lbl.setFont(theme.font("sans", 12))
        self._lbl.setWordWrap(True)
        self._lbl.setStyleSheet(f"color: {theme.INK_DIM}; background: transparent;")
        layout.addWidget(self._lbl)

    def natural_width(self) -> int:
        fm = QFontMetrics(self._lbl.font())
        return fm.horizontalAdvance(self._lbl.text()) + 26

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(50, 38, 28, 152))
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.32), 1.0))
        p.drawRoundedRect(rect, 5.0, 5.0)
        # 左侧黄铜引线
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qcolor(theme.BRASS_LIGHT, 0.85))
        p.drawRoundedRect(QRectF(1.0, 4.0, 2.5, max(4.0, rect.height() - 8.0)), 1.0, 1.0)


class _BubbleImageTile(QWidget):
    """消息气泡内的单张圆角图片（点击查看大图）。"""

    clicked = Signal(str)

    def __init__(self, att: dict[str, Any], *, single: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._abs_path = str(att.get("abs_path") or "")
        self._name = str(att.get("name") or "图片")
        self._pix = QPixmap()

        if self._abs_path and Path(self._abs_path).exists():
            raw = QPixmap(self._abs_path)
            if not raw.isNull():
                if single:
                    max_w, max_h = 220, 170
                    if raw.width() > max_w or raw.height() > max_h:
                        self._pix = raw.scaled(
                            max_w,
                            max_h,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    else:
                        self._pix = raw
                    self.setFixedSize(max(64, self._pix.width()), max(48, self._pix.height()))
                else:
                    side = 92
                    scaled = raw.scaled(
                        side,
                        side,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    x = max(0, (scaled.width() - side) // 2)
                    y = max(0, (scaled.height() - side) // 2)
                    self._pix = scaled.copy(x, y, side, side)
                    self.setFixedSize(side, side)

        if self._pix.isNull():
            self.setFixedSize(120, 54)
            self.setToolTip(f"{self._name}（原图已移走）")
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(f"{self._name}\n点击查看大图")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._pix.isNull() and self._abs_path:
            self.clicked.emit(self._abs_path)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 6.0, 6.0)
        p.save()
        p.setClipPath(path)
        if not self._pix.isNull():
            p.drawPixmap(0, 0, self._pix)
        else:
            p.fillRect(rect, QColor(44, 34, 26, 200))
            p.setFont(theme.font("sans", 11))
            p.setPen(theme.qcolor(theme.MUTED))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "图片已移走")
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.55), 1.0))
        p.drawRoundedRect(rect, 6.0, 6.0)


class _ImageGrid(QWidget):
    """气泡内图片排布区（单图自然比例 / 多图最多 3 列网格）。"""

    image_clicked = Signal(str)

    def __init__(self, attachments: list[dict[str, Any]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setSpacing(6)

        single = len(attachments) == 1
        cols = 1 if single else (2 if len(attachments) <= 4 else 3)
        self._tile_widths: list[int] = []
        for idx, att in enumerate(attachments):
            tile = _BubbleImageTile(att, single=single, parent=self)
            tile.clicked.connect(self.image_clicked)
            self._tile_widths.append(tile.width())
            grid.addWidget(tile, idx // cols, idx % cols)

        self._cols = min(cols, len(attachments))

    def preferred_width(self) -> int:
        if not self._tile_widths:
            return 0
        if self._cols == 1:
            return self._tile_widths[0]
        return self._cols * 92 + (self._cols - 1) * 6


class MessageItem(QWidget):
    """所有聊天流消息组件的基类，承载状态、引用与透视附注开关。"""

    quote_requested = Signal(dict)
    selection_quote_popup = Signal(str, str, object)  # sender, selected_text, QPoint
    selection_cleared = Signal()
    image_clicked = Signal(str)

    def __init__(
        self,
        state: str,
        *,
        sender_name: str = "",
        raw_content: str = "",
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        self._sender_name = sender_name
        self._message_text = raw_content
        self._perspective = False
        self._perspective_note = perspective_note
        self._hover_quote_btn: QPushButton | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._persp_label: QLabel | None = None

    def _wire_selectable_label(self, lbl: _SelectableLabel) -> None:
        lbl.selection_made.connect(
            lambda txt, pt: self.selection_quote_popup.emit(self._sender_name, txt, pt)
        )
        lbl.selection_cleared.connect(self.selection_cleared)
        lbl.quote_selection.connect(self._emit_selection_quote)
        lbl.quote_whole.connect(self._emit_whole_quote)

    def _emit_whole_quote(self) -> None:
        text = self._message_text.strip()
        if not text:
            return
        self.quote_requested.emit(
            {"sender": self._sender_name, "text": text, "mode": "message"}
        )

    def _emit_selection_quote(self, selected: str) -> None:
        clean = selected.strip()
        if not clean:
            return
        self.quote_requested.emit(
            {"sender": self._sender_name, "text": clean, "mode": "selection"}
        )

    def enterEvent(self, event) -> None:
        if self._hover_quote_btn is not None and self._message_text.strip():
            self._hover_quote_btn.show()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_quote_btn is not None:
            self._hover_quote_btn.hide()
        super().leaveEvent(event)

    def _init_perspective_label(self, layout: QVBoxLayout, *, light_bg: bool = False) -> None:
        lbl = QLabel(self._perspective_note, self)
        lbl.setFont(theme.font("mono", 11))
        lbl.setWordWrap(True)
        color = "#7C6854" if light_bg else theme.MUTED
        lbl.setStyleSheet(f"color: {color}; background: transparent;")
        lbl.setVisible(self._perspective and bool(self._perspective_note))
        layout.addWidget(lbl)
        self._persp_label = lbl

    def set_perspective(self, enabled: bool) -> None:
        self._perspective = bool(enabled)
        if self._persp_label is not None:
            self._persp_label.setVisible(self._perspective and bool(self._perspective_note))
            self._persp_label.updateGeometry()
        self.updateGeometry()


class ReplyMessage(MessageItem):
    """去气泡蓝线主回复（含划除/销号手写脚注、引用按钮与降级提示）。"""

    def __init__(
        self,
        *,
        content: str,
        ts: float | None = None,
        struck: list[dict[str, str]] | None = None,
        completed: list[dict[str, str]] | None = None,
        xml_fallback: bool = False,
        quote: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "reply",
            sender_name="薇尔莉特",
            raw_content=content,
            perspective_note=perspective_note,
            parent=parent,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 4, 8, 4)
        layout.setSpacing(5)

        if quote and str(quote.get("text") or "").strip():
            layout.addWidget(_QuoteBanner(quote, parent=self))

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(8)

        header = QLabel(f"薇尔莉特 · {_fmt_hhmm(ts)}", self)
        header.setFont(theme.font("serif", 12))
        header.setStyleSheet(f"color: {theme.INK_DIM}; background: transparent;")
        hdr_row.addWidget(header)

        q_btn = _make_quote_ghost_btn(self, light_bg=False)
        q_btn.clicked.connect(self._emit_whole_quote)
        self._hover_quote_btn = q_btn
        hdr_row.addWidget(q_btn)
        hdr_row.addStretch(1)
        layout.addLayout(hdr_row)

        self._body = _SelectableLabel(content, self)
        self._body.setFont(theme.font("sans", 14))
        self._body.setStyleSheet(f"color: {theme.INK}; background: transparent;")
        self._wire_selectable_label(self._body)
        layout.addWidget(self._body)

        if attachments:
            grid = _ImageGrid(attachments, self)
            grid.image_clicked.connect(self.image_clicked)
            layout.addWidget(grid, 0, Qt.AlignmentFlag.AlignLeft)

        for item in struck or []:
            c = html.escape(str(item.get("content", "")))
            foot = QLabel(f"— 已划去旧记：<s>{c}</s>", self)
            foot.setFont(theme.font("hand", 12))
            foot.setTextFormat(Qt.TextFormat.RichText)
            foot.setWordWrap(True)
            foot.setStyleSheet(f"color: {theme.STRUCK_FOOTNOTE}; background: transparent;")
            layout.addWidget(foot)

        for item in completed or []:
            c = html.escape(str(item.get("content", "")))
            foot = QLabel(f"— 已销号：<s>{c}</s>", self)
            foot.setFont(theme.font("hand", 12))
            foot.setTextFormat(Qt.TextFormat.RichText)
            foot.setWordWrap(True)
            foot.setStyleSheet(f"color: {theme.STRUCK_FOOTNOTE}; background: transparent;")
            layout.addWidget(foot)

        if xml_fallback:
            warn = QLabel("（这次的手记没整理好，记录可能未更新）", self)
            warn.setFont(theme.font("sans", 12))
            warn.setWordWrap(True)
            warn.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
            layout.addWidget(warn)

        self._init_perspective_label(layout, light_bg=False)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(theme.qcolor(theme.LINE_BLUE), 2.0)
        p.setPen(pen)
        p.drawLine(QPointF(1.0, 5.0), QPointF(1.0, max(6.0, self.height() - 5.0)))


class _UserBubbleFrame(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(40, 30, 22, int(round(0.55 * 255))))
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.75), 1.0))
        p.drawRoundedRect(rect, 6.0, 6.0)


class UserMessage(MessageItem):
    """右对齐黄铜微框用户发言：上方先显示引用，再显示正文和图片。"""

    def __init__(
        self,
        *,
        content: str,
        quote: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        clean_content = content or ""
        atts = list(attachments or [])
        quote_fallback = clean_content or (f"[图片 ×{len(atts)}]" if atts else "")
        super().__init__(
            "user",
            sender_name="我",
            raw_content=quote_fallback,
            perspective_note=perspective_note,
            parent=parent,
        )
        self.quote_data = dict(quote) if (quote and str(quote.get("text") or "").strip()) else None
        self.attachments_data = atts

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(6)
        outer.addStretch(1)

        q_btn = _make_quote_ghost_btn(self, light_bg=False)
        q_btn.clicked.connect(self._emit_whole_quote)
        self._hover_quote_btn = q_btn
        outer.addWidget(q_btn, 0, Qt.AlignmentFlag.AlignBottom)

        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(4)

        # 1. 气泡上方先显示引用
        self._quote_banner: _QuoteBanner | None = None
        if self.quote_data is not None:
            self._quote_banner = _QuoteBanner(self.quote_data, align_right=True, parent=self)
            right_col.addWidget(self._quote_banner, 0, Qt.AlignmentFlag.AlignRight)

        # 2. 气泡内先正文，再图片
        self._bubble = _UserBubbleFrame(self)
        b_layout = QVBoxLayout(self._bubble)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(8)

        self._body: _SelectableLabel | None = None
        if clean_content.strip():
            self._body = _SelectableLabel(clean_content, self._bubble)
            self._body.setFont(theme.font("sans", 14))
            self._body.setStyleSheet(f"color: {theme.INK}; background: transparent;")
            self._wire_selectable_label(self._body)
            b_layout.addWidget(self._body)

        self._img_grid: _ImageGrid | None = None
        if atts:
            self._img_grid = _ImageGrid(atts, self._bubble)
            self._img_grid.image_clicked.connect(self.image_clicked)
            b_layout.addWidget(self._img_grid, 0, Qt.AlignmentFlag.AlignLeft)

        self._init_perspective_label(b_layout, light_bg=False)
        right_col.addWidget(self._bubble, 0, Qt.AlignmentFlag.AlignRight)
        outer.addLayout(right_col)

        # 允许在无正文的纯图气泡上右键引用
        self._bubble.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._bubble.customContextMenuRequested.connect(self._open_bubble_menu)

    def _open_bubble_menu(self, pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_make_context_menu_style())
        menu.setFont(theme.font("sans", 12))
        act_q = menu.addAction("引用此条消息")
        act_q.triggered.connect(self._emit_whole_quote)
        menu.exec(self._bubble.mapToGlobal(pos))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        max_w = max(220, int(self.width() * 0.78))
        natural_w = 0
        if self._body is not None:
            fm = QFontMetrics(self._body.font())
            lines = (self._body.text() or "").splitlines() or [""]
            natural_w = max(natural_w, max(fm.horizontalAdvance(line) for line in lines) + 34)
        if self._img_grid is not None:
            natural_w = max(natural_w, self._img_grid.preferred_width() + 30)
        if self._persp_label is not None and self._persp_label.isVisible():
            pfm = QFontMetrics(self._persp_label.font())
            natural_w = max(natural_w, pfm.horizontalAdvance(self._persp_label.text()) + 34)

        target_w = min(max_w, max(80, natural_w))
        self._bubble.setMinimumWidth(target_w)
        self._bubble.setMaximumWidth(max_w)
        if self._quote_banner is not None:
            q_target = min(max_w, max(80, self._quote_banner.natural_width()))
            self._quote_banner.setMinimumWidth(q_target)
            self._quote_banner.setMaximumWidth(max_w)


class AlarmCard(MessageItem):
    """暖羊皮纸绯红火漆「约期将至」卡，含 [此事已办] / [稍后再提] 按钮与引用能力。"""

    done_clicked = Signal(list, str)
    defer_clicked = Signal(list, str)

    def __init__(
        self,
        *,
        content: str,
        due_ts: float | None = None,
        ts: float | None = None,
        alarm_task_ids: list[str] | None = None,
        task_summary: str = "",
        already_done: bool = False,
        deferred: bool = False,
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "alarm",
            sender_name="约期将至",
            raw_content=content,
            perspective_note=perspective_note,
            parent=parent,
        )
        self.alarm_task_ids = list(alarm_task_ids or [])
        self._raw_content = content
        self._task_summary = task_summary or content
        self._done = False

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)

        self._card = _ParchmentCardFrame(self)
        c_layout = QVBoxLayout(self._card)
        c_layout.setContentsMargins(18, 14, 18, 12)
        c_layout.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 34, 0)
        hdr_row.setSpacing(6)

        display_hhmm = _fmt_hhmm(due_ts or ts)
        header = QLabel(f"约期将至 · {display_hhmm}", self._card)
        header.setFont(theme.font("serif", 13))
        header.setStyleSheet("color: #6B2A26; background: transparent;")
        hdr_row.addWidget(header)

        q_btn = _make_quote_ghost_btn(self._card, light_bg=True)
        q_btn.clicked.connect(self._emit_whole_quote)
        self._hover_quote_btn = q_btn
        hdr_row.addWidget(q_btn)
        hdr_row.addStretch(1)
        c_layout.addLayout(hdr_row)

        self._body = _SelectableLabel(content, self._card)
        self._body.setFont(theme.font("sans", 14))
        self._body.setStyleSheet(f"color: {theme.PARCHMENT_TEXT}; background: transparent;")
        self._body.setContentsMargins(0, 0, 28, 0)
        self._wire_selectable_label(self._body)
        c_layout.addWidget(self._body)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self._btn_done = QPushButton("此事已办", self._card)
        self._btn_defer = QPushButton("稍后再提", self._card)
        for btn, is_primary in ((self._btn_done, True), (self._btn_defer, False)):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFont(theme.font("sans", 12))
            border_c = "rgba(168, 50, 45, 0.55)" if is_primary else "rgba(138, 112, 82, 0.55)"
            bg_c = "rgba(236, 224, 200, 0.85)" if is_primary else "rgba(232, 220, 198, 0.55)"
            btn.setStyleSheet(
                f"""
                QPushButton {{
                    color: {theme.PARCHMENT_TEXT};
                    background-color: {bg_c};
                    border: 1px solid {border_c};
                    border-radius: 4px;
                    padding: 4px 12px;
                }}
                QPushButton:hover {{
                    background-color: rgba(212, 181, 122, 0.40);
                }}
                """
            )

        self._btn_done.clicked.connect(self._on_done_click)
        self._btn_defer.clicked.connect(self._on_defer_click)
        btn_row.addWidget(self._btn_done)
        btn_row.addWidget(self._btn_defer)
        c_layout.addLayout(btn_row)

        self._footnote = QLabel("", self._card)
        self._footnote.setFont(theme.font("hand", 12))
        self._footnote.setWordWrap(True)
        self._footnote.setStyleSheet("color: #7A4E3E; background: transparent;")
        self._footnote.setVisible(False)
        c_layout.addWidget(self._footnote)

        self._init_perspective_label(c_layout, light_bg=True)

        outer.addWidget(self._card)

        if already_done:
            self.mark_done()
        elif deferred:
            self._set_deferred_ui()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._card.setMaximumWidth(max(300, int(self.width() * 0.86)))

    def _on_done_click(self) -> None:
        self._btn_done.hide()
        self._btn_defer.hide()
        self._footnote.setFont(theme.font("sans", 12))
        self._footnote.setText("已转告薇尔莉特")
        self._footnote.setVisible(True)
        self.done_clicked.emit(self.alarm_task_ids, self._task_summary)

    def _on_defer_click(self) -> None:
        self._set_deferred_ui()
        self.defer_clicked.emit(self.alarm_task_ids, self._task_summary)

    def _set_deferred_ui(self) -> None:
        self._btn_done.hide()
        self._btn_defer.hide()
        self._footnote.setFont(theme.font("sans", 12))
        self._footnote.setStyleSheet("color: #7A6555; background: transparent;")
        self._footnote.setText("已记下，稍后再提")
        self._footnote.setVisible(True)

    def mark_done(self) -> None:
        self._done = True
        self._btn_done.hide()
        self._btn_defer.hide()
        f = self._body.font()
        f.setStrikeOut(True)
        self._body.setFont(f)
        self._body.setStyleSheet("color: #7B6756; background: transparent;")
        self._footnote.setFont(theme.font("hand", 12))
        self._footnote.setStyleSheet("color: #7A4E3E; background: transparent;")
        self._footnote.setText("— 已销号")
        self._footnote.setVisible(True)


class _ParchmentCardFrame(QFrame):
    """羊皮纸渐变底 + 双线绯红边框 + 右上角绯红火漆印。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, theme.qcolor(theme.PARCHMENT))
        grad.setColorAt(1.0, theme.qcolor(theme.PARCHMENT_EDGE))

        p.setBrush(grad)
        p.setPen(QPen(theme.qcolor(theme.CRIMSON), 1.5))
        p.drawRoundedRect(rect, 4.0, 4.0)

        inner_rect = rect.adjusted(3.0, 3.0, -3.0, -3.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(theme.qcolor(theme.CRIMSON, 0.35), 1.0))
        p.drawRoundedRect(inner_rect, 2.5, 2.5)

        # 右上角绯红火漆印（直径 26px，10 瓣花边）
        cx = rect.right() - 22.0
        cy = rect.top() + 21.0
        radius = 13.0
        seal_path = QPainterPath()
        steps = 80
        for i in range(steps + 1):
            ang = (2.0 * math.pi * i) / steps
            r = radius * (0.93 + 0.07 * math.cos(10.0 * ang))
            pt = QPointF(cx + r * math.cos(ang), cy + r * math.sin(ang))
            if i == 0:
                seal_path.moveTo(pt)
            else:
                seal_path.lineTo(pt)
        seal_path.closeSubpath()

        seal_grad = QRadialGradient(cx - 2.5, cy - 2.5, radius * 1.15)
        seal_grad.setColorAt(0.0, QColor("#C6433D"))
        seal_grad.setColorAt(0.6, theme.qcolor(theme.CRIMSON))
        seal_grad.setColorAt(1.0, theme.qcolor(theme.SEAL_DARK))

        p.setPen(QPen(theme.qcolor(theme.SEAL_DARK, 0.85), 1.0))
        p.setBrush(seal_grad)
        p.drawPath(seal_path)

        # 内压凹环与浅纹
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(244, 234, 218, 105), 0.9))
        p.drawEllipse(QPointF(cx, cy), 8.2, 8.2)
        p.drawLine(QPointF(cx, cy - 4.0), QPointF(cx, cy + 4.0))
        p.drawLine(QPointF(cx - 4.0, cy), QPointF(cx + 4.0, cy))


class _RecallFrame(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(theme.qcolor(theme.RECALL_BG_RGBA))
        p.setPen(QPen(theme.qcolor(theme.RECALL_BORDER_RGBA), 1.0))
        p.drawRoundedRect(rect, 8.0, 8.0)


class RecallCard(MessageItem):
    """半透明紫银边「忽而记起」卡。"""

    def __init__(
        self,
        *,
        content: str,
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "recall",
            sender_name="忽而记起",
            raw_content=content,
            perspective_note=perspective_note,
            parent=parent,
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)

        self._card = _RecallFrame(self)
        c_layout = QVBoxLayout(self._card)
        c_layout.setContentsMargins(16, 12, 16, 12)
        c_layout.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(8)

        header = QLabel("✿ 忽而记起", self._card)
        header.setFont(theme.font("serif", 13))
        header.setStyleSheet(f"color: {theme.VIOLET_TITLE}; background: transparent;")
        hdr_row.addWidget(header)

        q_btn = _make_quote_ghost_btn(self._card, light_bg=False)
        q_btn.clicked.connect(self._emit_whole_quote)
        self._hover_quote_btn = q_btn
        hdr_row.addWidget(q_btn)
        hdr_row.addStretch(1)
        c_layout.addLayout(hdr_row)

        self._body = _SelectableLabel(content, self._card)
        self._body.setFont(theme.font("sans", 14))
        self._body.setStyleSheet(f"color: {theme.VIOLET_TEXT}; background: transparent;")
        self._wire_selectable_label(self._body)
        c_layout.addWidget(self._body)

        self._init_perspective_label(c_layout, light_bg=False)
        outer.addWidget(self._card)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._card.setMaximumWidth(max(300, int(self.width() * 0.86)))


class NoteLine(MessageItem):
    """系统轻提示行（居中 12px 灰字）。"""

    def __init__(
        self,
        *,
        content: str,
        perspective_note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("note", perspective_note=perspective_note, parent=parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(2)

        lbl = QLabel(content, self)
        lbl.setFont(theme.font("sans", 12))
        lbl.setWordWrap(True)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        layout.addWidget(lbl)
        self._init_perspective_label(layout, light_bg=False)


def create_message(state: str, **data: Any) -> MessageItem:
    """四态消息组件工厂。"""
    if state == "reply":
        return ReplyMessage(
            content=str(data.get("content", "")),
            ts=data.get("ts"),
            struck=data.get("struck"),
            completed=data.get("completed"),
            xml_fallback=bool(data.get("xml_fallback", False)),
            quote=data.get("quote"),
            attachments=data.get("attachments"),
            perspective_note=str(data.get("perspective_note", "")),
            parent=data.get("parent"),
        )
    if state == "user":
        return UserMessage(
            content=str(data.get("content", "")),
            quote=data.get("quote"),
            attachments=data.get("attachments"),
            perspective_note=str(data.get("perspective_note", "")),
            parent=data.get("parent"),
        )
    if state == "alarm":
        return AlarmCard(
            content=str(data.get("content", "")),
            due_ts=data.get("due_ts"),
            ts=data.get("ts"),
            alarm_task_ids=data.get("alarm_task_ids"),
            task_summary=str(data.get("task_summary", "")),
            already_done=bool(data.get("already_done", False)),
            deferred=bool(data.get("deferred", False)),
            perspective_note=str(data.get("perspective_note", "")),
            parent=data.get("parent"),
        )
    if state == "recall":
        return RecallCard(
            content=str(data.get("content", "")),
            perspective_note=str(data.get("perspective_note", "")),
            parent=data.get("parent"),
        )
    return NoteLine(
        content=str(data.get("content", "")),
        perspective_note=str(data.get("perspective_note", "")),
        parent=data.get("parent"),
    )
