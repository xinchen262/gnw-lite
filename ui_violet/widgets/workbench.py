"""右下角「案头三笺」水平工作台：全 QPainter 自绘暗胡桃框 + 黄铜角花 + 3 等宽槽位。"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QToolTip, QWidget

from ui_violet import theme

_CN_SLOT_NUM = ("一", "二", "三")


class Workbench(QWidget):
    """「案头三笺」水平三槽工作台。"""

    slot_clicked = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._slots: list[dict[str, Any]] = []
        self._perspective = False
        self._scorer_mode = "lexical"
        self._slot_rects: list[QRectF] = []
        self._hover_idx: int = -1
        self.setFixedHeight(theme.WORKBENCH_H)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)

    def set_slots(self, slots: list[dict[str, Any]], *, scorer_mode: str | None = None) -> None:
        self._slots = list(slots[:3])
        if scorer_mode is not None:
            self._scorer_mode = scorer_mode
        self.update()

    def set_perspective(self, enabled: bool) -> None:
        self._perspective = bool(enabled)
        self.update()

    def visible_texts(self) -> list[str]:
        """返回当前界面上所有可见文字（供无工程黑话回归测试核验）。"""
        texts = ["案头三笺"]
        for i in range(3):
            if i < len(self._slots):
                s = self._slots[i]
                is_pinned = s.get("source") == "pinned"
                texts.append(f"笺{_CN_SLOT_NUM[i]} · 常记" if is_pinned else f"笺{_CN_SLOT_NUM[i]}")
                texts.append(str(s.get("content", "")))
                if self._perspective:
                    texts.append(self._perspective_line(s))
            else:
                texts.append(f"笺{_CN_SLOT_NUM[i]} · 静默")
        return texts

    def _perspective_line(self, slot: dict[str, Any]) -> str:
        imp = slot.get("importance")
        imp_str = f"{float(imp):.2f}" if imp is not None else "—"
        if slot.get("source") == "pinned":
            return f"案头常记 · I {imp_str}"
        metric = "lex" if self._scorer_mode == "lexical" else "cos"
        rel = slot.get("rel")
        score = slot.get("score")
        rel_str = f"{float(rel):.3f}" if rel is not None else "—"
        score_str = f"{float(score):.3f}" if score is not None else "—"
        return f"{metric} {rel_str} · I {imp_str} · {score_str}"

    def _compute_slot_rects(self) -> list[QRectF]:
        pad_x = 14.0
        top_y = 32.0
        bot_pad = 12.0
        gap = 12.0
        avail_w = max(60.0, self.width() - 2.0 * pad_x - 2.0 * gap)
        slot_w = avail_w / 3.0
        slot_h = max(40.0, self.height() - top_y - bot_pad)
        return [
            QRectF(pad_x + i * (slot_w + gap), top_y, slot_w, slot_h)
            for i in range(3)
        ]

    def _hit_slot(self, pos: QPointF) -> int:
        for idx, rect in enumerate(self._compute_slot_rects()):
            if rect.contains(pos) and idx < len(self._slots):
                return idx
        return -1

    def mouseMoveEvent(self, event) -> None:
        idx = self._hit_slot(event.position())
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if idx >= 0 else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_slot(event.position())
            if idx >= 0:
                self.slot_clicked.emit(dict(self._slots[idx]))
                event.accept()
                return
        super().mousePressEvent(event)

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            pos = QPointF(e.pos())
            idx = self._hit_slot(pos)
            if idx >= 0:
                s = self._slots[idx]
                tip = str(s.get("content", ""))
                if s.get("due_at"):
                    due_s = datetime.fromtimestamp(float(s["due_at"])).strftime("%m-%d %H:%M")
                    tip = f"{tip}\n到期：{due_s}"
                if s.get("source") == "pinned":
                    tip = f"【案头常记】\n{tip}\n（点击展开手记簿）"
                QToolTip.showText(e.globalPos(), tip, self)
                return True
            QToolTip.hideText()
        return super().event(e)

    def _draw_flourishes(self, p: QPainter, rect: QRectF) -> None:
        pen = QPen(theme.qcolor(theme.BRASS_LIGHT, 0.72), 1.1)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        corners = [
            (rect.left() + 6, rect.top() + 6, 1, 1),
            (rect.right() - 6, rect.top() + 6, -1, 1),
            (rect.left() + 6, rect.bottom() - 6, 1, -1),
            (rect.right() - 6, rect.bottom() - 6, -1, -1),
        ]
        for cx, cy, sx, sy in corners:
            path = QPainterPath()
            path.moveTo(cx, cy + 12 * sy)
            path.cubicTo(
                cx,
                cy + 2 * sy,
                cx + 2 * sx,
                cy,
                cx + 14 * sx,
                cy,
            )
            p.drawPath(path)

            curl = QPainterPath()
            curl.moveTo(cx + 4 * sx, cy + 4 * sy)
            curl.cubicTo(
                cx + 8 * sx,
                cy + 4 * sy,
                cx + 9 * sx,
                cy + 9 * sy,
                cx + 5 * sx,
                cy + 9 * sy,
            )
            p.drawPath(curl)

    def _elide_two_lines(self, text: str, fm: QFontMetrics, max_w: float) -> tuple[str, str]:
        """手工拆成最多两行，超出部分末尾省略。"""
        clean = " ".join(text.split())
        if not clean:
            return "", ""
        w = int(max(32, max_w))
        if fm.horizontalAdvance(clean) <= w:
            return clean, ""

        # 第一行按像素宽度切分
        cut = len(clean)
        while cut > 1 and fm.horizontalAdvance(clean[:cut]) > w:
            cut -= 1
        line1 = clean[:cut]
        rest = clean[cut:].lstrip()
        if not rest:
            return line1, ""
        line2 = fm.elidedText(rest, Qt.TextElideMode.ElideRight, w)
        return line1, line2

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(theme.qcolor(theme.WORKBENCH_BG_RGBA))
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.80), 1.0))
        p.drawRoundedRect(rect, 6.0, 6.0)

        inner = rect.adjusted(4.0, 4.0, -4.0, -4.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.35), 1.0))
        p.drawRoundedRect(inner, 4.0, 4.0)

        self._draw_flourishes(p, rect)

        # 顶边居中标题「案头三笺」与两侧短横线
        title = "案头三笺"
        title_font = theme.font("serif", 13)
        p.setFont(title_font)
        fm_title = QFontMetrics(title_font)
        tw = fm_title.horizontalAdvance(title)
        cx = rect.center().x()
        title_rect = QRectF(cx - tw / 2.0 - 8.0, 6.0, tw + 16.0, 22.0)

        line_y = 17.0
        rule_w = min(66.0, max(24.0, (rect.width() - tw) * 0.16))
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.55), 1.0))
        p.drawLine(QPointF(title_rect.left() - rule_w, line_y), QPointF(title_rect.left() - 4.0, line_y))
        p.drawLine(QPointF(title_rect.right() + 4.0, line_y), QPointF(title_rect.right() + rule_w, line_y))

        p.setPen(theme.qcolor(theme.WORKBENCH_TITLE))
        p.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, title)

        # 三个等宽槽位
        self._slot_rects = self._compute_slot_rects()
        for idx, sr in enumerate(self._slot_rects):
            if idx < len(self._slots):
                self._paint_active_slot(p, sr, idx, self._slots[idx])
            else:
                self._paint_silent_slot(p, sr, idx)

    def _paint_active_slot(self, p: QPainter, sr: QRectF, idx: int, slot: dict[str, Any]) -> None:
        is_pinned = slot.get("source") == "pinned"
        hovered = idx == self._hover_idx

        grad = QLinearGradient(sr.topLeft(), sr.bottomLeft())
        if is_pinned:
            # 案头常记：温润低饱和纸笺，与本轮唤醒的高亮宣纸形成层次区分
            grad.setColorAt(0.0, QColor(232, 219, 198, 228 if hovered else 210))
            grad.setColorAt(1.0, QColor(214, 198, 174, 228 if hovered else 210))
            border_c = theme.qcolor(theme.BRASS_LIGHT if hovered else theme.BRASS, 0.85)
        else:
            grad.setColorAt(0.0, theme.qcolor(theme.PAPER))
            grad.setColorAt(1.0, QColor("#E4D5BC"))
            border_c = theme.qcolor(theme.BRASS_LIGHT if hovered else theme.PAPER_BORDER)

        p.setBrush(grad)
        p.setPen(QPen(border_c, 1.2 if hovered else 1.0))
        p.drawRoundedRect(sr, 4.0, 4.0)

        # 顶部小胶囊「笺一」或「笺一 · 常记」
        tag_text = f"笺{_CN_SLOT_NUM[idx]} · 常记" if is_pinned else f"笺{_CN_SLOT_NUM[idx]}"
        tag_font = theme.font("serif", 11)
        p.setFont(tag_font)
        fm_tag = QFontMetrics(tag_font)
        tag_w = max(42.0, fm_tag.horizontalAdvance(tag_text) + 16.0)
        tag_h = 17.0
        tag_rect = QRectF(sr.center().x() - tag_w / 2.0, sr.top() + 7.0, tag_w, tag_h)
        p.setBrush(QColor(214, 196, 166, 220) if is_pinned else theme.qcolor(theme.TAG_BG))
        p.setPen(QPen(theme.qcolor(theme.PAPER_BORDER, 0.8), 0.8))
        p.drawRoundedRect(tag_rect, 3.0, 3.0)
        p.setPen(theme.qcolor(theme.PARCHMENT_TEXT))
        p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_text)

        # 正文（最多 2 行居中）
        body_font = theme.font("sans", 13)
        p.setFont(body_font)
        fm = QFontMetrics(body_font)
        l1, l2 = self._elide_two_lines(str(slot.get("content", "")), fm, sr.width() - 18.0)

        bottom_reserve = 18.0 if self._perspective else 6.0
        body_top = tag_rect.bottom() + 4.0
        body_h = max(18.0, sr.bottom() - bottom_reserve - body_top)
        body_rect = QRectF(sr.left() + 8.0, body_top, sr.width() - 16.0, body_h)
        p.setPen(theme.qcolor(theme.PARCHMENT_TEXT))
        text_to_draw = f"{l1}\n{l2}" if l2 else l1
        p.drawText(body_rect, Qt.AlignmentFlag.AlignCenter, text_to_draw)

        if self._perspective:
            p_font = theme.font("mono", 11)
            p.setFont(p_font)
            p.setPen(QColor("#6E5945"))
            persp_rect = QRectF(sr.left() + 6.0, sr.bottom() - 17.0, sr.width() - 12.0, 15.0)
            p.drawText(persp_rect, Qt.AlignmentFlag.AlignCenter, self._perspective_line(slot))

    def _paint_silent_slot(self, p: QPainter, sr: QRectF, idx: int) -> None:
        pen = QPen(QColor(200, 180, 150, int(round(0.45 * 255))), 1.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(QColor(26, 20, 17, 65))
        p.drawRoundedRect(sr, 4.0, 4.0)

        p.setFont(theme.font("serif", 13))
        p.setPen(theme.qcolor(theme.SILENT_TEXT))
        p.drawText(sr, Qt.AlignmentFlag.AlignCenter, f"笺{_CN_SLOT_NUM[idx]} · 静默")
