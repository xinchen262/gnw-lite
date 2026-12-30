"""左下角输入槽：支持 Enter 寄出、Ctrl+V 贴图、拖拽图片、顶部统一引用与图片缩略条。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QMimeData, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFontMetrics,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui_violet import theme
from ui_violet.media_store import (
    MAX_ATTACHMENTS_PER_MESSAGE,
    import_image_file,
    is_image_path,
    save_qimage,
)


def _extract_image_urls(mime: QMimeData | None) -> list[str]:
    if mime is None or not mime.hasUrls():
        return []
    out: list[str] = []
    for url in mime.urls():
        if url.isLocalFile():
            local = url.toLocalFile()
            if is_image_path(local):
                out.append(local)
    return out


def _extract_qimage(mime: QMimeData | None) -> QImage | None:
    if mime is None or not mime.hasImage():
        return None
    data = mime.imageData()
    if isinstance(data, QImage) and not data.isNull():
        return data
    if isinstance(data, QPixmap) and not data.isNull():
        return data.toImage()
    return None


def _crop_square_pixmap(abs_path: str, size: int) -> QPixmap:
    pix = QPixmap(abs_path)
    if pix.isNull():
        return QPixmap()
    scaled = pix.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    x = max(0, (scaled.width() - size) // 2)
    y = max(0, (scaled.height() - size) // 2)
    return scaled.copy(x, y, size, size)


class _ThumbTile(QWidget):
    """输入框上方缩略条中的单张圆角图片预览块（56x56 + 右上角删除按钮）。"""

    removed = Signal(int)
    clicked = Signal(str)

    def __init__(self, index: int, att: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._index = index
        self._abs_path = str(att.get("abs_path") or "")
        self._pix = _crop_square_pixmap(self._abs_path, 56)
        self.setFixedSize(56, 56)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        name = str(att.get("name") or "图片")
        w, h = att.get("width") or 0, att.get("height") or 0
        dim = f" ({w}×{h})" if w and h else ""
        self.setToolTip(f"{name}{dim}\n点击查看大图")

        self._del_btn = QPushButton("×", self)
        self._del_btn.setFixedSize(18, 18)
        self._del_btn.move(36, 2)
        self._del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._del_btn.setToolTip("移除图片")
        self._del_btn.setFont(theme.font("sans", 11, bold=True))
        self._del_btn.setStyleSheet(
            """
            QPushButton {
                background-color: rgba(20, 15, 12, 200);
                color: #EDE3D3;
                border: 1px solid rgba(168, 135, 82, 0.65);
                border-radius: 9px;
                padding: 0px;
            }
            QPushButton:hover {
                background-color: rgba(168, 50, 45, 225);
                border-color: #E6B59C;
            }
            """
        )
        self._del_btn.clicked.connect(lambda: self.removed.emit(self._index))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._abs_path:
            self.clicked.emit(self._abs_path)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 5.0, 5.0)
        p.save()
        p.setClipPath(path)
        if not self._pix.isNull():
            p.drawPixmap(0, 0, self._pix)
        else:
            p.fillRect(rect, QColor(42, 32, 24))
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(theme.qcolor(theme.BRASS, 0.72), 1.0))
        p.drawRoundedRect(rect, 5.0, 5.0)


class _QuotePreviewBar(QFrame):
    """输入框上方引用缩略提示条（可看可删）。"""

    cleared = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = ""
        self._sender = ""
        self.setFixedHeight(30)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 3, 6, 3)
        row.setSpacing(6)

        self._label = QLabel("", self)
        self._label.setFont(theme.font("sans", 12))
        self._label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._label.setStyleSheet(f"color: {theme.INK_DIM}; background: transparent;")
        row.addWidget(self._label, 1)

        self._close_btn = QPushButton("×", self)
        self._close_btn.setFixedSize(20, 20)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setToolTip("取消引用")
        self._close_btn.setFont(theme.font("sans", 12))
        self._close_btn.setStyleSheet(
            f"""
            QPushButton {{
                color: {theme.MUTED};
                background: transparent;
                border: none;
                border-radius: 10px;
            }}
            QPushButton:hover {{
                color: {theme.INK};
                background: rgba(168, 135, 82, 0.25);
            }}
            """
        )
        self._close_btn.clicked.connect(self.cleared)
        row.addWidget(self._close_btn)

    def set_quote(self, quote: dict[str, Any] | None) -> None:
        if not quote or not str(quote.get("text") or "").strip():
            self._sender = ""
            self._full_text = ""
            self.hide()
            return
        self._sender = str(quote.get("sender") or "对方")
        self._full_text = " ".join(str(quote.get("text")).split())
        self.setToolTip(f"引用 {self._sender}：\n{quote.get('text')}")
        self.show()
        self._refresh_elided()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_elided()

    def _refresh_elided(self) -> None:
        if not self._full_text:
            return
        prefix = f"回复 {self._sender}："
        fm = QFontMetrics(self._label.font())
        avail = max(80, self.width() - 48)
        self._label.setText(fm.elidedText(prefix + self._full_text, Qt.TextElideMode.ElideRight, avail))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(52, 39, 29, 178))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(rect, 4.0, 4.0)
        # 左侧黄铜引线
        p.setBrush(theme.qcolor(theme.BRASS_LIGHT, 0.90))
        p.drawRoundedRect(QRectF(1.0, 3.0, 2.5, max(4.0, rect.height() - 6.0)), 1.0, 1.0)


class _StudyEdit(QPlainTextEdit):
    """拦截 Enter、IME 组字态、Ctrl+V 图片粘贴与拖拽图片文件的透明输入框。"""

    enter_pressed = Signal()
    escape_pressed = Signal()
    image_pasted = Signal(object)       # QImage
    image_files_dropped = Signal(list)  # list[str]
    drag_state_changed = Signal(bool)
    non_image_dropped = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._preedit = False
        self._default_placeholder = "向薇尔莉特口述或交代事项…（支持粘贴或拖入图片）"
        self.setAcceptDrops(True)
        self.setFont(theme.font("sans", 14))
        self.setPlaceholderText(self._default_placeholder)
        self.setToolTip("Enter 寄出 · Shift+Enter 换行 · Ctrl+V 粘贴图片 · 拖入图片文件")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(2.0)
        self.setStyleSheet(
            f"""
            QPlainTextEdit {{
                background: transparent;
                color: {theme.INK};
                selection-background-color: rgba(168, 135, 82, 0.42);
            }}
            """
        )

    def inputMethodEvent(self, event) -> None:
        self._preedit = bool(event.preeditString())
        self.setPlaceholderText("" if self._preedit else self._default_placeholder)
        super().inputMethodEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._preedit:
            self._preedit = False
        if self.placeholderText() != self._default_placeholder:
            self.setPlaceholderText(self._default_placeholder)
        super().focusOutEvent(event)

    def canInsertFromMimeData(self, source: QMimeData) -> bool:
        if source.hasImage() or _extract_image_urls(source):
            return True
        return super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source: QMimeData) -> None:
        urls = _extract_image_urls(source)
        if urls:
            self.image_files_dropped.emit(urls)
            return
        img = _extract_qimage(source)
        if img is not None:
            self.image_pasted.emit(img)
            return
        if source.hasText():
            self.insertPlainText(source.text())
            return
        super().insertFromMimeData(source)

    def _try_paste_from_clipboard(self) -> bool:
        cb = QApplication.clipboard()
        if cb is None:
            return False
        mime = cb.mimeData()
        if mime is None:
            return False
        urls = _extract_image_urls(mime)
        if urls:
            self.image_files_dropped.emit(urls)
            return True
        img = _extract_qimage(mime)
        if img is not None:
            self.image_pasted.emit(img)
            return True
        return False

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Paste):
            if self._try_paste_from_clipboard():
                event.accept()
                return
        if event.key() == Qt.Key.Key_Escape:
            self.escape_pressed.emit()
            event.ignore()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._preedit:
                super().keyPressEvent(event)
                return
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
                return
            self.enter_pressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if _extract_image_urls(mime) or (mime is not None and mime.hasImage()):
            self.drag_state_changed.emit(True)
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        mime = event.mimeData()
        if _extract_image_urls(mime) or (mime is not None and mime.hasImage()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.drag_state_changed.emit(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.drag_state_changed.emit(False)
        mime = event.mimeData()
        urls = _extract_image_urls(mime)
        if urls:
            self.image_files_dropped.emit(urls)
            event.acceptProposedAction()
            return
        img = _extract_qimage(mime)
        if img is not None:
            self.image_pasted.emit(img)
            event.acceptProposedAction()
            return
        if mime is not None and mime.hasUrls():
            self.non_image_dropped.emit()
            event.accept()
            return
        super().dropEvent(event)


class InputBar(QFrame):
    """左下角输入槽：含顶部统一缩略条（引用提示 + 图片预览）与底部输入行。"""

    submitted = Signal(str)
    message_submitted = Signal(str, object, list)  # text, quote | None, attachments
    height_changed = Signal()
    image_preview_requested = Signal(str)
    notice_requested = Signal(str)

    def __init__(self, db_path: Path | str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._db_path = Path(db_path) if db_path else Path("data/live_v153.db")
        self._sending = False
        self._drag_active = False
        self._quote: dict[str, Any] | None = None
        self._attachments: list[dict[str, Any]] = []
        self._last_pref_h = theme.INPUT_MIN_H

        self.setAcceptDrops(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 6, 10, 6)
        root.setSpacing(6)

        # ---- 上方统一缩略条（同时容纳引用提示与图片预览）----
        self.tray = QWidget(self)
        self.tray.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.tray.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        tray_layout = QVBoxLayout(self.tray)
        tray_layout.setContentsMargins(0, 2, 0, 4)
        tray_layout.setSpacing(6)

        self.quote_bar = _QuotePreviewBar(self.tray)
        self.quote_bar.cleared.connect(self.clear_quote)
        self.quote_bar.hide()
        tray_layout.addWidget(self.quote_bar)

        self.img_strip = QWidget(self.tray)
        self.img_strip.setFixedHeight(56)
        self.img_strip.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._img_layout = QHBoxLayout(self.img_strip)
        self._img_layout.setContentsMargins(0, 0, 0, 0)
        self._img_layout.setSpacing(8)
        self._img_layout.addStretch(1)
        self.img_strip.hide()
        tray_layout.addWidget(self.img_strip)

        self._tray_divider = QFrame(self.tray)
        self._tray_divider.setFixedHeight(1)
        self._tray_divider.setStyleSheet("background-color: rgba(168, 135, 82, 0.25); border: none;")
        tray_layout.addWidget(self._tray_divider)

        self.tray.hide()
        root.addWidget(self.tray)

        # ---- 下方输入行 ----
        input_row = QHBoxLayout()
        input_row.setContentsMargins(2, 0, 0, 0)
        input_row.setSpacing(10)

        self.edit = _StudyEdit(self)
        self.edit.enter_pressed.connect(self._try_submit)
        self.edit.escape_pressed.connect(self._on_escape_in_edit)
        self.edit.textChanged.connect(self._notify_height)
        self.edit.image_pasted.connect(self.add_qimage)
        self.edit.image_files_dropped.connect(self.add_image_files)
        self.edit.drag_state_changed.connect(self._set_drag_active)
        self.edit.non_image_dropped.connect(
            lambda: self.notice_requested.emit("仅支持拖入常见图片文件（PNG / JPG / WebP / GIF / BMP）")
        )

        self.send_btn = QPushButton("寄出", self)
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.setFont(theme.font("sans", 13))
        self.send_btn.setFixedSize(64, 30)
        self.send_btn.clicked.connect(self._try_submit)
        self._apply_btn_style(False)

        input_row.addWidget(self.edit, 1)
        input_row.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        root.addLayout(input_row)

    def set_db_path(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    # ---------- 拖拽事件（容器兜底） ----------
    def _set_drag_active(self, active: bool) -> None:
        if self._drag_active != active:
            self._drag_active = active
            self.update()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if _extract_image_urls(mime) or (mime is not None and mime.hasImage()):
            self._set_drag_active(True)
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        mime = event.mimeData()
        if _extract_image_urls(mime) or (mime is not None and mime.hasImage()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        mime = event.mimeData()
        urls = _extract_image_urls(mime)
        if urls:
            self.add_image_files(urls)
            event.acceptProposedAction()
            return
        img = _extract_qimage(mime)
        if img is not None:
            self.add_qimage(img)
            event.acceptProposedAction()
            return
        if mime is not None and mime.hasUrls():
            self.notice_requested.emit("仅支持拖入常见图片文件（PNG / JPG / WebP / GIF / BMP）")
            event.accept()
            return
        super().dropEvent(event)

    # ---------- 引用与图片附件管理 ----------
    def set_quote(self, quote: dict[str, Any] | None) -> None:
        if quote and str(quote.get("text") or "").strip():
            self._quote = {
                "sender": str(quote.get("sender") or "对方"),
                "text": str(quote.get("text")).strip(),
                "mode": str(quote.get("mode") or "message"),
            }
        else:
            self._quote = None
        self.quote_bar.set_quote(self._quote)
        self._sync_tray()
        if self._quote is not None:
            self.edit.setFocus()

    def clear_quote(self) -> None:
        if self._quote is not None:
            self._quote = None
            self.quote_bar.set_quote(None)
            self._sync_tray()

    @property
    def current_quote(self) -> dict[str, Any] | None:
        return dict(self._quote) if self._quote else None

    @property
    def pending_attachments(self) -> list[dict[str, Any]]:
        return [dict(a) for a in self._attachments]

    def add_qimage(self, image: QImage) -> bool:
        if len(self._attachments) >= MAX_ATTACHMENTS_PER_MESSAGE:
            self.notice_requested.emit(f"单条消息最多附带 {MAX_ATTACHMENTS_PER_MESSAGE} 张图片")
            return False
        saved = save_qimage(self._db_path, image)
        if saved is None:
            self.notice_requested.emit("剪贴板图片保存失败")
            return False
        self._attachments.append(saved)
        self._rebuild_img_strip()
        self._sync_tray()
        return True

    def add_image_files(self, paths: list[str]) -> int:
        added = 0
        for p in paths:
            if len(self._attachments) >= MAX_ATTACHMENTS_PER_MESSAGE:
                self.notice_requested.emit(f"单条消息最多附带 {MAX_ATTACHMENTS_PER_MESSAGE} 张图片")
                break
            saved = import_image_file(self._db_path, p)
            if saved is not None:
                self._attachments.append(saved)
                added += 1
        if added > 0:
            self._rebuild_img_strip()
            self._sync_tray()
        elif paths:
            self.notice_requested.emit("未能读取所选图片文件")
        return added

    def remove_attachment(self, index: int) -> None:
        if 0 <= index < len(self._attachments):
            self._attachments.pop(index)
            self._rebuild_img_strip()
            self._sync_tray()

    def clear_attachments(self) -> None:
        if self._attachments:
            self._attachments.clear()
            self._rebuild_img_strip()
            self._sync_tray()

    def _rebuild_img_strip(self) -> None:
        while self._img_layout.count() > 1:
            item = self._img_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for idx, att in enumerate(self._attachments):
            tile = _ThumbTile(idx, att, self.img_strip)
            tile.removed.connect(self.remove_attachment)
            tile.clicked.connect(self.image_preview_requested)
            self._img_layout.insertWidget(idx, tile)
        self.img_strip.setVisible(bool(self._attachments))

    def _sync_tray(self) -> None:
        has_any = (self._quote is not None) or bool(self._attachments)
        self.tray.setVisible(has_any)
        self._notify_height()

    def _on_escape_in_edit(self) -> None:
        if self._quote is not None and not self.edit.toPlainText().strip():
            self.clear_quote()

    # ---------- 样式与高度 ----------
    def _apply_btn_style(self, sending: bool) -> None:
        if sending:
            self.send_btn.setStyleSheet(
                """
                QPushButton {
                    background-color: rgba(31, 58, 95, 0.45);
                    color: #9DA9B8;
                    border: none;
                    border-radius: 4px;
                }
                """
            )
        else:
            self.send_btn.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: {theme.PRUSSIAN};
                    color: #E9E2D2;
                    border: none;
                    border-radius: 4px;
                }}
                QPushButton:hover {{
                    background-color: {theme.PRUSSIAN_HOVER};
                }}
                """
            )

    def _notify_height(self) -> None:
        h = self.preferred_height()
        if h != self._last_pref_h:
            self._last_pref_h = h
            self.height_changed.emit()

    def preferred_height(self) -> int:
        doc = self.edit.document()
        vis_lines = max(1, min(theme.MAX_INPUT_LINES, int(round(doc.size().height()))))
        line_h = QFontMetrics(self.edit.font()).lineSpacing()
        base_h = max(theme.INPUT_MIN_H, vis_lines * line_h + 20)

        tray_h = 0
        if self._quote is not None or self._attachments:
            # tray 上下边距(6) + 分隔线(1) + 内部与根布局 spacing(18)
            tray_h += 25
            if self._quote is not None:
                tray_h += 30
            if self._attachments:
                tray_h += 56
            if self._quote is not None and self._attachments:
                tray_h += 6
        return base_h + tray_h

    def set_sending(self, sending: bool) -> None:
        self._sending = bool(sending)
        self.send_btn.setEnabled(not self._sending)
        self.send_btn.setText("寄送中…" if self._sending else "寄出")
        self._apply_btn_style(self._sending)

    def _try_submit(self) -> None:
        if self._sending:
            return
        text = self.edit.toPlainText().strip()
        atts = [dict(a) for a in self._attachments]
        quote = dict(self._quote) if self._quote else None
        if not text and not atts:
            return
        self.edit.clear()
        self._quote = None
        self.quote_bar.set_quote(None)
        self._attachments.clear()
        self._rebuild_img_strip()
        self._sync_tray()

        self.message_submitted.emit(text, quote, atts)
        if text:
            self.submitted.emit(text)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._drag_active:
            p.setBrush(QColor(42, 31, 22, int(round(0.84 * 255))))
            p.setPen(QPen(theme.qcolor(theme.BRASS_LIGHT, 0.95), 1.5))
        else:
            p.setBrush(QColor(20, 15, 12, int(round(0.62 * 255))))
            p.setPen(QPen(theme.qcolor(theme.BRASS, 0.55), 1.0))
        p.drawRoundedRect(rect, 6.0, 6.0)
