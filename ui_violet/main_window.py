"""「薇尔莉特 · 自动手记书房」主窗口与自绘书房画布。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QIcon,
    QKeyEvent,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ui_violet import theme
from ui_violet.controller import StudyTurn, map_history_state
from ui_violet.observer import DesktopObserver
from ui_violet.widgets.drawers import NotesDrawer, PerspectiveDrawer
from ui_violet.widgets.floating_note import FloatingNote, FloatingNoteManager
from ui_violet.widgets.header_bar import HeaderBar
from ui_violet.widgets.input_bar import InputBar
from ui_violet.widgets.message_item import AlarmCard, MessageItem, create_message
from ui_violet.widgets.workbench import Workbench


def create_tray_icon() -> QIcon:
    """代码自绘一枚高清晰翡翠绿圆点书房托盘图标（零外部图片依赖）。"""
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 胡桃底徽章 + 黄铜细边
    badge_rect = QRectF(4.0, 4.0, size - 8.0, size - 8.0)
    p.setBrush(QColor(30, 22, 17, 245))
    p.setPen(QPen(QColor(theme.BRASS), 2.5))
    p.drawEllipse(badge_rect)

    # 翡翠绿柔光外晕 + 实心圆点
    halo = QRadialGradient(size / 2.0, size / 2.0, 22.0)
    halo.setColorAt(0.0, theme.qcolor(theme.EMERALD, 0.95))
    halo.setColorAt(0.55, theme.qcolor(theme.EMERALD, 0.45))
    halo.setColorAt(1.0, theme.qcolor(theme.EMERALD, 0.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(halo)
    p.drawEllipse(QRectF(10.0, 10.0, size - 20.0, size - 20.0))

    p.setBrush(QColor(theme.EMERALD))
    p.drawEllipse(QRectF(19.0, 19.0, size - 38.0, size - 38.0))

    # 细微高光点
    p.setBrush(QColor(220, 255, 238, 210))
    p.drawEllipse(QRectF(24.0, 23.0, 8.0, 6.0))
    p.end()
    return QIcon(pix)


class StudyCanvasWidget(QWidget):
    """自绘书房背景画布：右锚 1:1 原图 + 左半幅柔羽化暖胡桃暗幕 + 顶部 72px 压暗。"""

    def __init__(self, bg_path: Path | str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bg_path = Path(bg_path) if bg_path else None
        self._raw_bg: QPixmap | None = None
        self.bg_missing_notice = False
        self._smooth_mode = True
        self._cache_key: tuple[int, int, float, bool] | None = None
        self._cache_pix: QPixmap | None = None

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._on_smooth_ready)

        self._load_bg()

    def _load_bg(self) -> None:
        if self._bg_path and self._bg_path.exists():
            pix = QPixmap(str(self._bg_path))
            if not pix.isNull() and pix.height() > 0:
                self._raw_bg = pix
                return
        self._raw_bg = None
        self.bg_missing_notice = True
        path_hint = str(self._bg_path) if self._bg_path else "ui_violet/assets/bg_study.jpg"
        print(
            f"[提示] 未找到书房背景原图 ({path_hint})，已回退至胡桃木渐变底色。",
            file=sys.stderr,
        )

    def _on_smooth_ready(self) -> None:
        self._smooth_mode = True
        self._cache_key = None
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._raw_bg is not None:
            self._smooth_mode = False
            self._cache_key = None
            self._debounce.start()

    def _get_scaled_bg(self, win_h: int, dpr: float) -> QPixmap | None:
        if self._raw_bg is None or win_h <= 0:
            return None
        key = (self.width(), win_h, round(dpr, 3), self._smooth_mode)
        if self._cache_key == key and self._cache_pix is not None:
            return self._cache_pix
        scaled_w = max(1, round(self._raw_bg.width() * (win_h / self._raw_bg.height())))
        target_w = max(1, int(round(scaled_w * dpr)))
        target_h = max(1, int(round(win_h * dpr)))
        mode = (
            Qt.TransformationMode.SmoothTransformation
            if self._smooth_mode
            else Qt.TransformationMode.FastTransformation
        )
        pix = self._raw_bg.scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            mode,
        )
        pix.setDevicePixelRatio(dpr)
        self._cache_key = key
        self._cache_pix = pix
        return pix

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        W = float(self.width())
        H = float(self.height())
        if W <= 0 or H <= 0:
            return

        # 1. 深胡桃木底色
        p.fillRect(self.rect(), theme.qcolor(theme.BG_DEEP))

        # 2. 原图右锚定 / 缺图暖胡桃径向渐变兜底
        dpr = max(1.0, float(p.device().devicePixelRatioF()))
        scaled = self._get_scaled_bg(self.height(), dpr)
        if scaled is not None:
            logical_w = scaled.width() / dpr
            draw_x = W - logical_w
            p.drawPixmap(QPointF(draw_x, 0.0), scaled)
            if draw_x > 0.0:
                seam = QLinearGradient(draw_x, 0.0, draw_x + 80.0, 0.0)
                seam.setColorAt(0.0, theme.qcolor(theme.BG_DEEP, 1.0))
                seam.setColorAt(1.0, theme.qcolor(theme.BG_DEEP, 0.0))
                p.fillRect(QRectF(draw_x, 0.0, 80.0, H), seam)
        else:
            fallback_grad = QRadialGradient(0.72 * W, 0.55 * H, 0.60 * W)
            fallback_grad.setColorAt(0.0, theme.qcolor(theme.WALNUT_WARM))
            fallback_grad.setColorAt(1.0, theme.qcolor(theme.BG_DEEP, 0.0))
            p.fillRect(self.rect(), fallback_grad)

        # 3. 左侧 0~49% 暖胡桃半透暗幕 + 49%~55% 柔和水平羽化
        feather_w = theme.FEATHER_END * W
        veil = QLinearGradient(0.0, 0.0, feather_w, 0.0)
        veil_solid = theme.qcolor(theme.VEIL_RGB, 0.84)
        veil_zero = theme.qcolor(theme.VEIL_RGB, 0.0)
        veil.setColorAt(0.0, veil_solid)
        veil.setColorAt(min(0.99, theme.SPLIT_RATIO / theme.FEATHER_END), veil_solid)
        veil.setColorAt(1.0, veil_zero)
        p.fillRect(QRectF(0.0, 0.0, feather_w, H), veil)

        # 4. 顶部 72px 纵向暗渐变压掉原画顶部字样
        top_grad = QLinearGradient(0.0, 0.0, 0.0, float(theme.TOP_SHADE_H))
        top_grad.setColorAt(0.0, QColor(16, 12, 10, int(round(0.92 * 255))))
        top_grad.setColorAt(1.0, QColor(16, 12, 10, 0))
        p.fillRect(QRectF(0.0, 0.0, W, float(theme.TOP_SHADE_H)), top_grad)


def _friendly_error_text(raw_err: str) -> str:
    low = raw_err.lower()
    if "api_key" in low or "gnw_llm_api_key" in low or "gnw_embed_api_key" in low or "凭证" in raw_err:
        if "401" in low or "invalid" in low or "unauthorized" in low or "无效" in raw_err:
            return "凭证无效，请检查环境变量中的密钥"
        return "未找到模型凭证（请检查环境变量）"
    if "401" in low or "unauthorized" in low or "authentication" in low:
        return "凭证无效，请检查环境变量中的密钥"
    if any(tok in low for tok in ("httpx", "connect", "timeout", "timed out", "network", "ssl")):
        return "网络暂时不通，稍后再试试吧"
    return "出了点小状况，稍后再试试吧"


class SmoothScrollArea(QScrollArea):
    """丝滑阻尼滚轮 + 自动贴底 + 无默认灰白轨道的聊天滚动区。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target_y: float = 0.0
        self._stick_to_bottom: bool = True
        self._instant_bottom: bool = False
        self._dragging_sb: bool = False

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setStyleSheet(
            """
            QScrollArea {
                background: transparent;
                border: none;
            }
            QScrollBar:vertical {
                width: 8px;
                background: transparent;
                margin: 2px 1px;
            }
            QScrollBar::handle:vertical {
                background: rgba(168, 135, 82, 0.42);
                border-radius: 3px;
                min-height: 28px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(212, 181, 122, 0.78);
            }
            QScrollBar::handle:vertical:pressed {
                background: rgba(212, 181, 122, 0.95);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
                background: none;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
            """
        )
        self.viewport().setStyleSheet("background: transparent;")

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_smooth)

        self._instant_reset_timer = QTimer(self)
        self._instant_reset_timer.setSingleShot(True)
        self._instant_reset_timer.setInterval(120)
        self._instant_reset_timer.timeout.connect(self._clear_instant_flag)

        sb = self.verticalScrollBar()
        sb.setSingleStep(24)
        sb.rangeChanged.connect(self._on_range_changed)
        sb.sliderPressed.connect(self._on_slider_pressed)
        sb.sliderMoved.connect(self._on_slider_moved)
        sb.sliderReleased.connect(self._on_slider_released)

    def _clear_instant_flag(self) -> None:
        self._instant_bottom = False

    def _on_slider_pressed(self) -> None:
        self._dragging_sb = True
        self._anim_timer.stop()
        sb = self.verticalScrollBar()
        self._target_y = float(sb.value())

    def _on_slider_moved(self, value: int) -> None:
        self._anim_timer.stop()
        sb = self.verticalScrollBar()
        self._target_y = float(value)
        self._stick_to_bottom = (sb.maximum() - value) <= 36

    def _on_slider_released(self) -> None:
        self._dragging_sb = False
        sb = self.verticalScrollBar()
        self._target_y = float(sb.value())
        self._stick_to_bottom = (sb.maximum() - sb.value()) <= 36

    def _on_range_changed(self, _min_v: int, max_v: int) -> None:
        sb = self.verticalScrollBar()
        if max_v <= 0:
            self._target_y = 0.0
            return
        if self._dragging_sb:
            return
        if self._stick_to_bottom:
            self._target_y = float(max_v)
            if self._instant_bottom:
                self._anim_timer.stop()
                sb.setValue(max_v)
            else:
                if not self._anim_timer.isActive():
                    self._anim_timer.start()
        else:
            self._target_y = min(self._target_y, float(max_v))

    def scroll_to_bottom(self, *, instant: bool = False) -> None:
        sb = self.verticalScrollBar()
        self._stick_to_bottom = True
        if instant:
            self._instant_bottom = True
            self._instant_reset_timer.start()
            self._anim_timer.stop()
            self._target_y = float(sb.maximum())
            sb.setValue(sb.maximum())
        else:
            self._target_y = float(sb.maximum())
            if abs(self._target_y - sb.value()) >= 1.0:
                if not self._anim_timer.isActive():
                    self._anim_timer.start()

    def scroll_to_widget(self, widget: QWidget) -> None:
        """定位滚动到指定消息卡片并同步平滑目标位置。"""
        if widget is None:
            self.scroll_to_bottom(instant=False)
            return
        self._anim_timer.stop()
        self.ensureWidgetVisible(widget, 0, 48)
        sb = self.verticalScrollBar()
        self._target_y = float(sb.value())
        self._stick_to_bottom = (sb.maximum() - sb.value()) <= 36

    def handle_wheel(self, event: QWheelEvent) -> None:
        sb = self.verticalScrollBar()
        if sb.maximum() <= sb.minimum():
            event.ignore()
            return

        pixel_dy = event.pixelDelta().y()
        if pixel_dy != 0:
            delta = float(pixel_dy)
        else:
            angle_dy = event.angleDelta().y()
            if angle_dy == 0:
                event.ignore()
                return
            # 每格标准滚轮 (120) 平滑推进 96px
            delta = (angle_dy / 120.0) * 96.0

        if not self._anim_timer.isActive():
            self._target_y = float(sb.value())
        self._instant_bottom = False
        self._target_y = max(float(sb.minimum()), min(float(sb.maximum()), self._target_y - delta))
        self._stick_to_bottom = (float(sb.maximum()) - self._target_y) <= 36.0
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.handle_wheel(event)

    def _step_smooth(self) -> None:
        sb = self.verticalScrollBar()
        cur = float(sb.value())
        target = max(float(sb.minimum()), min(float(sb.maximum()), self._target_y))
        diff = target - cur
        if abs(diff) < 1.0:
            sb.setValue(int(round(target)))
            self._anim_timer.stop()
            return
        step = diff * 0.26
        if abs(step) < 1.0:
            step = 1.0 if diff > 0 else -1.0
        sb.setValue(int(round(cur + step)))


class _ImagePreviewDialog(QDialog):
    """点击图片缩略图后弹出的高清大图查看器（点击图片或 Esc 关闭）。"""

    def __init__(self, img_path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(Path(img_path).name)
        self.setModal(True)
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: #1A1411;
                border: 1px solid {theme.BRASS};
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)

        pix = QPixmap(img_path)
        lbl = QLabel(self)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if not pix.isNull():
            max_w, max_h = 1100, 760
            if pix.width() > max_w or pix.height() > max_h:
                pix = pix.scaled(
                    max_w,
                    max_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            lbl.setPixmap(pix)
        else:
            lbl.setText("无法加载图片")
            lbl.setFont(theme.font("sans", 14))
            lbl.setStyleSheet(f"color: {theme.INK_DIM};")
        layout.addWidget(lbl)
        self.adjustSize()

    def mousePressEvent(self, event) -> None:
        self.accept()


class MainWindow(QMainWindow):
    """「薇尔莉特 · 自动手记书房」主窗口。"""

    def __init__(
        self,
        controller,
        cfg: dict[str, Any],
        bg_path: Path | str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctrl = controller
        self.cfg = dict(cfg)
        self._bubbles: list[MessageItem] = []
        self.perspective_mode: bool = bool(self.cfg.get("perspective", False))
        self._active_drawer: str | None = None
        self._deferred_ids: set[str] = set()
        self._latest_snap: dict[str, Any] | None = None
        self._minimize_to_tray: bool = bool(self.cfg.get("tray_enabled", True))
        self._allow_quit: bool = False
        self._tray_hint_shown: bool = False
        self.tray_icon: QSystemTrayIcon | None = None
        self.tray_menu: QMenu | None = None
        self.act_tray_curtain = None
        self.floating_manager = FloatingNoteManager(parent=None)

        rules_path = Path(self.cfg.get("observer_rules_path") or (Path(__file__).resolve().parent.parent / "data" / "observer_rules.json"))
        self.observer = DesktopObserver(rules_path=rules_path, parent=self)
        self._observer_enabled: bool = bool(self.cfg.get("observer_enabled", False))

        self.setWindowTitle("薇尔莉特 · 自动手记书房")
        self.setMinimumSize(1120, 640)

        default_bg = Path(__file__).resolve().parent / "assets" / "bg_study.jpg"
        resolved_bg = Path(bg_path) if bg_path is not None else default_bg
        self.canvas = StudyCanvasWidget(resolved_bg, self)
        self.setCentralWidget(self.canvas)

        # 1. 悬浮顶眉
        self.header_bar = HeaderBar(self.canvas)
        self.header_bar.set_perspective_checked(self.perspective_mode)
        self.header_bar.set_auto_tick_checked(bool(self.cfg.get("tick_enabled", True)) and int(self.cfg.get("tick_interval", 60)) > 0)

        # 2. 聊天流滚动区（丝滑阻尼滚轮 + 自动贴底）
        self.chat_scroll = SmoothScrollArea(self.canvas)

        self.chat_container = QWidget(self.chat_scroll)
        self.chat_container.setStyleSheet("background: transparent;")
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(0, 4, 10, 4)
        self.chat_layout.setSpacing(14)
        self.chat_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_container)

        # 3. 左下角输入槽 & 右下角案头三笺
        self.input_bar = InputBar(db_path=self.ctrl.db_path, parent=self.canvas)
        self.workbench = Workbench(self.canvas)
        self.workbench.set_perspective(self.is_perspective_active())

        # 4. 右侧滑出抽屉
        self.notes_drawer = NotesDrawer(self.canvas)
        self.persp_drawer = PerspectiveDrawer(self.canvas)

        # 4.5 划词引用悬浮药丸（选中消息文字后浮现）
        self._pending_sel_quote: dict[str, str] | None = None
        self.sel_quote_btn = QPushButton("❝ 引用选中", self.canvas)
        self.sel_quote_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sel_quote_btn.setFont(theme.font("sans", 12))
        self.sel_quote_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: rgba(28, 21, 16, 240);
                color: {theme.BRASS_LIGHT};
                border: 1px solid rgba(212, 181, 122, 0.80);
                border-radius: 13px;
                padding: 4px 12px;
            }}
            QPushButton:hover {{
                background-color: rgba(54, 40, 28, 248);
                color: {theme.INK};
            }}
            """
        )
        self.sel_quote_btn.hide()
        self.sel_quote_btn.clicked.connect(self._on_sel_quote_pill_clicked)
        self._sel_quote_timer = QTimer(self)
        self._sel_quote_timer.setSingleShot(True)
        self._sel_quote_timer.setInterval(6000)
        self._sel_quote_timer.timeout.connect(self._hide_selection_quote_pill)

        # 5. 非模态轻提示条（Toast）
        self.toast_label = QLabel("", self.canvas)
        self.toast_label.setFont(theme.font("sans", 12))
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast_label.setStyleSheet(
            f"""
            QLabel {{
                background-color: rgba(24, 18, 15, 232);
                color: {theme.INK};
                border: 1px solid rgba(168, 135, 82, 0.72);
                border-radius: 14px;
                padding: 6px 16px;
            }}
            """
        )
        self.toast_label.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(3500)
        self._toast_timer.timeout.connect(self.toast_label.hide)

        self._setup_tray()
        self._bind_signals()
        self.persp_drawer.update_observer_state(self.observer.snapshot())
        if bool(self.cfg.get("curtained", False)):
            self.set_curtained(True, notify=False)
        if self._observer_enabled:
            self.observer.start()
        self.resize(1600, 900)
        self._relayout()

        if self.canvas.bg_missing_notice:
            QTimer.singleShot(
                200,
                lambda: self.show_toast("未找到书房背景图（ui_violet/assets/bg_study.jpg），已改用胡桃木底色"),
            )

    def _bind_signals(self) -> None:
        self.input_bar.message_submitted.connect(self.send_message)
        self.input_bar.height_changed.connect(self._relayout)
        self.input_bar.image_preview_requested.connect(self._open_image_viewer)
        self.input_bar.notice_requested.connect(self.show_toast)
        self.chat_scroll.verticalScrollBar().valueChanged.connect(lambda _v: self._hide_selection_quote_pill())

        self.header_bar.notes_clicked.connect(lambda: self.toggle_drawer("notes"))
        self.header_bar.perspective_clicked.connect(lambda: self.toggle_drawer("perspective"))
        self.header_bar.curtain_toggled.connect(self.set_curtained)
        self.header_bar.tick_requested.connect(self.ctrl.submit_tick)
        self.header_bar.perspective_toggled.connect(self.set_perspective_mode)
        self.header_bar.auto_tick_toggled.connect(self._on_auto_tick_toggled)
        self.header_bar.canary_requested.connect(self.ctrl.submit_canary)
        self.header_bar.export_requested.connect(self._on_export_summary)

        self.notes_drawer.goal_submitted.connect(self.ctrl.submit_goal)
        self.notes_drawer.task_done_clicked.connect(self.ctrl.mark_record_done)
        self.notes_drawer.record_struck_clicked.connect(self.ctrl.supersede_record)
        self.notes_drawer.fact_mute_toggled.connect(self.ctrl.set_record_bg_muted)
        self.notes_drawer.closed_signal.connect(lambda: self._on_drawer_closed("notes"))
        self.persp_drawer.closed_signal.connect(lambda: self._on_drawer_closed("perspective"))
        self.persp_drawer.clear_ring_requested.connect(self._on_clear_sensory_ring)
        self.workbench.slot_clicked.connect(lambda _s: self.open_drawer("notes"))
        self.floating_manager.note_activated.connect(self._on_floating_note_activated)
        self.observer.context_stabilized.connect(self._on_observer_context_stabilized)
        self.observer.state_changed.connect(self.persp_drawer.update_observer_state)

        self.ctrl.turn_ready.connect(self._on_turn_ready)
        self.ctrl.snapshot_ready.connect(self._on_snapshot_ready)
        self.ctrl.busy_changed.connect(self.header_bar.set_busy)
        self.ctrl.chat_pending_changed.connect(self.input_bar.set_sending)
        self.ctrl.canary_ready.connect(self._on_canary_ready)
        self.ctrl.status_ready.connect(self._on_status_ready)
        self.ctrl.failed.connect(self._on_failed)

    def _setup_tray(self) -> None:
        """挂载系统托盘图标与右键菜单（代码自绘翡翠绿圆点，零外部图片依赖）。"""
        icon = create_tray_icon()
        if self.windowIcon().isNull():
            self.setWindowIcon(icon)

        menu = QMenu(self)
        act_open = menu.addAction("打开书房")
        act_open.triggered.connect(lambda: self.restore_from_tray())
        act_curtain = menu.addAction("垂帘静默")
        act_curtain.setCheckable(True)
        act_curtain.toggled.connect(self.set_curtained)
        self.act_tray_curtain = act_curtain
        menu.addSeparator()
        show_debug_tray = bool(self.cfg.get("debug_tray_items", self.cfg.get("mode") == "mock"))
        if show_debug_tray:
            act_test_bg = menu.addAction("测试浮笺（顺口一提）")
            act_test_bg.triggered.connect(lambda: self.show_test_floating_note("background"))
            act_test_alarm = menu.addAction("测试浮笺（时间到了）")
            act_test_alarm.triggered.connect(lambda: self.show_test_floating_note("alarm"))
            menu.addSeparator()
        act_quit = menu.addAction("退出")
        act_quit.triggered.connect(self.quit_app)
        self.tray_menu = menu

        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip("薇尔莉特 · 自动手记书房")
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        self.tray_icon = tray
        if self._minimize_to_tray and QSystemTrayIcon.isSystemTrayAvailable():
            tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.restore_from_tray()

    def restore_from_tray(self, target_widget: QWidget | None = None) -> None:
        """从托盘或后台恢复并置顶书房主窗口，可选定位到对应消息。"""
        state = self.windowState()
        if state & Qt.WindowState.WindowMinimized:
            self.setWindowState((state & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        self.show()
        self.raise_()
        self.activateWindow()
        if target_widget is not None and target_widget in self._bubbles:
            QTimer.singleShot(0, lambda w=target_widget: self.chat_scroll.scroll_to_widget(w))
        else:
            QTimer.singleShot(0, lambda: self.chat_scroll.scroll_to_bottom(instant=False))

    def _on_floating_note_activated(self, target_widget: Any, _payload: Any) -> None:
        widget = target_widget if isinstance(target_widget, QWidget) else None
        self.restore_from_tray(target_widget=widget)

    def _should_pop_floating_note(self) -> bool:
        """主窗口隐藏在托盘、最小化或非当前活动窗口时弹出应用外浮笺。"""
        return (not self.isVisible()) or self.isMinimized() or (not self.isActiveWindow())

    def _maybe_pop_floating_note(
        self,
        kind: str,
        text: str,
        *,
        target_widget: QWidget | None = None,
        force: bool = False,
    ) -> FloatingNote | None:
        if not force and not self._should_pop_floating_note():
            return None
        return self.floating_manager.show_note(
            kind,
            text,
            target_widget=target_widget,
            bypass_suppression=force,
        )

    def show_test_floating_note(self, kind: str) -> FloatingNote | None:
        """离线手感测试入口：向主窗对话流留痕并弹出示例浮笺（不写生产库）。"""
        if kind == "alarm":
            sample_text = "之前约好的复查线束时间到了，手头方便处理的话，点开书房就能一键销号。"
            card = create_message(
                "alarm",
                content=sample_text,
                task_summary="复查线束（手感测试）",
            )
            self._append_message(card)
            return self._maybe_pop_floating_note("alarm", sample_text, target_widget=card, force=True)

        sample_text = "顺口一提：上次记下卡尔曼观测噪声还没做飞行验证，这两天整理参数时或许用得上。"
        card = create_message("recall", content=sample_text)
        self._append_message(card)
        return self._maybe_pop_floating_note("background", sample_text, target_widget=card, force=True)

    def set_curtained(self, curtained: bool, *, notify: bool = True) -> None:
        """双向联动顶栏与托盘的「垂帘静默」物理总开关。"""
        flag = bool(curtained)
        self.observer.set_curtained(flag)
        self.header_bar.set_curtain_checked(flag)
        if self.act_tray_curtain is not None:
            self.act_tray_curtain.blockSignals(True)
            self.act_tray_curtain.setChecked(flag)
            self.act_tray_curtain.blockSignals(False)
        self.persp_drawer.update_observer_state(self.observer.snapshot())
        if notify and self.isVisible():
            self.show_toast("已开启垂帘静默，桌面旁观已暂停" if flag else "已收起垂帘，恢复桌面旁观")

    def _on_clear_sensory_ring(self) -> None:
        self.observer.clear_ring()
        if self.isVisible():
            self.show_toast("今日见闻已清空")

    def _on_observer_context_stabilized(self, topic_label: str, _category: str) -> None:
        if self.observer.is_curtained:
            return
        self.ctrl.submit_ambient_tick(topic_label)

    def quit_app(self) -> None:
        """真正退出进程：停止旁观器、收起浮笺、隐藏托盘、安全关闭内核工作线程并退出事件循环。"""
        self._allow_quit = True
        self.observer.stop()
        self.floating_manager.dismiss_all()
        if self.tray_icon is not None:
            self.tray_icon.hide()
        self.ctrl.shutdown()
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._minimize_to_tray and not self._allow_quit:
            event.ignore()
            self.hide()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                if self.tray_icon is not None and QSystemTrayIcon.isSystemTrayAvailable():
                    self.tray_icon.showMessage(
                        "薇尔莉特 · 自动手记书房",
                        "书房已收至托盘，将在后台继续留心约定与定时提醒。",
                        self.tray_icon.icon(),
                        3000,
                    )
            return
        self.observer.stop()
        self.floating_manager.dismiss_all()
        if self.tray_icon is not None:
            self.tray_icon.hide()
        self.ctrl.shutdown()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self._active_drawer is not None:
            self.close_drawers()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        pos = event.position()
        split = round(self.canvas.width() * theme.SPLIT_RATIO)
        if pos.x() <= split and not self.input_bar.geometry().contains(pos.toPoint()):
            self.chat_scroll.handle_wheel(event)
            return
        super().wheelEvent(event)

    def _relayout(self) -> None:
        W = self.canvas.width()
        H = self.canvas.height()
        if W <= 0 or H <= 0:
            return
        split = round(W * theme.SPLIT_RATIO)
        M = theme.MARGIN

        self.header_bar.setGeometry(0, 0, W, theme.HEADER_H)

        input_h = self.input_bar.preferred_height()
        left_w = max(240, split - 2 * M)
        self.input_bar.setGeometry(M, H - M - input_h, left_w, input_h)

        right_w = max(260, W - split - 2 * M)
        self.workbench.setGeometry(split + M, H - M - theme.WORKBENCH_H, right_w, theme.WORKBENCH_H)

        chat_y = theme.HEADER_H + theme.CHAT_TOP_GAP
        chat_h = max(100, (H - M - input_h - 14) - chat_y)
        self.chat_scroll.setGeometry(M, chat_y, left_w, chat_h)

        self.notes_drawer.reposition(W, H)
        self.persp_drawer.reposition(W, H)

        if self.toast_label.isVisible():
            self._reposition_toast()

        self.notes_drawer.raise_()
        self.persp_drawer.raise_()
        self.toast_label.raise_()

    def _reposition_toast(self) -> None:
        self.toast_label.adjustSize()
        tw = min(self.canvas.width() - 40, max(160, self.toast_label.sizeHint().width() + 24))
        th = self.toast_label.sizeHint().height()
        tx = max(20, (self.canvas.width() - tw) // 2)
        self.toast_label.setGeometry(tx, theme.HEADER_H + 8, tw, th)

    def show_toast(self, text: str) -> None:
        self.toast_label.setText(text)
        self.toast_label.show()
        self._reposition_toast()
        self.toast_label.raise_()
        self._toast_timer.start()

    def is_perspective_active(self) -> bool:
        return self.perspective_mode or self._active_drawer == "perspective"

    def set_perspective_mode(self, enabled: bool) -> None:
        self.perspective_mode = bool(enabled)
        self.header_bar.set_perspective_checked(self.perspective_mode)
        self._sync_perspective_views()

    def _sync_perspective_views(self) -> None:
        active = self.is_perspective_active()
        self.workbench.set_perspective(active)
        for b in self._bubbles:
            b.set_perspective(active)

    def toggle_drawer(self, which: str) -> None:
        if self._active_drawer == which:
            self.close_drawers()
        else:
            self.open_drawer(which)

    def open_drawer(self, which: str) -> None:
        if which == "notes":
            if self.persp_drawer.is_open:
                self.persp_drawer.close_animated()
            self._active_drawer = "notes"
            self.notes_drawer.open_animated()
        elif which == "perspective":
            if self.notes_drawer.is_open:
                self.notes_drawer.close_animated()
            self._active_drawer = "perspective"
            self.persp_drawer.open_animated()
        self.header_bar.set_drawer_active(self._active_drawer)
        self._sync_perspective_views()

    def close_drawers(self) -> None:
        self._active_drawer = None
        if self.notes_drawer.is_open:
            self.notes_drawer.close_animated()
        if self.persp_drawer.is_open:
            self.persp_drawer.close_animated()
        self.header_bar.set_drawer_active(None)
        self._sync_perspective_views()

    def _on_drawer_closed(self, which: str) -> None:
        if self._active_drawer == which:
            self._active_drawer = None
            self.header_bar.set_drawer_active(None)
            self._sync_perspective_views()

    def _on_auto_tick_toggled(self, checked: bool) -> None:
        self.ctrl.set_tick_enabled(checked)
        self.show_toast("已开启定时巡视" if checked else "已暂停定时巡视")

    def _on_export_summary(self) -> None:
        try:
            out_path = self.ctrl.export_today_summary()
            self.show_toast(f"今日手记汇总已导出：{out_path.name}")
        except Exception as exc:
            self.show_toast(f"导出失败：{type(exc).__name__}")

    def send_text(self, text: str) -> None:
        self.send_message(text, None, [])

    def send_message(
        self,
        text: str,
        quote: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> None:
        clean = (text or "").strip()
        atts = list(attachments or [])
        if not clean and not atts:
            return
        self._hide_selection_quote_pill()
        self._append_message(
            create_message("user", content=clean, quote=quote, attachments=atts)
        )
        ambient_note = self.observer.get_ambient_note()
        self.ctrl.submit_chat(clean, quote=quote, attachments=atts, ambient_note=ambient_note)

    def _show_selection_quote_pill(self, sender: str, selected_text: str, global_pos: QPoint) -> None:
        clean = selected_text.strip()
        if not clean:
            self._hide_selection_quote_pill()
            return
        self._pending_sel_quote = {"sender": sender, "text": clean, "mode": "selection"}
        local_pt = self.canvas.mapFromGlobal(global_pos)
        self.sel_quote_btn.adjustSize()
        bw = self.sel_quote_btn.sizeHint().width()
        bh = self.sel_quote_btn.sizeHint().height()
        x = max(theme.MARGIN, min(self.canvas.width() - bw - 12, local_pt.x() - bw // 2))
        y = max(theme.HEADER_H + 6, local_pt.y() - bh - 12)
        self.sel_quote_btn.setGeometry(x, y, bw, bh)
        self.sel_quote_btn.show()
        self.sel_quote_btn.raise_()
        self._sel_quote_timer.start()

    def _hide_selection_quote_pill(self) -> None:
        self._sel_quote_timer.stop()
        self._pending_sel_quote = None
        if self.sel_quote_btn.isVisible():
            self.sel_quote_btn.hide()

    def _on_sel_quote_pill_clicked(self) -> None:
        if self._pending_sel_quote is not None:
            self.input_bar.set_quote(self._pending_sel_quote)
        self._hide_selection_quote_pill()

    def _open_image_viewer(self, img_path: str) -> None:
        if not img_path or not Path(img_path).exists():
            self.show_toast("未找到图片文件")
            return
        dlg = _ImagePreviewDialog(img_path, self)
        dlg.exec()

    def _append_message(self, widget: MessageItem, *, instant_scroll: bool = False) -> None:
        if isinstance(widget, AlarmCard):
            widget.done_clicked.connect(self.ctrl.confirm_task_done)
            widget.defer_clicked.connect(self._on_alarm_deferred)
        widget.quote_requested.connect(self.input_bar.set_quote)
        widget.selection_quote_popup.connect(self._show_selection_quote_pill)
        widget.selection_cleared.connect(self._hide_selection_quote_pill)
        widget.image_clicked.connect(self._open_image_viewer)
        widget.set_perspective(self.is_perspective_active())
        self._bubbles.append(widget)
        self.chat_layout.addWidget(widget)

        while len(self._bubbles) > theme.MAX_DISPLAY:
            oldest = self._bubbles.pop(0)
            self.chat_layout.removeWidget(oldest)
            oldest.deleteLater()

        self.chat_layout.activate()
        self.chat_scroll.scroll_to_bottom(instant=instant_scroll)
        QTimer.singleShot(0, lambda: self.chat_scroll.scroll_to_bottom(instant=instant_scroll))

    def _scroll_to_bottom(self) -> None:
        self.chat_scroll.scroll_to_bottom(instant=True)

    def _on_alarm_deferred(self, task_ids: list[str], content: str) -> None:
        for tid in task_ids:
            self._deferred_ids.add(str(tid))
        self.ctrl.defer_alarm(task_ids, content)

    def _format_perspective_note(self, turn: StudyTurn) -> str:
        parts = [turn.reason or turn.track]
        if turn.slots:
            scores = ", ".join(f"{s['score']:.3f}" for s in turn.slots[:3])
            parts.append(f"[{scores}]")
        return " · ".join(p for p in parts if p)

    def _on_turn_ready(self, turn: StudyTurn) -> None:
        if turn.kind == "goal":
            self.show_toast(turn.reply or "案头委办已改定")
            return
        if turn.kind == "canary":
            self.show_toast(turn.reply or "回忆校准已完成")
            return

        state = turn.msg_state
        if not state:
            # 静默巡检：绝不产生任何可见变化
            return

        if state == "note":
            self._append_message(
                create_message(
                    "note",
                    content=_friendly_error_text(turn.error),
                    perspective_note=turn.error,
                )
            )
            return

        p_note = self._format_perspective_note(turn)
        if state == "reply":
            self._append_message(
                create_message(
                    "reply",
                    content=turn.reply,
                    ts=turn.ts,
                    struck=turn.struck,
                    completed=turn.completed,
                    xml_fallback=turn.xml_fallback,
                    perspective_note=p_note,
                )
            )
            if turn.completed:
                done_ids = {c["id"] for c in turn.completed}
                for b in self._bubbles:
                    if isinstance(b, AlarmCard) and (set(b.alarm_task_ids) & done_ids):
                        b.mark_done()
            return

        if state == "alarm":
            due_candidates = [s["due_at"] for s in turn.slots if s.get("due_at") is not None]
            earliest_due = min(due_candidates) if due_candidates else None
            task_summary = "、".join(str(s.get("content", "")) for s in turn.slots if s.get("content"))
            card = create_message(
                "alarm",
                content=turn.reply,
                due_ts=earliest_due,
                ts=turn.ts,
                alarm_task_ids=turn.alarm_task_ids,
                task_summary=task_summary or turn.reply,
                perspective_note=p_note,
            )
            self._append_message(card)
            self._maybe_pop_floating_note("alarm", turn.reply, target_widget=card)
            return

        if state == "recall":
            card = create_message(
                "recall",
                content=turn.reply,
                perspective_note=p_note,
            )
            self._append_message(card)
            self._maybe_pop_floating_note("background", turn.reply, target_widget=card)

    def _on_snapshot_ready(self, snap: dict[str, Any]) -> None:
        self._latest_snap = snap
        self.header_bar.set_goal(str(snap.get("goal", "")))

        memories = snap.get("memories") or []
        active_map = {m["id"]: m for m in memories}
        audit = snap.get("audit") or {}
        top3_map = {item["id"]: item for item in (audit.get("last_top3") or [])}

        # 工作台展示策略：
        # 1. 优先展示本轮内核真正唤醒的活跃槽位（source="active"，高亮宣纸笺）；
        # 2. 若本轮无直接命中（如闲聊或刚改口作废旧记录），但活跃记忆库非空，
        #    则以柔和「案头常记」（source="pinned"）陈列近期重要记忆，避免案头常年三槽全空。
        active_slots: list[dict[str, Any]] = []
        for s in snap.get("slots") or []:
            sid = s.get("id")
            if sid not in active_map:
                continue
            enriched = dict(s)
            mem = active_map[sid]
            enriched["importance"] = mem.get("importance")
            enriched["source"] = "active"
            if sid in top3_map:
                enriched["rel"] = top3_map[sid].get("rel")
            active_slots.append(enriched)

        if not active_slots and memories:
            # 倒序使最新创建的同分记录靠前，待办（按到期时间）优先于事实，再按重要度降序
            indexed = list(enumerate(memories))
            indexed.sort(
                key=lambda pair: (
                    0 if pair[1].get("kind") == "task" else 1,
                    float(pair[1]["due_at"]) if pair[1].get("due_at") is not None else float("inf"),
                    -float(pair[1].get("importance") or 0.0),
                    -pair[0],
                )
            )
            for _idx, mem in indexed[:3]:
                active_slots.append(
                    {
                        "id": mem["id"],
                        "kind": mem.get("kind", "fact"),
                        "content": mem.get("content", ""),
                        "score": None,
                        "due_at": mem.get("due_at"),
                        "rel": None,
                        "importance": mem.get("importance"),
                        "source": "pinned",
                    }
                )

        self.workbench.set_slots(active_slots, scorer_mode=audit.get("scorer_mode"))
        self.notes_drawer.update_snapshot(snap)
        self.persp_drawer.update_snapshot(snap)

        # 仅首次空流时回填历史对话（直达底部）
        if not self._bubbles and snap.get("history"):
            active_task_ids = {m["id"] for m in memories if m.get("kind") == "task"}
            deferred_set = set(audit.get("deferred") or []) | self._deferred_ids
            for row in snap["history"]:
                st = map_history_state(row)
                if st == "alarm":
                    tids = list(row.get("alarm_task_ids") or [])
                    already_done = bool(tids) and not any(tid in active_task_ids for tid in tids)
                    is_def = any(tid in deferred_set for tid in tids)
                    self._append_message(
                        create_message(
                            "alarm",
                            content=row.get("content", ""),
                            ts=row.get("ts"),
                            alarm_task_ids=tids,
                            already_done=already_done,
                            deferred=is_def,
                        ),
                        instant_scroll=True,
                    )
                else:
                    self._append_message(
                        create_message(
                            st,
                            content=row.get("content", ""),
                            ts=row.get("ts"),
                            quote=row.get("quote"),
                            attachments=row.get("attachments"),
                        ),
                        instant_scroll=True,
                    )
            self.chat_scroll.scroll_to_bottom(instant=True)

    def _on_canary_ready(self, info: dict[str, Any]) -> None:
        self.header_bar.set_canary_state(str(info.get("state", "off")), str(info.get("reason", "")))

    def _on_status_ready(self, text: str, ok: bool) -> None:
        if not ok or "回退" in text:
            self.show_toast(text)

    def _on_failed(self, tb: str) -> None:
        first_line = tb.strip().splitlines()[-1] if tb.strip() else "后台异常"
        self.show_toast(_friendly_error_text(first_line))


StudyWindow = MainWindow
