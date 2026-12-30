"""「薇尔莉特 · 自动手记书房」色板、字体族与绘制常量。"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont

# ---- 色板 ----
BG_DEEP = "#1A1411"
WALNUT = "#2A1E17"
WALNUT_WARM = "#4A3426"
VEIL_RGB = (30, 22, 17)
VEIL_ALPHA = int(round(0.84 * 255))

BRASS = "#A88752"
BRASS_LIGHT = "#D4B57A"
INK = "#EDE3D3"
INK_DIM = "#BFAF98"
MUTED = "#8E7F6C"

PRUSSIAN = "#1F3A5F"
PRUSSIAN_HOVER = "#28497A"
LINE_BLUE = "#5F86B3"

PARCHMENT = "#F4EADA"
PARCHMENT_EDGE = "#E6D5B8"
PARCHMENT_TEXT = "#3A2A20"
CRIMSON = "#A8322D"
SEAL_DARK = "#7A1D1A"

RECALL_BG_RGBA = (64, 56, 78, int(round(0.58 * 255)))
RECALL_BORDER_RGBA = (196, 186, 222, int(round(0.60 * 255)))
VIOLET_TEXT = "#E9E4F0"
VIOLET_TITLE = "#D8CFE6"

PAPER = "#F1E6D2"
PAPER_BORDER = "#CDB48C"
TAG_BG = "#E2CFAE"
WORKBENCH_BG_RGBA = (36, 26, 20, int(round(0.82 * 255)))
WORKBENCH_TITLE = "#E3CFA6"
SILENT_TEXT = "#9C8B74"

EMERALD = "#35C27E"
AMBER = "#9F7E42"      # 柔和微暗的琥珀色（未启用深度回忆校准）
ALERT = "#C0453A"
LAMP_IDLE = "#8A7F72"

STRUCK_FOOTNOTE = "#B98A7A"

# ---- 字体族 ----
SERIF = ["Source Han Serif SC", "Noto Serif SC", "Georgia", "SimSun"]
SANS = ["Microsoft YaHei UI", "PingFang SC", "Noto Sans SC", "Segoe UI"]
MONO = ["Consolas", "Cascadia Mono", "Microsoft YaHei UI"]
HAND = ["Segoe Script", "Ink Free", "STKaiti", "KaiTi"]
SYMBOL = ["Segoe UI Symbol", "Microsoft YaHei UI"]

_FONT_FAMILIES = {
    "serif": SERIF,
    "sans": SANS,
    "mono": MONO,
    "hand": HAND,
    "symbol": SYMBOL,
}


def font(kind: str, px: int, bold: bool = False, italic: bool = False) -> QFont:
    """按逻辑像素字号构造带回退链的 QFont。"""
    f = QFont()
    f.setFamilies(_FONT_FAMILIES.get(kind, SANS))
    f.setPixelSize(px)
    f.setBold(bold)
    f.setItalic(italic)
    return f


def qcolor(hex_or_rgba: str | tuple[int, int, int] | tuple[int, int, int, int], alpha: float | None = None) -> QColor:
    """将 hex 或 RGB(A) 元组转换为 QColor，可选覆盖透明度 (0.0~1.0)。"""
    if isinstance(hex_or_rgba, str):
        c = QColor(hex_or_rgba)
    elif len(hex_or_rgba) == 4:
        c = QColor(*hex_or_rgba)
    else:
        c = QColor(*hex_or_rgba)
    if alpha is not None:
        c.setAlpha(max(0, min(255, int(round(alpha * 255)))))
    return c


# ---- 绘制与布局常量 ----
HEADER_H = 40
TOP_SHADE_H = 72
SPLIT_RATIO = 0.49
FEATHER_END = 0.55
MARGIN = 28
CHAT_TOP_GAP = 18
WORKBENCH_H = 124
INPUT_MIN_H = 46
MAX_INPUT_LINES = 4
ANIM_MS = 240
MAX_DISPLAY = 120

# 正常模式下严禁在前台可见文本出现的工程黑话
BANNED_FRONT_WORDS = [
    "车道",
    "ACTIVE SLOTS",
    "tick",
    "cos",
    "rel",
    "base",
    "score",
]


def drawer_width(win_w: int) -> int:
    """计算滑出抽屉宽度：clamp(0.36 * W, 380, 520)。"""
    return max(380, min(520, round(win_w * 0.36)))
