"""「薇尔莉特 · 自动手记书房」界面组件集合。"""

from ui_violet.widgets.drawers import NotesDrawer, PerspectiveDrawer, SlideDrawer
from ui_violet.widgets.header_bar import HeaderBar
from ui_violet.widgets.input_bar import InputBar
from ui_violet.widgets.message_item import (
    AlarmCard,
    MessageItem,
    NoteLine,
    RecallCard,
    ReplyMessage,
    UserMessage,
    create_message,
)
from ui_violet.widgets.workbench import Workbench

__all__ = [
    "AlarmCard",
    "HeaderBar",
    "InputBar",
    "MessageItem",
    "NoteLine",
    "NotesDrawer",
    "PerspectiveDrawer",
    "RecallCard",
    "ReplyMessage",
    "SlideDrawer",
    "UserMessage",
    "Workbench",
    "create_message",
]
