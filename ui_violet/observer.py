"""L1-B 桌面旁观器（Win32 轻量前台采样 + 三层归类清洗 + 今日见闻环 SensoryRing）。

核心边界：
- 零截屏、零 LLM 调用、零写 SQLite facts 表（SensoryRing 纯内存维护，跨自然日自动清空）。
- 社交软件（微信/QQ/Telegram/Discord 等）强制折叠为「正在使用社交软件」，原始窗口标题不入缓存不入日志，
  且不触发轨道三动态共振。
- 90 秒消抖驻留门禁 + 60 分钟同语境防重 + 300 秒键鼠空闲暂停计时。
- 支持「垂帘静默」物理停表开关：开启时立即停止轮询定时器，且不再输出 ambient_note。
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal

# ---- 默认时序常量 ----
DEFAULT_POLL_INTERVAL_MS: int = 4000
DEFAULT_IDLE_THRESHOLD_SEC: float = 300.0       # 5 分钟无操作视为离席，暂停累计驻留
DEFAULT_DWELL_THRESHOLD_SEC: float = 90.0       # 90 秒连续有效活跃才认定稳定切入
DEFAULT_RESONANCE_COOLDOWN_SEC: float = 3600.0  # 同语境 60 分钟内不重复发射共振
DEFAULT_RING_MAX_ENTRIES: int = 5
DEFAULT_RING_FOCUS_SEC: float = 600.0           # 单语境累计聚焦 >= 10 分钟沉淀入环
DEFAULT_RING_SWITCH_MIN_SEC: float = 300.0      # 结束一段 >= 5 分钟专注切走时沉淀 1 条
MAX_TITLE_CHARS: int = 40

# ---- 默认进程分类表（可被 data/observer_rules.json 覆盖扩展）----
DEFAULT_SOCIAL_PROCESSES: frozenset[str] = frozenset(
    {
        "wechat.exe",
        "weixin.exe",
        "qq.exe",
        "tim.exe",
        "telegram.exe",
        "discord.exe",
    }
)

DEFAULT_BROWSER_PROCESSES: frozenset[str] = frozenset(
    {
        "msedge.exe",
        "chrome.exe",
        "firefox.exe",
        "brave.exe",
        "arc.exe",
        "vivaldi.exe",
        "opera.exe",
    }
)

DEFAULT_WORK_PROCESSES: dict[str, str] = {
    "code.exe": "VS Code",
    "cursor.exe": "Cursor",
    "pycharm64.exe": "PyCharm",
    "devenv.exe": "Visual Studio",
    "uv4.exe": "Keil",
    "stm32cubeide.exe": "STM32CubeIDE",
    "matlab.exe": "MATLAB",
    "unity.exe": "Unity",
    "blender.exe": "Blender",
    "pds.exe": "Proteus",
    "multisim.exe": "Multisim",
    "obsidian.exe": "Obsidian",
    "typora.exe": "Typora",
    "winword.exe": "Word",
    "wps.exe": "WPS",
    "sumatrapdf.exe": "PDF 阅读",
    "acrobat.exe": "PDF 阅读",
    "foxitpdfreader.exe": "PDF 阅读",
}

DEFAULT_SYSTEM_SHELL_PROCESSES: frozenset[str] = frozenset(
    {
        "shellexperiencehost.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "lockapp.exe",
        "searchapp.exe",
    }
)

DEFAULT_IGNORED_EXPLORER_TITLES: frozenset[str] = frozenset(
    {
        "",
        "program manager",
        "任务切换",
        "task switching",
        "开始",
        "start",
        "桌面",
        "desktop",
    }
)

DEFAULT_IGNORED_BROWSER_TITLES: frozenset[str] = frozenset(
    {
        "",
        "新标签页",
        "new tab",
        "扩展程序",
        "extensions",
        "设置",
        "settings",
        "历史记录",
        "history",
        "下载",
        "downloads",
        "下载内容",
        "无标题",
        "untitled",
        "about:blank",
        "inprivate",
        "无痕式窗口",
        "microsoft edge",
        "google chrome",
        "mozilla firefox",
    }
)

# 浏览器标题清洗正则
_LEADING_UNREAD_RE = re.compile(r"^\s*(?:\(\s*\d+\+?\s*\)|\[\s*\d+\+?\s*\]|（\s*\d+\+?\s*）)\s*")
_BROWSER_SUFFIX_RE = re.compile(
    r"(?:\s+和另外\s*\d+\s*个页面|\s+and\s+\d+\s+more\s+pages?)?"
    r"(?:\s*[-—–]\s*(?:个人|工作|Profile\s*\d+|InPrivate|无痕))?"
    r"\s*[-—–]\s*(?:Microsoft\u200b?\s*Edge|Google\s*Chrome|Mozilla\s*Firefox|Brave|Arc|Vivaldi|Opera)\s*$",
    re.IGNORECASE,
)
_WORK_APP_SUFFIX_RE = re.compile(
    r"\s*[-—–]\s*(?:Visual\s*Studio\s*Code|Cursor|PyCharm|Microsoft\s*Visual\s*Studio|"
    r"Keil\s*uVision\d*|STM32CubeIDE|MATLAB(?:\s+R?\d{4}[ab])?|Unity(?:\s+\d[\w.-]*)?|"
    r"Blender(?:\s+\d[\w.-]*)?|Obsidian(?:\s+v?\d[\w.-]*)?|Typora|Microsoft\s*Word|WPS\s*Office|"
    r"SumatraPDF|Adobe\s*Acrobat(?:\s*Reader)?(?:\s*\(64-bit\))?|Foxit\s*PDF\s*Reader)\s*$",
    re.IGNORECASE,
)
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*([^\\/:*?\"<>|\r\n]*)")
_VERSION_TOKEN_RE = re.compile(r"\s*(?:\(?(?:v?\d+\.\d+(?:\.\d+)?(?:[a-zA-Z0-9._-]*)?|64-bit|32-bit|Administrator)\)?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ForegroundSample:
    """单次 Win32 前台采样快照。"""

    pid: int
    process_name: str
    title: str
    idle_seconds: float = 0.0


@dataclass(frozen=True)
class ClassifiedContext:
    """清洗归类后的语境标签（绝不包含社交软件原始标题）。"""

    category: str  # social | browser | work | app
    label: str
    process_name: str


@dataclass
class SensoryEntry:
    """今日见闻环单条粗粒度印象（纯内存，无精确钟点）。"""

    label: str
    category: str
    duration_sec: float
    period: str
    updated_at: float


class ObserverRules:
    """三层进程归类与标题清洗规则（支持 data/observer_rules.json 可选覆盖）。"""

    def __init__(self, rules_path: Path | str | None = None) -> None:
        self.social_processes: set[str] = set(DEFAULT_SOCIAL_PROCESSES)
        self.browser_processes: set[str] = set(DEFAULT_BROWSER_PROCESSES)
        self.work_processes: dict[str, str] = dict(DEFAULT_WORK_PROCESSES)
        self.system_shell_processes: set[str] = set(DEFAULT_SYSTEM_SHELL_PROCESSES)
        self.ignored_browser_titles: set[str] = set(DEFAULT_IGNORED_BROWSER_TITLES)
        if rules_path is not None:
            self._load_override(Path(rules_path))

    def _load_override(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        for key, target in (
            ("social_processes", self.social_processes),
            ("browser_processes", self.browser_processes),
            ("system_shell_processes", self.system_shell_processes),
            ("ignored_browser_titles", self.ignored_browser_titles),
        ):
            vals = data.get(key)
            if isinstance(vals, list):
                target.update(str(v).strip().lower() for v in vals if str(v).strip())
        work_map = data.get("work_processes")
        if isinstance(work_map, dict):
            for k, v in work_map.items():
                ks = str(k).strip().lower()
                vs = str(v).strip()
                if ks and vs:
                    self.work_processes[ks] = vs


def _truncate(text: str, max_chars: int = MAX_TITLE_CHARS) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)].rstrip() + "…"


def clean_browser_title(raw_title: str, ignored_titles: set[str] | frozenset[str] = DEFAULT_IGNORED_BROWSER_TITLES) -> str:
    """清洗浏览器标题：去末尾浏览器后缀、去开头未读红点计数、过滤空白/新标签页，截断 <=40 字。"""
    s = (raw_title or "").replace("\u200b", "").strip()
    if not s:
        return ""
    s = _BROWSER_SUFFIX_RE.sub("", s).strip()
    # 循环剥离可能多层嵌套的未读计数前缀（如 "(3) [1] ..."）
    for _ in range(3):
        nxt = _LEADING_UNREAD_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    s = " ".join(s.split())
    if not s or s.lower() in ignored_titles:
        return ""
    return _truncate(s, MAX_TITLE_CHARS)


def clean_desktop_title(raw_title: str) -> str:
    """清洗桌面软件标题：剔除磁盘路径前缀与末尾软件名/版本号，提炼自然粗粒度主题。"""
    s = (raw_title or "").replace("\u200b", "").strip()
    if not s:
        return ""
    # 将 Windows 完整路径收缩为末级文件名/目录名
    s = _WIN_PATH_RE.sub(lambda m: m.group(1) or "", s)
    s = _WORK_APP_SUFFIX_RE.sub("", s).strip()
    s = _VERSION_TOKEN_RE.sub("", s).strip()
    s = s.strip(" -—–|·•*")
    s = " ".join(s.split())
    return _truncate(s, MAX_TITLE_CHARS)


def classify_sample(
    sample: ForegroundSample | None,
    *,
    self_pid: int,
    rules: ObserverRules | None = None,
) -> ClassifiedContext | None:
    """按三层规则归类前台采样；自身 PID、系统壳与空白浏览器页返回 None（不覆盖上一个有效语境）。"""
    if sample is None:
        return None
    if sample.pid == self_pid:
        return None

    r = rules or ObserverRules()
    proc = (sample.process_name or "").strip().lower()
    if not proc:
        return None
    if proc in r.system_shell_processes:
        return None
    if proc == "explorer.exe":
        if (sample.title or "").strip().lower() in DEFAULT_IGNORED_EXPLORER_TITLES:
            return None

    # 第一层：社交软件强制折叠，原始标题零留存
    if proc in r.social_processes:
        return ClassifiedContext(
            category="social",
            label="正在使用社交软件",
            process_name=proc,
        )

    # 第二层：浏览器直读清洗
    if proc in r.browser_processes:
        page = clean_browser_title(sample.title, r.ignored_browser_titles)
        if not page:
            return None
        return ClassifiedContext(
            category="browser",
            label=f"浏览器 · {page}",
            process_name=proc,
        )

    # 第三层：工程/文档软件
    if proc in r.work_processes:
        app_name = r.work_processes[proc]
        detail = clean_desktop_title(sample.title)
        if detail and detail.lower() != app_name.lower():
            label = _truncate(f"{app_name} · {detail}", MAX_TITLE_CHARS + 12)
        else:
            label = app_name
        return ClassifiedContext(
            category="work",
            label=label,
            process_name=proc,
        )

    # 其他带清晰标题的常规桌面软件
    detail = clean_desktop_title(sample.title)
    if not detail:
        return None
    return ClassifiedContext(
        category="app",
        label=detail,
        process_name=proc,
    )


# ---- Win32 轻量采样（零截屏、非 Windows 安全降级）----


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def _win32_idle_seconds() -> float:
    if sys.platform != "win32":
        return 0.0
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0
        now_tick = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        elapsed_ms = (now_tick - int(lii.dwTime)) & 0xFFFFFFFF
        return float(elapsed_ms) / 1000.0
    except Exception:
        return 0.0


def sample_foreground_window() -> ForegroundSample | None:
    """采样当前 Windows 前台窗口 PID、进程名、标题与键鼠空闲时长；非 Windows 返回 None。"""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None

        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        pid_val = int(pid.value)
        if pid_val <= 0:
            return None

        # 读取进程名（PROCESS_QUERY_LIMITED_INFORMATION = 0x1000）
        proc_name = ""
        hproc = kernel32.OpenProcess(0x1000, False, pid_val)
        if hproc:
            try:
                buf_len = ctypes.c_ulong(512)
                buf = ctypes.create_unicode_buffer(512)
                if kernel32.QueryFullProcessImageNameW(ctypes.c_void_p(hproc), 0, buf, ctypes.byref(buf_len)):
                    proc_name = os.path.basename(buf.value).lower()
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(hproc))

        # 读取窗口标题
        title = ""
        tlen = int(user32.GetWindowTextLengthW(ctypes.c_void_p(hwnd)))
        if tlen > 0:
            tbuf = ctypes.create_unicode_buffer(min(tlen + 1, 512))
            user32.GetWindowTextW(ctypes.c_void_p(hwnd), tbuf, len(tbuf))
            title = tbuf.value

        idle_sec = _win32_idle_seconds()
        return ForegroundSample(pid=pid_val, process_name=proc_name, title=title, idle_seconds=idle_sec)
    except Exception:
        return None


# ---- 今日见闻环（SensoryRing：纯内存、上限 5 条、跨自然日自动清空）----


def _local_dt(now_epoch: float, tz: tzinfo | None = None) -> datetime:
    if tz is not None:
        return datetime.fromtimestamp(now_epoch, tz=tz)
    return datetime.fromtimestamp(now_epoch).astimezone()


def _period_label(dt: datetime) -> str:
    h = dt.hour
    if h < 5:
        return "凌晨"
    if h < 8:
        return "清晨"
    if h < 12:
        return "上午"
    if h < 14:
        return "中午"
    if h < 18:
        return "下午"
    if h < 23:
        return "晚上"
    return "夜里"


def _rough_duration_phrase(seconds: float) -> str:
    mins = seconds / 60.0
    if mins < 15.0:
        return "一会儿"
    if mins < 25.0:
        return "十几分钟"
    if mins < 45.0:
        return "约半小时"
    if mins < 75.0:
        return "近一小时"
    if mins < 110.0:
        return "一个多小时"
    return "两三个小时"


class SensoryRing:
    """今日见闻环：纯内存保存同自然日内最多 5 条粗粒度活动印象，绝不写入 SQLite facts。"""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_RING_MAX_ENTRIES,
        local_tz: tzinfo | None = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.local_tz = local_tz
        self._active_date: date | None = None
        self._entries: list[SensoryEntry] = []

    def _ensure_same_day(self, now_epoch: float) -> None:
        today = _local_dt(now_epoch, self.local_tz).date()
        if self._active_date is not None and self._active_date != today:
            self._entries.clear()
        self._active_date = today

    def record(self, label: str, category: str, duration_sec: float, now_epoch: float) -> None:
        """沉淀或合并一条粗粒度活动印象（同标签合并时长，超过上限自动淘汰最旧）。"""
        clean_label = str(label or "").strip()
        if not clean_label or duration_sec <= 0.0:
            return
        self._ensure_same_day(now_epoch)
        period = _period_label(_local_dt(now_epoch, self.local_tz))

        for idx, item in enumerate(self._entries):
            if item.label == clean_label and item.category == category:
                item.duration_sec = max(item.duration_sec, duration_sec)
                item.period = period
                item.updated_at = now_epoch
                # 移至末尾保持时间序
                self._entries.append(self._entries.pop(idx))
                return

        self._entries.append(
            SensoryEntry(
                label=clean_label,
                category=category,
                duration_sec=float(duration_sec),
                period=period,
                updated_at=now_epoch,
            )
        )
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]

    def entries(self, now_epoch: float | None = None) -> list[SensoryEntry]:
        if now_epoch is not None:
            self._ensure_same_day(now_epoch)
        return list(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def format_ambient_note(self, now_epoch: float | None = None) -> str | None:
        """输出 1~2 句无精确钟点刻度的自然体感（空环返回 None）。"""
        ts = time.time() if now_epoch is None else now_epoch
        self._ensure_same_day(ts)
        if not self._entries:
            return None

        clauses: list[str] = []
        recent = self._entries[-4:]
        for idx, e in enumerate(recent):
            dur = _rough_duration_phrase(e.duration_sec)
            if idx == 0:
                prefix = e.period
            elif idx == len(recent) - 1 and (ts - e.updated_at) <= 20 * 60.0:
                prefix = "刚才"
            else:
                prefix = "随后"

            if e.category == "social":
                clauses.append(f"{prefix}用了{dur}社交软件")
            elif e.category == "browser":
                topic = e.label.replace("浏览器 · ", "", 1).strip()
                if topic:
                    clauses.append(f"{prefix}在浏览器看了{dur}「{topic}」")
                else:
                    clauses.append(f"{prefix}在浏览器查了{dur}资料")
            else:
                clauses.append(f"{prefix}在「{e.label}」忙了{dur}")

        return "，".join(clauses) + "。"


# ---- 桌面旁观器（QObject + QTimer 4s 轮询）----


class DesktopObserver(QObject):
    """桌面旁观器：负责轻量采样、90s 消抖、60m 防重共振、SensoryRing 沉淀与垂帘总开关。"""

    context_stabilized = Signal(str, str)  # (topic_label, category)
    state_changed = Signal(dict)           # 给透视抽屉刷新的只读快照

    def __init__(
        self,
        *,
        poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
        idle_threshold_sec: float = DEFAULT_IDLE_THRESHOLD_SEC,
        dwell_threshold_sec: float = DEFAULT_DWELL_THRESHOLD_SEC,
        resonance_cooldown_sec: float = DEFAULT_RESONANCE_COOLDOWN_SEC,
        ring_focus_sec: float = DEFAULT_RING_FOCUS_SEC,
        ring_switch_min_sec: float = DEFAULT_RING_SWITCH_MIN_SEC,
        rules_path: Path | str | None = None,
        sampler_fn: Callable[[], ForegroundSample | None] | None = None,
        now_fn: Callable[[], float] | None = None,
        self_pid: int | None = None,
        local_tz: tzinfo | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.poll_interval_ms = max(200, int(poll_interval_ms))
        self.idle_threshold_sec = float(idle_threshold_sec)
        self.dwell_threshold_sec = float(dwell_threshold_sec)
        self.resonance_cooldown_sec = float(resonance_cooldown_sec)
        self.ring_focus_sec = float(ring_focus_sec)
        self.ring_switch_min_sec = float(ring_switch_min_sec)
        self.rules = ObserverRules(rules_path)
        self._sampler_fn = sampler_fn or sample_foreground_window
        self._now_fn = now_fn or time.time
        self._self_pid = os.getpid() if self_pid is None else int(self_pid)
        self.local_tz = local_tz

        self.ring = SensoryRing(max_entries=DEFAULT_RING_MAX_ENTRIES, local_tz=local_tz)
        self._curtained: bool = False
        self._started: bool = False
        self._idle_paused: bool = False

        self._current_ctx: ClassifiedContext | None = None
        self._dwell_sec: float = 0.0
        self._last_poll_ts: float | None = None
        self._current_committed_to_ring: bool = False
        self._last_emitted_at: dict[str, float] = {}

        self._timer = QTimer(self)
        self._timer.setInterval(self.poll_interval_ms)
        self._timer.timeout.connect(self.poll_once)

    @property
    def is_curtained(self) -> bool:
        return self._curtained

    @property
    def is_polling(self) -> bool:
        return self._timer.isActive()

    @property
    def current_context(self) -> ClassifiedContext | None:
        return self._current_ctx

    def start(self) -> None:
        self._started = True
        if not self._curtained and not self._timer.isActive():
            self._last_poll_ts = self._now_fn()
            self._timer.start()
        self._emit_state()

    def stop(self) -> None:
        self._started = False
        self._timer.stop()
        self._last_poll_ts = None

    def set_curtained(self, curtained: bool) -> None:
        """物理总开关：开启「垂帘静默」立即停表，关闭时恢复轮询。"""
        flag = bool(curtained)
        if flag == self._curtained:
            return
        self._curtained = flag
        if self._curtained:
            self._timer.stop()
            self._last_poll_ts = None
            self._idle_paused = False
        else:
            if self._started:
                self._last_poll_ts = self._now_fn()
                self._timer.start()
        self._emit_state()

    def clear_ring(self) -> None:
        self.ring.clear()
        self._current_committed_to_ring = False
        self._emit_state()

    def get_ambient_note(self) -> str | None:
        """垂帘态恒返回 None；旁观态返回自然体感底色。"""
        if self._curtained:
            return None
        return self.ring.format_ambient_note(self._now_fn())

    def snapshot(self) -> dict[str, Any]:
        now = self._now_fn()
        entries = self.ring.entries(now)
        return {
            "curtained": self._curtained,
            "status_text": "已垂帘" if self._curtained else ("离席暂停" if self._idle_paused else "旁观中"),
            "current_label": "—" if self._curtained or self._current_ctx is None else self._current_ctx.label,
            "current_category": "" if self._curtained or self._current_ctx is None else self._current_ctx.category,
            "dwell_sec": round(self._dwell_sec, 1) if not self._curtained else 0.0,
            "ring_entries": [
                {
                    "label": e.label,
                    "category": e.category,
                    "period": e.period,
                    "duration_phrase": _rough_duration_phrase(e.duration_sec),
                }
                for e in entries
            ],
            "ambient_note": self.get_ambient_note() or "",
        }

    def _emit_state(self) -> None:
        self.state_changed.emit(self.snapshot())

    def poll_once(self) -> None:
        """执行一次单步采样（供 QTimer 与单元测试同步驱动）。"""
        if self._curtained:
            return

        now = self._now_fn()
        if self._last_poll_ts is None:
            dt = 0.0
        else:
            dt = max(0.0, now - self._last_poll_ts)
        self._last_poll_ts = now

        sample = self._sampler_fn()
        if sample is None:
            return

        # 键鼠空闲 > 300s：视为离席，暂停累计驻留时长，不覆盖上一个有效语境
        if sample.idle_seconds > self.idle_threshold_sec:
            if not self._idle_paused:
                self._idle_paused = True
                self._emit_state()
            return

        if self._idle_paused:
            self._idle_paused = False

        ctx = classify_sample(sample, self_pid=self._self_pid, rules=self.rules)
        if ctx is None:
            # 本应用自身、系统壳、空白浏览器标签：直接跳过，不覆盖上一个有效语境
            return

        if self._current_ctx is not None and ctx.label == self._current_ctx.label:
            self._dwell_sec += dt
        else:
            # 切走前若上一个语境已达较长专注时长，沉淀 1 条到今日见闻环
            if self._current_ctx is not None and self._dwell_sec >= self.ring_switch_min_sec:
                self.ring.record(
                    self._current_ctx.label,
                    self._current_ctx.category,
                    self._dwell_sec,
                    now,
                )
            self._current_ctx = ctx
            self._dwell_sec = 0.0
            self._current_committed_to_ring = False

        # 同一语境累计聚焦 >= 10 分钟，实时沉淀/更新见闻环
        if self._current_ctx is not None and self._dwell_sec >= self.ring_focus_sec:
            self.ring.record(
                self._current_ctx.label,
                self._current_ctx.category,
                self._dwell_sec,
                now,
            )
            self._current_committed_to_ring = True

        # 90s 消抖驻留门禁 + 60m 防重：仅 work / browser / app 发射动态共振，social 不触发
        if (
            self._current_ctx is not None
            and self._dwell_sec >= self.dwell_threshold_sec
            and self._current_ctx.category in ("work", "browser", "app")
        ):
            last_emitted = self._last_emitted_at.get(self._current_ctx.label)
            if last_emitted is None or (now - last_emitted) >= self.resonance_cooldown_sec:
                self._last_emitted_at[self._current_ctx.label] = now
                self.context_stabilized.emit(self._current_ctx.label, self._current_ctx.category)

        self._emit_state()
