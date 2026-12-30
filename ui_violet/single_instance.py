"""单实例守护（QLocalServer / QLocalSocket）：防止重复启动出现多个托盘图标，二次启动自动唤起已有窗口。"""
from __future__ import annotations

import ctypes
import hashlib
import sys
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket


def make_instance_key(db_path: Path | str, session: str = "default") -> str:
    """按数据库路径与会话 ID 生成稳定的本机单实例通道名。"""
    resolved = str(Path(db_path).resolve()).lower()
    raw = f"{resolved}::{session}".encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:12]
    return f"gnw_violet_study_{digest}"


def _allow_any_foreground_window() -> None:
    """Windows 下由二次启动的前台进程放行焦点权限，确保后台主窗可稳定置顶。"""
    if sys.platform != "win32":
        return
    try:
        # ASFW_ANY = 0xFFFFFFFF (-1)
        ctypes.windll.user32.AllowSetForegroundWindow(ctypes.c_uint(0xFFFFFFFF))
    except Exception:
        pass


class SingleInstanceGuard(QObject):
    """基于 Qt LocalSocket 的单实例守护器。"""

    wake_requested = Signal()

    def __init__(self, key: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.key = str(key).strip()
        self._server: QLocalServer | None = None

    def try_acquire_or_wake(self, timeout_ms: int = 400) -> bool:
        """
        尝试获取主实例锁：
        - 若已有主实例在运行：向其发送 SHOW 唤醒指令并返回 False（本进程应直接退出）；
        - 若无运行中主实例：清理可能残留的陈旧管道、启动监听并返回 True。
        """
        probe = QLocalSocket()
        probe.connectToServer(self.key)
        if probe.waitForConnected(timeout_ms):
            _allow_any_foreground_window()
            probe.write(b"SHOW\n")
            probe.flush()
            probe.waitForBytesWritten(timeout_ms)
            probe.disconnectFromServer()
            return False

        # 连接失败：可能无实例或上次异常崩溃遗留陈旧管道
        QLocalServer.removeServer(self.key)
        server = QLocalServer(self)
        if not server.listen(self.key):
            # 极少数并发竞争下再尝试唤醒一次
            retry = QLocalSocket()
            retry.connectToServer(self.key)
            if retry.waitForConnected(timeout_ms):
                _allow_any_foreground_window()
                retry.write(b"SHOW\n")
                retry.flush()
                retry.waitForBytesWritten(timeout_ms)
                retry.disconnectFromServer()
                return False
            return True

        server.newConnection.connect(self._on_new_connection)
        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(200)
            payload = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip().upper()
            sock.disconnectFromServer()
            sock.deleteLater()
            if not payload or "SHOW" in payload:
                self.wake_requested.emit()

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None
        QLocalServer.removeServer(self.key)
