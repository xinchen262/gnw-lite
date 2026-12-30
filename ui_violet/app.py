"""「薇尔莉特 · 自动手记书房」桌面客户端入口。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication, QIcon, QPixmap
from PySide6.QtWidgets import QApplication

from ui_violet.controller import StudyController
from ui_violet.main_window import MainWindow
from ui_violet.mock_script import DemoRunner
from ui_violet.single_instance import SingleInstanceGuard, make_instance_key


def _parse_size(raw: str) -> tuple[int, int]:
    try:
        w_s, h_s = raw.lower().split("x", 1)
        return max(1120, int(w_s)), max(640, int(h_s))
    except Exception:
        return 1600, 900


def _cleanup_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        target = Path(f"{db_path}{suffix}")
        if target.exists():
            target.unlink()


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="薇尔莉特 · 自动手记书房桌面客户端")
    parser.add_argument("--mock", action="store_true", help="离线视觉与交互演示模式（零网络请求）")
    parser.add_argument("--db", default=None, help="SQLite 数据库路径")
    parser.add_argument(
        "--scorer",
        choices=["auto", "lexical", "embedding", "rerank"],
        default="auto",
        help="检索打分模式",
    )
    parser.add_argument("--bg", default="ui_violet/assets/bg_study.jpg", help="书房背景原图路径")
    parser.add_argument("--tick-interval", type=int, default=60, help="定时巡检间隔秒数（0 表示关闭）")
    parser.add_argument("--session", default="default", help="会话 ID")
    parser.add_argument(
        "--model",
        default=os.getenv("GNW_LLM_MODEL") or "deepseek-flash",
        help="对话模型名称（默认 deepseek-flash）",
    )
    parser.add_argument("--base-url", default="", help="兼容 OpenAI 接口的自定义 Base URL")
    parser.add_argument("--size", default="1600x900", help="初始窗口尺寸 WxH")
    parser.add_argument("--no-demo", action="store_true", help="mock 模式下不自动播放演示序列")
    parser.add_argument("--perspective", action="store_true", help="启动时即开启透视显示")
    parser.add_argument("--screenshot", default=None, help="无头抓取窗口截图保存到指定路径后退出")
    parser.add_argument(
        "--test-bubble",
        action="store_true",
        help="离线浮笺手感测试模式：停驻系统托盘，延迟 2s 弹「顺口一提」、再隔 2s 堆叠「时间到了」（零网络/不写生产库）",
    )
    return parser


def _render_to_file(win: MainWindow, width: int, height: int, dpr: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    win.resize(width, height)
    QApplication.processEvents()
    pix = QPixmap(int(round(width * dpr)), int(round(height * dpr)))
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    win.render(pix)
    pix.save(str(out_path))


def main(argv: list[str] | None = None) -> int:
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    is_test_bubble = bool(args.test_bubble)
    explicit_db = args.db is not None
    if is_test_bubble and not explicit_db:
        db_path = PROJECT_ROOT / "data" / "ui_violet_test_bubble.db"
        _cleanup_sqlite_files(db_path)
    elif args.mock and not explicit_db:
        db_path = PROJECT_ROOT / "data" / "ui_violet_mock.db"
        _cleanup_sqlite_files(db_path)
    else:
        db_path = _resolve_path(args.db or "data/live_v153.db")

    bg_path = _resolve_path(args.bg)

    scorer = args.scorer
    if args.mock or is_test_bubble:
        if scorer != "lexical" and args.mock:
            print("[mock] 离线演示模式强制使用 lexical（零网络请求）", file=sys.stderr)
        scorer = "lexical"

    run_demo = bool(args.mock and not args.no_demo and not is_test_bubble)
    is_screenshot = bool(args.screenshot)
    tick_interval = 0 if (run_demo or is_screenshot or is_test_bubble) else max(0, int(args.tick_interval))

    cfg = {
        "mode": "mock" if (args.mock or is_test_bubble) else "openai",
        "db": str(db_path),
        "scorer": scorer,
        "session": args.session,
        "model": args.model,
        "base_url": args.base_url,
        "tick_interval": tick_interval,
        "tick_enabled": tick_interval > 0,
        "seed_demo": bool(args.mock and not is_test_bubble),
        "perspective": bool(args.perspective),
        "tray_enabled": not is_screenshot,
        "debug_tray_items": bool(args.mock or is_test_bubble),
        "observer_enabled": not (is_screenshot or is_test_bubble or args.mock),
    }

    app = QApplication.instance() or QApplication(sys.argv[:1])
    if not is_screenshot:
        app.setQuitOnLastWindowClosed(False)

    # 常规桌面模式启用单实例守护：二次双击快捷方式时直接唤起托盘中的已有书房，不再多开进程
    instance_guard: SingleInstanceGuard | None = None
    if not (is_screenshot or is_test_bubble or args.mock):
        instance_guard = SingleInstanceGuard(make_instance_key(db_path, args.session), parent=app)
        if not instance_guard.try_acquire_or_wake():
            return 0
        app.aboutToQuit.connect(instance_guard.release)

    ico_path = PROJECT_ROOT / "assets" / "gnw_a.ico"
    if ico_path.exists():
        app.setWindowIcon(QIcon(str(ico_path)))

    ctrl = StudyController(cfg)
    win = MainWindow(ctrl, cfg, bg_path=bg_path)
    if instance_guard is not None:
        instance_guard.wake_requested.connect(lambda: win.restore_from_tray())
    win_w, win_h = _parse_size(args.size)

    if is_screenshot:
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)

    win.resize(win_w, win_h)
    if is_test_bubble:
        print(
            "[test-bubble] 书房已停驻系统托盘（不连真实模型、不写生产库）。"
            "2 秒后弹出「顺口一提」，4 秒后堆叠弹出「时间到了」；右键托盘图标选「退出」可结束。",
            flush=True,
        )
        QTimer.singleShot(2000, lambda: win.show_test_floating_note("background"))
        QTimer.singleShot(4000, lambda: win.show_test_floating_note("alarm"))
    else:
        win.show()
    ctrl.start()

    demo_runner: DemoRunner | None = None
    if run_demo:
        demo_runner = DemoRunner(win, ctrl, parent=win)
        # 等待初始快照落定后再开始自动演示
        boot_started = {"done": False}

        def _start_once(_snap):
            if not boot_started["done"]:
                boot_started["done"] = True
                demo_runner.start()

        ctrl.snapshot_ready.connect(_start_once)

    if is_screenshot:
        shot_target = _resolve_path(args.screenshot)
        shots_dir = PROJECT_ROOT / "data" / "ui_violet_shots"

        def _capture_and_quit() -> None:
            def _do_capture() -> None:
                QApplication.processEvents()
                _render_to_file(win, win_w, win_h, 1.0, shot_target)
                _render_to_file(win, win_w, win_h, 1.5, shots_dir / "shot_150dpi.png")
                _render_to_file(win, 1280, 720, 1.0, shots_dir / "shot_1280x720.png")
                _render_to_file(win, 2560, 1440, 1.0, shots_dir / "shot_2560x1440.png")

                win.resize(1600, 900)
                win.set_perspective_mode(True)
                win.open_drawer("perspective")
                win.persp_drawer._anim.stop()
                win.persp_drawer.reposition(1600, 900)
                QApplication.processEvents()
                _render_to_file(win, 1600, 900, 1.0, shots_dir / "shot_perspective.png")

                ctrl.shutdown()
                app.quit()

            QTimer.singleShot(800, _do_capture)

        if demo_runner is not None:
            demo_runner.finished.connect(_capture_and_quit)
        else:
            snap_done = {"done": False}

            def _on_first_snap(_snap):
                if not snap_done["done"]:
                    snap_done["done"] = True
                    _capture_and_quit()

            ctrl.snapshot_ready.connect(_on_first_snap)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
