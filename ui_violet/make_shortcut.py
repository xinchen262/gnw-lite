"""生成「薇尔莉特 · 自动手记书房」Windows 桌面快捷方式（纯 ctypes，无第三方依赖）。"""
from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, byref, c_int, c_long, c_void_p, c_wchar_p, wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = r"D:\miniconda\envs\factory_tool\pythonw.exe"
LAUNCHER = str(ROOT / "ui_violet" / "launch_violet.pyw")
WORKDIR = str(ROOT)
ICON = str(ROOT / "assets" / "gnw_a.ico")


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _make_guid(text: str) -> GUID:
    g = GUID()
    hr = ctypes.windll.ole32.CLSIDFromString(c_wchar_p(text), byref(g))
    if hr != 0:
        raise OSError(f"CLSIDFromString failed: {hr}")
    return g


def _method(ptr: c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    return proto(vtbl[index])


def create_lnk(out_path: Path, args: str, description: str) -> None:
    ole32 = ctypes.windll.ole32
    ole32.CoInitialize(None)

    clsid_shell_link = _make_guid("{00021401-0000-0000-C000-000000000046}")
    iid_shell_link = _make_guid("{000214F9-0000-0000-C000-000000000046}")
    iid_persist_file = _make_guid("{0000010B-0000-0000-C000-000000000046}")

    p_unknown = c_void_p()
    hr = ole32.CoCreateInstance(
        byref(clsid_shell_link),
        None,
        1,
        byref(iid_shell_link),
        byref(p_unknown),
    )
    if hr != 0:
        ole32.CoUninitialize()
        raise OSError(f"CoCreateInstance failed: 0x{hr & 0xFFFFFFFF:08X}")

    try:
        # IShellLinkW: 7 SetDescription, 9 SetWorkingDirectory, 11 SetArguments, 17 SetIconLocation, 20 SetPath
        _method(p_unknown, 20, c_long, c_wchar_p, c_int)(p_unknown, TARGET, 0)
        _method(p_unknown, 11, c_long, c_wchar_p)(p_unknown, args)
        _method(p_unknown, 9, c_long, c_wchar_p)(p_unknown, WORKDIR)
        _method(p_unknown, 7, c_long, c_wchar_p)(p_unknown, description)
        if Path(ICON).exists():
            _method(p_unknown, 17, c_long, c_wchar_p, c_int)(p_unknown, ICON, 0)

        p_persist = c_void_p()
        hr = _method(p_unknown, 0, c_long, POINTER(GUID), POINTER(c_void_p))(
            p_unknown, byref(iid_persist_file), byref(p_persist)
        )
        if hr != 0 or not p_persist:
            raise OSError(f"QueryInterface(IPersistFile) failed: 0x{hr & 0xFFFFFFFF:08X}")

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            hr = _method(p_persist, 6, c_long, c_wchar_p, c_int)(p_persist, str(out_path), 1)
            if hr != 0:
                raise OSError(f"IPersistFile::Save failed: 0x{hr & 0xFFFFFFFF:08X}")
        finally:
            _method(p_persist, 2, ctypes.c_ulong)(p_persist)
    finally:
        _method(p_unknown, 2, ctypes.c_ulong)(p_unknown)
        ole32.CoUninitialize()


def _detect_desktop() -> Path:
    home = Path(os.environ.get("USERPROFILE", str(Path.home())))
    onedrive_desktop = home / "OneDrive" / "Desktop"
    if onedrive_desktop.is_dir():
        return onedrive_desktop
    return home / "Desktop"


def main() -> None:
    desktop = _detect_desktop()
    shortcuts = [
        (
            "薇尔莉特·手记书房.lnk",
            f'"{LAUNCHER}"',
            "薇尔莉特 · 自动手记书房（GNW-Lite v1.5.3）",
        ),
        (
            "薇尔莉特·手记书房（演示）.lnk",
            f'"{LAUNCHER}" --mock',
            "薇尔莉特 · 自动手记书房（离线演示模式）",
        ),
    ]
    for name, args, desc in shortcuts:
        for base in (desktop, ROOT / "ui_violet"):
            out = base / name
            create_lnk(out, args, desc)
            print(f"OK -> {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
