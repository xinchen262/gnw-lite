"""对话图片附件本地持久化管理（随数据库目录落盘，不丢图）。"""
from __future__ import annotations

import base64
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QColor, QImage, QPainter

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
)
MAX_ATTACHMENTS_PER_MESSAGE: int = 6


def is_image_path(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS


def media_dir_for_db(db_path: str | Path) -> Path:
    db = Path(db_path)
    d = db.parent / f"{db.stem}_media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _unique_name(suffix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = uuid.uuid4().hex[:8]
    ext = suffix.lower() if suffix.startswith(".") else f".{suffix.lower()}"
    return f"img_{stamp}_{token}{ext}"


def save_qimage(db_path: str | Path, image: QImage, name_hint: str = "粘贴图片.png") -> dict[str, Any] | None:
    """将剪贴板 QImage 持久化为 PNG 文件，返回可写入 meta_json 的附件描述。"""
    if image.isNull():
        return None
    db = Path(db_path)
    mdir = media_dir_for_db(db)
    filename = _unique_name(".png")
    dest = mdir / filename
    if not image.save(str(dest), "PNG"):
        return None
    rel = dest.relative_to(db.parent).as_posix()
    return {
        "path": rel,
        "abs_path": str(dest),
        "name": name_hint,
        "width": int(image.width()),
        "height": int(image.height()),
    }


def import_image_file(db_path: str | Path, src_path: str | Path) -> dict[str, Any] | None:
    """校验并复制外部图片文件到对话媒体目录，防止原文件移动/删除导致丢图。"""
    src = Path(src_path)
    if not is_image_path(src):
        return None
    img = QImage(str(src))
    if img.isNull():
        return None
    db = Path(db_path)
    mdir = media_dir_for_db(db)
    ext = src.suffix.lower()
    dest = mdir / _unique_name(ext)
    shutil.copy2(src, dest)
    rel = dest.relative_to(db.parent).as_posix()
    return {
        "path": rel,
        "abs_path": str(dest),
        "name": src.name,
        "width": int(img.width()),
        "height": int(img.height()),
    }


def resolve_attachment(db_path: str | Path, att: dict[str, Any]) -> dict[str, Any]:
    """将持久化相对路径解析为当前可用的绝对路径。"""
    db = Path(db_path)
    out = dict(att)
    rel = str(out.get("path") or "")
    abs_raw = str(out.get("abs_path") or "")
    resolved: Path | None = None
    if rel:
        cand = db.parent / rel
        if cand.exists():
            resolved = cand
    if resolved is None and abs_raw:
        cand2 = Path(abs_raw)
        if cand2.exists():
            resolved = cand2
    out["abs_path"] = str(resolved) if resolved is not None else abs_raw
    out["exists"] = resolved is not None
    return out


def strip_for_storage(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """落库时仅保存相对路径与元数据，不写入本机临时字段。"""
    cleaned: list[dict[str, Any]] = []
    for att in attachments:
        cleaned.append(
            {
                "path": str(att.get("path", "")),
                "name": str(att.get("name", "图片")),
                "width": int(att.get("width") or 0),
                "height": int(att.get("height") or 0),
            }
        )
    return cleaned


def encode_image_for_llm(
    path: str | Path,
    *,
    max_edge: int = 1536,
    jpeg_quality: int = 85,
) -> str | None:
    """将本地图片按长边上限缩放并压缩为 JPEG data URL，供多模态 API 直传（不改本地原图）。"""
    p = Path(path)
    if not p.exists():
        return None
    img = QImage(str(p))
    if img.isNull():
        return None

    w, h = img.width(), img.height()
    if max(w, h) > max_edge:
        img = img.scaled(
            max_edge,
            max_edge,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    # 若原图带透明通道，先合成到白底上再转 JPEG，避免透明区域变黑
    if img.hasAlphaChannel():
        canvas = QImage(img.size(), QImage.Format.Format_RGB32)
        canvas.fill(QColor(255, 255, 255))
        painter = QPainter(canvas)
        painter.drawImage(0, 0, img)
        painter.end()
        img = canvas

    buf_bytes = QByteArray()
    qbuf = QBuffer(buf_bytes)
    qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = img.save(qbuf, "JPEG", jpeg_quality)
    qbuf.close()
    if not ok or buf_bytes.isEmpty():
        return None
    b64 = base64.b64encode(bytes(buf_bytes)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
