"""Getting a picture ready to send to a vision model.

llama.cpp decodes pictures with ``stb_image`` (JPEG, PNG, BMP, GIF, TGA), which cannot read WebP, ignores EXIF rotation and
turns a large photo into many tokens. So a picture is read here with Qt, turned upright and, unless it is already a modest
PNG or JPEG, scaled down and written again as PNG (when it has transparency) or JPEG. The result is what gets stored (see
``gui.media``) and sent; the original file is never changed.
"""
from __future__ import annotations

import base64
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage, QImageIOHandler, QImageReader

MAX_SIDE = 1568            # the long side, in pixels; larger pictures are scaled down (more detail than this rarely helps a local model)
KEEP_BYTES = 2_000_000     # a PNG or JPEG already within MAX_SIDE and this size is sent as it is
MAX_PICTURES = 6           # at most this many pictures on one message


def _raster_format(data: bytes) -> str:
    """Which of the accepted picture formats ``data`` starts like, else "". The content decides, never the name: left
    to itself Qt would also decode SVG, which can pull in other files from anywhere on the computer."""
    for start, name in ((b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"GIF87a", "gif"), (b"GIF89a", "gif"), (b"BM", "bmp")):
        if data.startswith(start): return name
    return "webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else ""


def _encode(image: QImage) -> tuple[bytes, str]:
    buffer = QBuffer(); buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if image.hasAlphaChannel():
        image.save(buffer, "PNG"); return bytes(buffer.data()), "png"
    image.convertToFormat(QImage.Format.Format_RGB888).save(buffer, "JPEG", 90)
    return bytes(buffer.data()), "jpg"


def picture_url(picture: dict) -> str:
    """A loaded picture as the ``data:`` URL a model is sent."""
    mime = "image/png" if picture["extension"] == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(picture["data"]).decode("ascii")


def load_picture(source: str | QImage) -> dict:
    """Read a picture from a file path or a QImage (pasted from the clipboard).

    Returns ``{"data": bytes, "extension": str, "name": str, "width": int, "height": int, "image": QImage}`` where ``image``
    is the picture as sent (for the thumbnail). Raises ValueError, with words a person can read, for anything that is not a picture.
    """
    keep, kept_as, name = None, "", "pasted picture"
    if isinstance(source, QImage):
        image = source
    else:
        path = Path(source)
        name = path.name
        try: data = path.read_bytes()
        except OSError as error: raise ValueError(f"Could not read {name}: {error.strerror or error}") from error
        found = _raster_format(data[:16])
        if not found: raise ValueError(f"{name} is not a picture this app can read. PNG, JPEG, GIF, BMP and WebP work.")
        buffer = QBuffer(); buffer.setData(data); buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        reader = QImageReader(buffer, found.encode()); reader.setAutoDetectImageFormat(False); reader.setDecideFormatFromContent(False)
        reader.setAutoTransform(True)
        upright = reader.transformation() == QImageIOHandler.Transformation.TransformationNone
        image = reader.read()
        if image.isNull(): raise ValueError(f"{name} is not a picture this app can read ({reader.errorString() or 'unknown format'}).")
        if found in ("png", "jpeg") and upright and len(data) <= KEEP_BYTES and max(image.width(), image.height()) <= MAX_SIDE:
            keep, kept_as = data, "jpg" if found == "jpeg" else "png"
    if image.isNull(): raise ValueError("That is not a picture.")
    if keep is not None:
        return {"data": keep, "extension": kept_as, "name": name,
                "width": image.width(), "height": image.height(), "image": image}
    if max(image.width(), image.height()) > MAX_SIDE:
        from PySide6.QtCore import Qt
        image = image.scaled(MAX_SIDE, MAX_SIDE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    data, extension = _encode(image)
    return {"data": data, "extension": extension, "name": name, "width": image.width(), "height": image.height(), "image": image}
