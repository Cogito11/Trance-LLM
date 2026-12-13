"""Getting a picture ready to send to a vision model.

llama.cpp decodes pictures with ``stb_image`` (JPEG, PNG, BMP, GIF, TGA), which cannot read WebP, ignores EXIF rotation and
turns a large photo into many tokens. So a picture is read here with Qt, turned upright and, unless it is already a modest
PNG or JPEG, scaled down and written again as PNG (when it has transparency) or JPEG. The result is what gets stored (see
``gui.media``) and sent; the original file is never changed.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage, QImageIOHandler, QImageReader

MAX_SIDE = 1568            # the long side, in pixels; larger pictures are scaled down (more detail than this rarely helps a local model)
KEEP_BYTES = 2_000_000     # a PNG or JPEG already within MAX_SIDE and this size is sent as it is
MAX_PICTURES = 6           # at most this many pictures on one message
_KEEP_AS_IS = (".png", ".jpg", ".jpeg")


def _encode(image: QImage) -> tuple[bytes, str]:
    buffer = QBuffer(); buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if image.hasAlphaChannel():
        image.save(buffer, "PNG"); return bytes(buffer.data()), "png"
    image.convertToFormat(QImage.Format.Format_RGB888).save(buffer, "JPEG", 90)
    return bytes(buffer.data()), "jpg"


def load_picture(source: str | QImage) -> dict:
    """Read a picture from a file path or a QImage (pasted from the clipboard).

    Returns ``{"data": bytes, "extension": str, "name": str, "width": int, "height": int, "image": QImage}`` where ``image``
    is the picture as sent (for the thumbnail). Raises ValueError, with words a person can read, for anything that is not a picture.
    """
    keep, name, size = None, "pasted picture", 0
    if isinstance(source, QImage):
        image = source
    else:
        path = Path(source)
        name = path.name
        reader = QImageReader(str(path)); reader.setAutoTransform(True)
        upright = reader.transformation() == QImageIOHandler.Transformation.TransformationNone
        image = reader.read()
        if image.isNull(): raise ValueError(f"{name} is not a picture this app can read ({reader.errorString() or 'unknown format'}).")
        try: size = path.stat().st_size
        except OSError: size = 0
        if path.suffix.lower() in _KEEP_AS_IS and upright and 0 < size <= KEEP_BYTES and max(image.width(), image.height()) <= MAX_SIDE:
            keep = path.read_bytes()
    if image.isNull(): raise ValueError("That is not a picture.")
    if keep is not None:
        return {"data": keep, "extension": "jpg" if path.suffix.lower() in (".jpg", ".jpeg") else "png", "name": name,
                "width": image.width(), "height": image.height(), "image": image}
    if max(image.width(), image.height()) > MAX_SIDE:
        from PySide6.QtCore import Qt
        image = image.scaled(MAX_SIDE, MAX_SIDE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    data, extension = _encode(image)
    return {"data": data, "extension": extension, "name": name, "width": image.width(), "height": image.height(), "image": image}
