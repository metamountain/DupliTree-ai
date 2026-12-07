"""Render duplitree/assets/logo.png into a multi-size Windows icon."""
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage

SIZES = (16, 24, 32, 48, 64, 128, 256)


def png_bytes(img: QImage, size: int) -> bytes:
    scaled = img.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    scaled.save(buf, "PNG")
    return bytes(buf.data())


def write_ico(src: Path, dst: Path) -> None:
    # ICO container with embedded PNG frames (supported since Windows Vista).
    img = QImage(str(src))
    if img.isNull():
        raise SystemExit(f"cannot read {src}")
    frames = [(s, png_bytes(img, s)) for s in SIZES]
    header = (0).to_bytes(2, "little") + (1).to_bytes(2, "little") + len(frames).to_bytes(2, "little")
    offset = 6 + 16 * len(frames)
    entries, blobs = b"", b""
    for size, data in frames:
        dim = 0 if size >= 256 else size
        entries += bytes([dim, dim, 0, 0]) + (1).to_bytes(2, "little") + (32).to_bytes(2, "little")
        entries += len(data).to_bytes(4, "little") + offset.to_bytes(4, "little")
        offset += len(data)
        blobs += data
    dst.write_bytes(header + entries + blobs)


if __name__ == "__main__":
    app = QGuiApplication(sys.argv[:1])
    write_ico(Path(sys.argv[1]), Path(sys.argv[2]))
