"""Image loading helpers: decode, fix orientation, read capture time, make thumbnails."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()  # iPhones shoot HEIC and Pillow can't open it alone

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}

# EXIF tag ids
_DATETIME_ORIGINAL = 36867
_DATETIME = 306
_EXIF_IFD = 0x8769


def list_images(folder: str | Path) -> list[Path]:
    """All image files under a folder, sorted for stable ids."""
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def load_rgb(path: str | Path, max_side: int | None = None) -> Image.Image:
    """Open an image upright (EXIF orientation applied) as RGB, optionally downscaled."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


def capture_time(path: str | Path) -> tuple[datetime, bool]:
    """Return (time, from_exif). Falls back to file mtime when EXIF has no timestamp."""
    try:
        exif = Image.open(path).getexif()
        raw = exif.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
        if raw:
            return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S"), True
    except Exception:  # cameras and editors write all kinds of broken EXIF; the photo is still fine
        pass
    return datetime.fromtimestamp(os.path.getmtime(path)), False


def to_bgr(img: Image.Image) -> np.ndarray:
    """PIL RGB -> OpenCV BGR uint8 array."""
    return np.asarray(img)[:, :, ::-1].copy()


def save_thumbnail(img: Image.Image, out: str | Path, side: int = 256) -> None:
    """Center-cropped square thumbnail, the tile size the map and mosaic use."""
    thumb = ImageOps.fit(img, (side, side), Image.LANCZOS)
    thumb.save(out, quality=75)  # there are hundreds on screen at once, so weight matters more than fine detail


def save_large(img: Image.Image, out: str | Path, side: int = 1280) -> None:
    """Display-size copy for the carousel and lightbox (aspect kept)."""
    big = img.copy()
    big.thumbnail((side, side), Image.LANCZOS)
    big.save(out, quality=86)


def slide(img: Image.Image, size: tuple[int, int] = (1080, 1350)) -> Image.Image:
    """Center-crop to one 4:5 carousel slide, the same crop the browser shows."""
    return ImageOps.fit(img, size, Image.LANCZOS)
