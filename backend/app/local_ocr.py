from __future__ import annotations

from io import BytesIO
import re
from functools import lru_cache
from pathlib import Path

import fitz
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from .config import settings


class LocalOCRError(RuntimeError):
    pass


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@lru_cache(maxsize=1)
def ocr_engine() -> RapidOCR:
    return RapidOCR()


def _extract_from_image_bytes(image_bytes: bytes) -> str:
    result, _ = ocr_engine()(image_bytes)
    if not result:
        return ""
    parts = [item[1] for item in result if len(item) >= 2 and item[1]]
    return normalize_text(" ".join(parts))


def _prepare_image_bytes(path: Path) -> bytes:
    image = Image.open(path)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    max_side = max(int(settings.local_ocr_image_max_side), 256)
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))

    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _extract_from_pdf(path: Path) -> str:
    doc = fitz.open(path)
    try:
        if doc.page_count <= 0:
            return ""
        page = doc[0]
        pix = page.get_pixmap(
            matrix=fitz.Matrix(settings.local_ocr_pdf_render_scale, settings.local_ocr_pdf_render_scale),
            alpha=False,
        )
        return _extract_from_image_bytes(pix.tobytes("png"))
    finally:
        doc.close()


def extract_text_from_file(path: Path) -> str:
    if not path.exists():
        raise LocalOCRError("OCR file not found")

    try:
        if path.suffix.lower() == ".pdf":
            return _extract_from_pdf(path)
        return _extract_from_image_bytes(_prepare_image_bytes(path))
    except Exception as exc:
        raise LocalOCRError(f"Local OCR failed: {exc}") from exc


def warmup_ocr() -> None:
    image = Image.new("RGB", (32, 32), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    _extract_from_image_bytes(buffer.getvalue())
