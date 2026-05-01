from __future__ import annotations

from io import BytesIO
from functools import lru_cache
from pathlib import Path

import fitz
import numpy as np
from fastembed import ImageEmbedding
from PIL import Image

from .config import settings
from .indexer import (
    BOTTOM_MARGIN,
    QUESTION_GAP,
    QUESTION_TOP_PAD,
    TOP_CONTENT_Y,
    detect_question_starts_from_page_openers,
    expected_question_limit,
    infer_question_count_from_ms,
    manual_question_starts,
    merged_question_starts_for_limit,
)


class ImageEmbeddingError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def image_embedding_model() -> ImageEmbedding:
    return ImageEmbedding(model_name=settings.image_embedding_model)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if not norm:
        return array
    return array / norm


def embed_images(images: list[Image.Image]) -> list[list[float]]:
    if not images:
        return []
    vectors = image_embedding_model().embed(images)
    return [_normalize_vector(vector).astype("float32").tolist() for vector in vectors]


def warmup_image_embedding() -> None:
    embed_images([Image.new("RGB", (32, 32), "white")])


def embed_file(path: Path) -> list[float]:
    try:
        if path.suffix.lower() == ".pdf":
            doc = fitz.open(path)
            try:
                if doc.page_count <= 0:
                    raise ImageEmbeddingError("PDF has no pages")
                page = doc[0]
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(settings.image_embedding_render_scale, settings.image_embedding_render_scale),
                    alpha=False,
                )
                image = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
            finally:
                doc.close()
        else:
            image = Image.open(path).convert("RGB")
        vectors = embed_images([image])
        if not vectors:
            raise ImageEmbeddingError("Image embedding returned no vectors")
        return vectors[0]
    except ImageEmbeddingError:
        raise
    except Exception as exc:
        raise ImageEmbeddingError(f"Image embedding failed: {exc}") from exc


def question_region_images(doc: fitz.Document, starts, idx: int) -> list[Image.Image]:
    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    end_page_index = next_start.page_index if next_start else doc.page_count - 1
    images: list[Image.Image] = []
    max_pages = max(int(settings.image_embedding_max_pages), 1)

    for page_index in range(start.page_index, min(end_page_index + 1, start.page_index + max_pages)):
        page = doc[page_index]
        page_bottom = page.rect.height - BOTTOM_MARGIN
        top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
        bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
        clip = fitz.Rect(0, max(0, top_y), page.rect.width, max(top_y + 1, bottom_y))
        pix = page.get_pixmap(
            matrix=fitz.Matrix(settings.image_embedding_render_scale, settings.image_embedding_render_scale),
            clip=clip,
            alpha=False,
        )
        images.append(Image.open(BytesIO(pix.tobytes("png"))).convert("RGB"))
    return images


def question_image_embedding(doc: fitz.Document, starts, idx: int) -> list[float] | None:
    images = question_region_images(doc, starts, idx)
    if not images:
        return None
    vectors = embed_images(images)
    if not vectors:
        return None
    matrix = np.asarray(vectors, dtype=np.float32)
    mean_vector = _normalize_vector(matrix.mean(axis=0))
    if mean_vector.size == 0 or not float(np.linalg.norm(mean_vector)):
        return None
    return mean_vector.astype("float32").tolist()


def question_embeddings_for_pdf(qp_pdf_path: str, subject: str, paper: str, question_numbers: list[int]) -> dict[int, list[float]]:
    doc = fitz.open(qp_pdf_path)
    try:
        max_question = expected_question_limit(subject, paper)
        qp_path = Path(qp_pdf_path)
        year = qp_path.parents[3].name
        season = qp_path.parents[2].name
        starts = manual_question_starts(subject, year, season, paper)
        if not starts:
            starts = merged_question_starts_for_limit(doc, max_question, qp_pdf_path)
        if not starts:
            ms_name = qp_path.name.replace("_qp_", "_ms_")
            ms_pdf_path = qp_path.parents[2] / "ms" / qp_path.parent.name / ms_name
            inferred_question_count = infer_question_count_from_ms(str(ms_pdf_path), max_question) or max_question
            starts = detect_question_starts_from_page_openers(doc, qp_pdf_path, inferred_question_count)
        starts = [start for start in starts if 1 <= start.number <= max_question]
        index_by_no = {start.number: idx for idx, start in enumerate(starts)}

        result: dict[int, list[float]] = {}
        for question_no in question_numbers:
            idx = index_by_no.get(question_no)
            if idx is None:
                continue
            vector = question_image_embedding(doc, starts, idx)
            if vector:
                result[question_no] = vector
        return result
    finally:
        doc.close()
