from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz

from app.config import settings
from app.db import get_conn, init_db
from app.indexer import (
    BOTTOM_MARGIN,
    QUESTION_GAP,
    QUESTION_TOP_PAD,
    TOP_CONTENT_Y,
    expected_question_limit,
    merged_question_starts,
    normalize_text,
)
from app.volcengine_ocr import recognize_file


def fetch_papers() -> list[tuple[str, str, str, str, str]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT subject, year, season, paper, qp_pdf_path
            FROM questions
            ORDER BY subject, year, season, paper
            """
        ).fetchall()
    return [(row["subject"], row["year"], row["season"], row["paper"], row["qp_pdf_path"]) for row in rows]


def fetch_question_rows(qp_pdf_path: str):
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT id, subject, year, season, paper, question_no, qp_pdf_path, page_numbers_json
            FROM questions
            WHERE qp_pdf_path = ?
            ORDER BY question_no
            """,
            (qp_pdf_path,),
        ).fetchall()


def cached_page_lines(conn, qp_pdf_path: str, page_no: int):
    row = conn.execute(
        """
        SELECT image_width, image_height, lines_json
        FROM page_ocr_cache
        WHERE qp_pdf_path = ? AND page_no = ?
        """,
        (qp_pdf_path, page_no),
    ).fetchone()
    if row is None:
        return None
    return {
        "image_width": int(row["image_width"]),
        "image_height": int(row["image_height"]),
        "lines": json.loads(row["lines_json"]),
    }


def store_page_lines(conn, qp_pdf_path: str, page_no: int, image_width: int, image_height: int, lines: list[dict]) -> None:
    now = int(time.time())
    conn.execute(
        """
        INSERT INTO page_ocr_cache (
            qp_pdf_path, page_no, image_width, image_height, lines_json, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(qp_pdf_path, page_no) DO UPDATE SET
            image_width = excluded.image_width,
            image_height = excluded.image_height,
            lines_json = excluded.lines_json,
            updated_at = excluded.updated_at
        """,
        (
            qp_pdf_path,
            page_no,
            image_width,
            image_height,
            json.dumps(lines, ensure_ascii=True),
            now,
            now,
        ),
    )


def persist_page_ocr_result(conn, qp_pdf_path: str, page_no: int, payload: dict) -> None:
    store_page_lines(
        conn,
        qp_pdf_path,
        page_no,
        int(payload["image_width"]),
        int(payload["image_height"]),
        list(payload["lines"]),
    )


def ocr_lines_from_payload(payload: dict) -> list[dict]:
    data = payload.get("data", {}) or {}
    texts = data.get("line_texts") or []
    rects = data.get("line_rects") or []
    probs = data.get("line_probs") or []

    lines: list[dict] = []
    for idx, text in enumerate(texts):
        text_value = str(text or "").strip()
        if not text_value:
            continue
        rect = rects[idx] if idx < len(rects) and isinstance(rects[idx], dict) else {}
        lines.append(
            {
                "text": text_value,
                "x": int(rect.get("x", 0) or 0),
                "y": int(rect.get("y", 0) or 0),
                "width": int(rect.get("width", 0) or 0),
                "height": int(rect.get("height", 0) or 0),
                "prob": float(probs[idx]) if idx < len(probs) and probs[idx] is not None else 0.0,
            }
        )
    return lines


def render_page_for_ocr(doc: fitz.Document, page_no: int) -> tuple[Path, int, int]:
    page = doc[page_no - 1]
    pix = page.get_pixmap(
        matrix=fitz.Matrix(settings.volcengine_ocr_page_render_scale, settings.volcengine_ocr_page_render_scale),
        alpha=False,
    )
    handle = tempfile.NamedTemporaryFile(prefix="ye97_page_ocr_", suffix=".png", delete=False)
    handle.close()
    out_path = Path(handle.name)
    pix.save(out_path)
    return out_path, pix.width, pix.height


def ensure_page_ocr(conn, doc: fitz.Document, qp_pdf_path: str, page_no: int) -> dict:
    cached = cached_page_lines(conn, qp_pdf_path, page_no)
    if cached is not None:
        return cached

    image_path, image_width, image_height = render_page_for_ocr(doc, page_no)
    try:
        payload = recognize_file(image_path)
    finally:
        image_path.unlink(missing_ok=True)

    lines = ocr_lines_from_payload(payload)
    store_page_lines(conn, qp_pdf_path, page_no, image_width, image_height, lines)
    if settings.volcengine_ocr_rebuild_delay_seconds > 0:
        time.sleep(settings.volcengine_ocr_rebuild_delay_seconds)
    return {
        "image_width": image_width,
        "image_height": image_height,
        "lines": lines,
    }


def build_page_ocr_payload(qp_pdf_path: str, page_no: int) -> dict:
    with fitz.open(qp_pdf_path) as doc:
        image_path, image_width, image_height = render_page_for_ocr(doc, page_no)
    try:
        payload = recognize_file(image_path)
    finally:
        image_path.unlink(missing_ok=True)

    lines = ocr_lines_from_payload(payload)
    if settings.volcengine_ocr_rebuild_delay_seconds > 0:
        time.sleep(settings.volcengine_ocr_rebuild_delay_seconds)
    return {
        "image_width": image_width,
        "image_height": image_height,
        "lines": lines,
    }


def question_region_text(
    doc: fitz.Document,
    starts,
    index_by_no: dict[int, int],
    page_cache: dict[int, dict],
    question_no: int,
) -> str:
    idx = index_by_no.get(question_no)
    if idx is None:
        return ""

    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    texts: list[str] = []
    end_page_index = next_start.page_index if next_start else doc.page_count - 1

    for page_index in range(start.page_index, end_page_index + 1):
        page = doc[page_index]
        cached = page_cache.get(page_index + 1)
        if not cached:
            continue
        image_height = max(int(cached["image_height"]), 1)
        scale_y = image_height / max(float(page.rect.height), 1.0)
        page_bottom = page.rect.height - BOTTOM_MARGIN
        top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
        bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
        top_px = max(0.0, top_y * scale_y)
        bottom_px = max(top_px + 1.0, bottom_y * scale_y)

        for line in cached["lines"]:
            center_y = float(line["y"]) + (float(line["height"]) / 2.0)
            if top_px <= center_y <= bottom_px:
                texts.append(line["text"])

    return normalize_text(" ".join(texts))


def rebuild_paper_ocr(subject: str, year: str, season: str, paper: str, qp_pdf_path: str, paper_idx: int, total_papers: int) -> None:
    rows = fetch_question_rows(qp_pdf_path)
    if not rows:
        print(f"paper={paper_idx}/{total_papers} key={subject}/{year}/{season}/{paper} rows=0 skip=no-db-rows", flush=True)
        return

    doc = fitz.open(qp_pdf_path)
    try:
        starts = merged_question_starts(doc)
        max_question = expected_question_limit(subject, paper)
        starts = [start for start in starts if 1 <= start.number <= max_question]
        index_by_no = {start.number: idx for idx, start in enumerate(starts)}

        required_pages: set[int] = set()
        for row in rows:
            for page_no in json.loads(row["page_numbers_json"] or "[]"):
                if 1 <= int(page_no) <= doc.page_count:
                    required_pages.add(int(page_no))

        ordered_pages = sorted(required_pages)
        page_position = {page_no: idx for idx, page_no in enumerate(ordered_pages, start=1)}
        page_cache: dict[int, dict] = {}
        ocr_misses = 0
        with get_conn() as conn:
            missing_pages: list[int] = []
            for page_no in ordered_pages:
                cached_before = cached_page_lines(conn, qp_pdf_path, page_no)
                if cached_before is not None:
                    page_cache[page_no] = cached_before
                else:
                    missing_pages.append(page_no)

            concurrency = max(int(settings.volcengine_ocr_rebuild_concurrency), 1)
            if concurrency <= 1:
                for page_no in missing_pages:
                    page_cache[page_no] = ensure_page_ocr(conn, doc, qp_pdf_path, page_no)
                    print(
                        f"ocr_page paper={paper_idx}/{total_papers} key={subject}/{year}/{season}/{paper} page={page_position[page_no]}/{len(ordered_pages)} page_no={page_no}",
                        flush=True,
                    )
                    conn.commit()
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    futures = {
                        executor.submit(build_page_ocr_payload, qp_pdf_path, page_no): page_no
                        for page_no in missing_pages
                    }
                    for future in as_completed(futures):
                        page_no = futures[future]
                        payload = future.result()
                        page_cache[page_no] = payload
                        persist_page_ocr_result(conn, qp_pdf_path, page_no, payload)
                        conn.commit()
                        print(
                            f"ocr_page paper={paper_idx}/{total_papers} key={subject}/{year}/{season}/{paper} page={page_position[page_no]}/{len(ordered_pages)} page_no={page_no}",
                            flush=True,
                        )

            updates = []
            for row in rows:
                question_no = int(row["question_no"])
                ocr_text = question_region_text(doc, starts, index_by_no, page_cache, question_no)
                if not ocr_text:
                    ocr_misses += 1
                updates.append((ocr_text, row["id"]))

            conn.executemany("UPDATE questions SET ocr_text = ? WHERE id = ?", updates)

        print(
            f"paper={paper_idx}/{total_papers} key={subject}/{year}/{season}/{paper} pages={len(ordered_pages)} rows={len(rows)} empty_ocr={ocr_misses}",
            flush=True,
        )
    finally:
        doc.close()


def main() -> None:
    init_db()
    papers = fetch_papers()
    total = len(papers)
    print(f"rebuild_volcengine_ocr_start papers={total}", flush=True)
    for idx, (subject, year, season, paper, qp_pdf_path) in enumerate(papers, start=1):
        rebuild_paper_ocr(subject, year, season, paper, qp_pdf_path, idx, total)
    print("rebuild_volcengine_ocr_done", flush=True)


if __name__ == "__main__":
    main()
