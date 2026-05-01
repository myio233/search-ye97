from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz

from app.config import settings
from app.db import get_conn, init_db
from rebuild_volcengine_ocr_index import build_page_ocr_payload, persist_page_ocr_result


def source_papers() -> list[tuple[str, str, str, str, str]]:
    seen: set[tuple[str, str, str, str]] = set()
    papers: list[tuple[str, str, str, str, str]] = []
    for pdf_path in sorted(settings.papers_root.glob("*/*/*/qp/*/*.pdf")):
        parts = pdf_path.relative_to(settings.papers_root).parts
        if len(parts) != 6:
            continue
        subject, year, season, qp_dir, paper, _filename = parts
        if qp_dir != "qp":
            continue
        key = (subject, year, season, paper)
        if key in seen:
            continue
        seen.add(key)
        papers.append((subject, year, season, paper, str(pdf_path)))
    return papers


def cached_pages(conn: sqlite3.Connection, qp_pdf_path: str) -> set[int]:
    rows = conn.execute(
        "SELECT page_no FROM page_ocr_cache WHERE qp_pdf_path = ?",
        (qp_pdf_path,),
    ).fetchall()
    return {int(row[0]) for row in rows}


def prefill_paper(
    subject: str,
    year: str,
    season: str,
    paper: str,
    qp_pdf_path: str,
    idx: int,
    total: int,
) -> tuple[int, int]:
    with fitz.open(qp_pdf_path) as doc:
        page_count = doc.page_count

    with get_conn() as conn:
        done_pages = cached_pages(conn, qp_pdf_path)

    missing_pages = [page_no for page_no in range(1, page_count + 1) if page_no not in done_pages]
    if not missing_pages:
        print(
            f"prefill_paper {idx}/{total} key={subject}/{year}/{season}/{paper} pages={page_count} missing=0",
            flush=True,
        )
        return page_count, 0

    concurrency = max(int(settings.volcengine_ocr_rebuild_concurrency), 1)
    stored = 0
    with get_conn() as conn:
        if concurrency <= 1:
            for page_no in missing_pages:
                payload = build_page_ocr_payload(qp_pdf_path, page_no)
                persist_page_ocr_result(conn, qp_pdf_path, page_no, payload)
                stored += 1
                conn.commit()
                print(
                    f"prefill_page {idx}/{total} key={subject}/{year}/{season}/{paper} page={page_no}/{page_count}",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(build_page_ocr_payload, qp_pdf_path, page_no): page_no
                    for page_no in missing_pages
                }
                for future in as_completed(futures):
                    page_no = futures[future]
                    payload = future.result()
                    persist_page_ocr_result(conn, qp_pdf_path, page_no, payload)
                    stored += 1
                    conn.commit()
                    print(
                        f"prefill_page {idx}/{total} key={subject}/{year}/{season}/{paper} page={page_no}/{page_count}",
                        flush=True,
                    )

    print(
        f"prefill_paper {idx}/{total} key={subject}/{year}/{season}/{paper} pages={page_count} missing={len(missing_pages)} stored={stored}",
        flush=True,
    )
    return page_count, stored


def main() -> None:
    init_db()
    papers = source_papers()
    total = len(papers)
    print(f"prefill_volcengine_page_ocr_start papers={total}", flush=True)

    total_pages = 0
    filled_pages = 0
    for idx, (subject, year, season, paper, qp_pdf_path) in enumerate(papers, start=1):
        page_count, stored = prefill_paper(subject, year, season, paper, qp_pdf_path, idx, total)
        total_pages += page_count
        filled_pages += stored

    print(
        f"prefill_volcengine_page_ocr_done papers={total} total_pages={total_pages} filled_pages={filled_pages}",
        flush=True,
    )


if __name__ == "__main__":
    main()
