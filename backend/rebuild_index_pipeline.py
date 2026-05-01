from __future__ import annotations

import sqlite3
import time

from app.config import settings
from app.indexer import build_index, expected_question_limit
from backfill_image_embeddings import main as backfill_image_embeddings_main
from backfill_embeddings import main as backfill_embeddings_main
from prefill_volcengine_page_ocr_cache import main as prefill_page_ocr_main


def source_paper_keys() -> list[tuple[str, str, str, str]]:
    seen: set[tuple[str, str, str, str]] = set()
    for pdf_path in sorted(settings.papers_root.glob("*/*/*/qp/*/*.pdf")):
        parts = pdf_path.relative_to(settings.papers_root).parts
        if len(parts) != 6:
            continue
        subject, year, season, qp_dir, paper, _filename = parts
        if qp_dir != "qp":
            continue
        seen.add((subject, year, season, paper))
    return sorted(seen)


def coverage_summary() -> dict[str, float | int]:
    conn = sqlite3.connect(str(settings.sqlite_path))
    conn.row_factory = sqlite3.Row
    try:
        actual_questions = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
        actual_papers = conn.execute(
            "SELECT count(DISTINCT subject || '/' || year || '/' || season || '/' || paper) FROM questions"
        ).fetchone()[0]
    finally:
        conn.close()

    source_papers = source_paper_keys()
    expected_questions = sum(expected_question_limit(subject, paper) for subject, _year, _season, paper in source_papers)
    paper_count = len(source_papers)
    question_pct = round((actual_questions / expected_questions) * 100.0, 2) if expected_questions else 0.0
    paper_pct = round((actual_papers / paper_count) * 100.0, 2) if paper_count else 0.0
    return {
        "source_papers": paper_count,
        "db_papers": int(actual_papers),
        "paper_pct": paper_pct,
        "expected_questions": expected_questions,
        "actual_questions": int(actual_questions),
        "question_pct": question_pct,
    }


def main() -> None:
    started = time.time()
    print(f"rebuild_pipeline_start ts={int(started)}", flush=True)

    prefill_page_ocr_main()
    print("prefill_page_ocr_done", flush=True)

    rows = build_index()
    print(f"build_index_done rows={rows}", flush=True)

    backfill_embeddings_main()
    print("backfill_text_embeddings_done", flush=True)

    backfill_image_embeddings_main()
    print("backfill_image_embeddings_done", flush=True)

    summary = coverage_summary()
    print(
        "coverage "
        f"source_papers={summary['source_papers']} "
        f"db_papers={summary['db_papers']} "
        f"paper_pct={summary['paper_pct']} "
        f"expected_questions={summary['expected_questions']} "
        f"actual_questions={summary['actual_questions']} "
        f"question_pct={summary['question_pct']}",
        flush=True,
    )
    print(f"rebuild_pipeline_done elapsed_seconds={round(time.time() - started, 2)}", flush=True)


if __name__ == "__main__":
    main()
