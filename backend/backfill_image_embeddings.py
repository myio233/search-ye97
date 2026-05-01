from __future__ import annotations

import json

from app.db import get_conn, init_db
from app.image_embeddings import question_embeddings_for_pdf


def fetch_pending_papers() -> list[tuple[str, str, str, str, str]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT subject, year, season, paper, qp_pdf_path
            FROM questions
            WHERE image_embedding_json IS NULL
            ORDER BY subject, year, season, paper
            """
        ).fetchall()
    return [(row["subject"], row["year"], row["season"], row["paper"], row["qp_pdf_path"]) for row in rows]


def fetch_paper_rows(qp_pdf_path: str):
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT id, question_no
            FROM questions
            WHERE qp_pdf_path = ?
            ORDER BY question_no
            """,
            (qp_pdf_path,),
        ).fetchall()


def main() -> None:
    init_db()
    papers = fetch_pending_papers()
    total = len(papers)
    print(f"backfill_image_embeddings_start papers={total}", flush=True)

    for idx, (subject, year, season, paper, qp_pdf_path) in enumerate(papers, start=1):
        rows = fetch_paper_rows(qp_pdf_path)
        question_numbers = [int(row["question_no"]) for row in rows]
        vectors = question_embeddings_for_pdf(qp_pdf_path, subject, paper, question_numbers)

        updates = []
        missing = 0
        for row in rows:
            vector = vectors.get(int(row["question_no"]))
            if vector is None:
                missing += 1
                updates.append((json.dumps([], ensure_ascii=True), row["id"]))
            else:
                updates.append((json.dumps(vector, ensure_ascii=True), row["id"]))

        with get_conn() as conn:
            conn.executemany("UPDATE questions SET image_embedding_json = ? WHERE id = ?", updates)

        print(
            f"paper={idx}/{total} key={subject}/{year}/{season}/{paper} rows={len(rows)} embedded={len(rows) - missing} missing={missing}",
            flush=True,
        )

    print("backfill_image_embeddings_done", flush=True)


if __name__ == "__main__":
    main()
