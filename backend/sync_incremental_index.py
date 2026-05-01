from app.db import get_conn, init_db, rebuild_questions_fts
from app.indexer import build_rows_for_paper, iter_qp_papers


def main() -> None:
    init_db()
    with get_conn() as conn:
        indexed_papers = {
            tuple(row)
            for row in conn.execute("SELECT DISTINCT subject, year, season, paper FROM questions")
        }

        rows_to_add: list[dict] = []
        for key in iter_qp_papers():
            if key in indexed_papers:
                continue
            rows = build_rows_for_paper(*key)
            for row in rows:
                row.pop("embedding_source", None)
                row["embedding_json"] = None
                row["image_embedding_json"] = None
            rows_to_add.extend(rows)

        print(f"new_rows={len(rows_to_add)}", flush=True)
        if not rows_to_add:
            return

        conn.executemany(
            """
            INSERT OR REPLACE INTO questions (
                id, subject, year, season, paper, question_no,
                qp_pdf_path, ms_pdf_path, page_numbers_json, image_paths_json, text_content,
                text_norm, ocr_text, ocr_norm, text_preview, hash_json, embedding_json, image_embedding_json
            )
            VALUES (
                :id, :subject, :year, :season, :paper, :question_no,
                :qp_pdf_path, :ms_pdf_path, :page_numbers_json, :image_paths_json, :text_content,
                :text_norm, :ocr_text, :ocr_norm, :text_preview, :hash_json, :embedding_json, :image_embedding_json
            )
            """,
            rows_to_add,
        )
        rebuild_questions_fts(conn)
        print("completed=1", flush=True)


if __name__ == "__main__":
    main()
