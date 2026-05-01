from __future__ import annotations

import sys
from pathlib import Path

from app.db import get_conn, init_db, rebuild_questions_fts
from app.indexer import build_rows_for_paper


def load_targets(path: Path) -> list[tuple[str, str, str, str]]:
    targets: list[tuple[str, str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = tuple(line.split("\t"))
        if len(parts) != 4:
            raise ValueError(f"invalid target line: {line}")
        targets.append(parts)  # type: ignore[arg-type]
    return targets


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: reindex_targeted_papers.py <targets.tsv>")

    target_file = Path(sys.argv[1])
    targets = load_targets(target_file)
    init_db()

    with get_conn() as conn:
        for idx, key in enumerate(targets, start=1):
            subject, year, season, paper = key
            existing_ids = [
                row["id"]
                for row in conn.execute(
                    """
                    SELECT id FROM questions
                    WHERE subject = ? AND year = ? AND season = ? AND paper = ?
                    """,
                    key,
                )
            ]
            if existing_ids:
                conn.execute(
                    """
                    DELETE FROM questions
                    WHERE subject = ? AND year = ? AND season = ? AND paper = ?
                    """,
                    key,
                )

            rows = build_rows_for_paper(subject, year, season, paper)
            for row in rows:
                row.pop("embedding_source", None)
                row["embedding_json"] = None
                row["image_embedding_json"] = None

            if rows:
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
                    rows,
                )
                rebuild_questions_fts(conn)
            elif existing_ids:
                rebuild_questions_fts(conn)

            print(
                f"reindexed={idx}/{len(targets)} key={subject}/{year}/{season}/{paper} rows={len(rows)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
