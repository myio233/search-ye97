import json
import sqlite3

from app.config import settings
from app.embeddings import embed_texts


BATCH_SIZE = 128


def embedding_source(row: sqlite3.Row) -> str:
    return " ".join(
        part
        for part in [
            row["text_content"],
            f"subject {row['subject']}",
            f"year 20{row['year']}",
            f"season {row['season']}",
            f"paper {row['paper']}",
            f"question {row['question_no']}",
        ]
        if part
    ).strip()


def main() -> None:
    conn = sqlite3.connect(str(settings.sqlite_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, subject, year, season, paper, question_no, text_content
        FROM questions
        WHERE embedding_json IS NULL
        ORDER BY year DESC, season DESC, paper DESC, question_no ASC
        """
    ).fetchall()
    total = len(rows)
    print(f"rows={total}")

    for start in range(0, total, BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        sources = [embedding_source(row) for row in batch]
        vectors = embed_texts(sources)
        conn.executemany(
            "UPDATE questions SET embedding_json = ? WHERE id = ?",
            [
                (json.dumps(vector, ensure_ascii=True, separators=(",", ":")), row["id"])
                for row, vector in zip(batch, vectors, strict=True)
            ],
        )
        conn.commit()
        print(f"done={min(start + BATCH_SIZE, total)}/{total}", flush=True)

    print("completed=1")


if __name__ == "__main__":
    main()
