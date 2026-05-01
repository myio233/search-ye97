import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import settings
from .text_normalization import normalize_text


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or settings.sqlite_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def get_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    year TEXT NOT NULL,
    season TEXT NOT NULL,
    paper TEXT NOT NULL,
    question_no INTEGER NOT NULL,
    qp_pdf_path TEXT NOT NULL,
    ms_pdf_path TEXT,
    page_numbers_json TEXT NOT NULL DEFAULT '[]',
    image_paths_json TEXT NOT NULL,
    text_content TEXT NOT NULL,
    text_norm TEXT NOT NULL DEFAULT '',
    ocr_text TEXT NOT NULL DEFAULT '',
    ocr_norm TEXT NOT NULL DEFAULT '',
    text_preview TEXT NOT NULL,
    hash_json TEXT NOT NULL,
    embedding_json TEXT,
    image_embedding_json TEXT
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    username_normalized TEXT NOT NULL,
    email TEXT NOT NULL,
    email_normalized TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_normalized
ON users(username_normalized);

CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_normalized
ON users(email_normalized);

CREATE TABLE IF NOT EXISTS email_verification_codes (
    email_normalized TEXT PRIMARY KEY,
    code_hash TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    last_sent_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS page_ocr_cache (
    qp_pdf_path TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    lines_json TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (qp_pdf_path, page_no)
);
"""

QUESTIONS_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS questions_fts USING fts5(
    id UNINDEXED,
    text_content,
    content='',
    tokenize='porter unicode61'
);
"""


def init_db(db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executescript(QUESTIONS_FTS_SQL)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(questions)")}
        if "page_numbers_json" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN page_numbers_json TEXT NOT NULL DEFAULT '[]'")
        if "ocr_text" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN ocr_text TEXT NOT NULL DEFAULT ''")
        if "text_norm" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN text_norm TEXT NOT NULL DEFAULT ''")
        if "ocr_norm" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN ocr_norm TEXT NOT NULL DEFAULT ''")
        if "embedding_json" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN embedding_json TEXT")
        if "image_embedding_json" not in columns:
            conn.execute("ALTER TABLE questions ADD COLUMN image_embedding_json TEXT")

        rows = conn.execute(
            """
            SELECT id, text_content, ocr_text
            FROM questions
            WHERE text_norm = '' OR ocr_norm = ''
            """
        ).fetchall()
        if rows:
            conn.executemany(
                "UPDATE questions SET text_norm = ?, ocr_norm = ? WHERE id = ?",
                [
                    (
                        normalize_text(row["text_content"] or ""),
                        normalize_text(row["ocr_text"] or ""),
                        row["id"],
                    )
                    for row in rows
                ],
            )


def rebuild_questions_fts(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS questions_fts")
    conn.executescript(QUESTIONS_FTS_SQL)
    rows = conn.execute(
        """
        SELECT
            id,
            trim(
                coalesce(nullif(text_norm, ''), '')
                || ' '
                || coalesce(nullif(ocr_norm, ''), '')
            ) AS searchable_text
        FROM questions
        """
    ).fetchall()
    conn.executemany(
        "INSERT INTO questions_fts (id, text_content) VALUES (?, ?)",
        [(row["id"], row["searchable_text"]) for row in rows],
    )


def replace_questions(rows: list[dict], db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM questions")
        conn.executemany(
            """
            INSERT INTO questions (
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


def decode_json_field(value: str):
    return json.loads(value) if value else None
