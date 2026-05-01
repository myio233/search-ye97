import json
import hashlib
import math
import pickle
import re
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import fitz
import numpy as np

from .config import settings
from .db import decode_json_field, get_conn
from .embeddings import embed_texts
from .image_embeddings import ImageEmbeddingError, embed_file as embed_image_file
from .indexer import expected_question_limit, merged_question_starts, question_page_numbers
from .local_ocr import LocalOCRError, extract_text_from_file as extract_text_from_file_local
from .models import SearchResult
from .text_normalization import normalize_text
from .volcengine_ocr import (
    VolcengineOCRConfigError,
    VolcengineOCRError,
    extract_text_from_file as extract_text_from_file_volcengine,
)

SEASON_RANK = {"w": 3, "s": 2, "m": 1}
INDEX_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}
OCR_QUERY_STOPWORDS = INDEX_STOPWORDS | {
    "question",
    "questions",
    "answer",
    "answers",
    "fig",
    "figure",
    "diagram",
}

SEARCH_CORPUS_CACHE_VERSION = 2
SEARCH_CORPUS_COLUMNS = (
    "id",
    "subject",
    "year",
    "season",
    "paper",
    "question_no",
    "qp_pdf_path",
    "ms_pdf_path",
    "page_numbers_json",
    "text_content",
    "text_norm",
    "ocr_text",
    "ocr_norm",
    "text_preview",
)
VECTOR_INDEX_COLUMNS = (
    "id",
    "year",
    "season",
    "paper",
    "question_no",
)


class ImageSearchError(RuntimeError):
    pass


@dataclass(frozen=True)
class CorpusEntry:
    row: object
    text_norm: str
    ocr_norm: str
    text_tokens: frozenset[str]
    ocr_tokens: frozenset[str]


UPLOAD_CACHE_MAX = 128
_upload_ocr_cache: OrderedDict[str, str] = OrderedDict()
_upload_clip_cache: OrderedDict[str, list[float]] = OrderedDict()
_upload_cache_lock = Lock()
_image_executor = ThreadPoolExecutor(max_workers=2)


def to_public_url(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if p.is_relative_to(settings.papers_root):
        return f"/media/papers/{p.relative_to(settings.papers_root).as_posix()}"
    return None

def is_garbled_text(value: str | None) -> bool:
    if not value:
        return True
    sample = value[:1200]
    ascii_controls = sum(ord(ch) < 32 and ch not in "\n\r\t" for ch in sample)
    c1_controls = sum(0x7F <= ord(ch) <= 0x9F for ch in sample)
    replacement_marks = sample.count("\ufffd")
    if ascii_controls > 0 or c1_controls > 0 or replacement_marks > 0:
        return True

    printable = sum(ch.isprintable() and ord(ch) >= 32 for ch in sample)
    if printable / max(len(sample), 1) < 0.92:
        return True
    return False


def display_snippet_for_row(row) -> str:
    preview = row["text_preview"] or ""
    ocr_text = row["ocr_text"] or ""
    text_content = row["text_content"] or ""
    if preview and not is_garbled_text(preview):
        return preview
    if ocr_text and not is_garbled_text(ocr_text):
        return ocr_text[:240]
    if text_content and not is_garbled_text(text_content):
        return text_content[:240]
    return preview[:240] or ocr_text[:240] or text_content[:240] or f"Question {int(row['question_no'])}"


def tokenize(value: str) -> list[str]:
    tokens: list[str] = []
    for token in normalize_text(value).split():
        if len(token) >= 2 or token.isalpha() or token in {"±"}:
            tokens.append(token)
    return tokens


def fts_tokens(value: str) -> list[str]:
    return [
        token
        for token in tokenize(value)
        if re.fullmatch(r"[\w]+", token, flags=re.UNICODE)
    ]


def index_tokens(value: str) -> list[str]:
    return [token for token in tokenize(value) if token not in INDEX_STOPWORDS]


def ocr_query_tokens(value: str) -> list[str]:
    return [token for token in tokenize(value) if token not in OCR_QUERY_STOPWORDS]


def dedupe_tokens(tokens: list[str], max_tokens: int | None = None) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        deduped.append(token)
        if max_tokens is not None and len(deduped) >= max_tokens:
            break
    return deduped


def extract_question_no_hint(text: str) -> int | None:
    sample = " ".join((text or "").split())[:200]
    if not sample:
        return None

    for pattern in (
        r"\b(?:q(?:uestion)?\s*)?(\d{1,2})\s*[\.\)]",
        r"\b(?:q(?:uestion)?\s*)?(\d{1,2})\s*\(\s*[a-d]\s*\)",
    ):
        for match in re.finditer(pattern, sample, flags=re.IGNORECASE):
            prefix = sample[max(0, match.start() - 12) : match.start()].lower()
            if "page" in prefix or re.search(r"\bp\.?\s*$", prefix):
                continue
            number = int(match.group(1))
            if 1 <= number <= 40:
                return number
    return None


def has_volcengine_upload_ocr() -> bool:
    return bool(settings.volcengine_ocr_access_key_id and settings.volcengine_ocr_secret_access_key)


def resolve_upload_ocr_provider(provider_override: str | None = None) -> str:
    provider = (provider_override or settings.upload_ocr_provider or "auto").strip().lower()
    if provider == "auto":
        return "volcengine" if has_volcengine_upload_ocr() else "local"
    return provider


def assess_ocr_text_quality(text: str) -> dict[str, float | int | bool]:
    tokens = re.findall(r"[A-Za-z0-9+-]+", text or "")
    informative = index_tokens(text)
    glued = [
        token
        for token in tokens
        if len(token) >= 18 and sum(ch.isalpha() for ch in token) >= max(10, int(len(token) * 0.7))
    ]
    avg_len = sum(len(token) for token in tokens) / max(len(tokens), 1)
    max_len = max((len(token) for token in tokens), default=0)
    low_quality = (
        not informative
        or len(tokens) <= 12
        or len(glued) >= 4
        or (len(tokens) <= 40 and len(glued) >= 2)
        or (len(tokens) <= 40 and avg_len >= 6.0 and max_len >= 20)
    )
    return {
        "token_count": len(tokens),
        "informative_count": len(informative),
        "glued_count": len(glued),
        "avg_len": float(avg_len),
        "max_len": int(max_len),
        "low_quality": low_quality,
    }


def token_importance(token: str) -> float:
    weight = 1.0
    if any(ch.isdigit() for ch in token):
        weight += 1.8
    if "-" in token or "+" in token:
        weight += 0.4
    if len(token) >= 8:
        weight += 0.35
    if len(token) >= 14:
        weight += 0.25
    return weight


def _token_has_structure(token: str) -> bool:
    return any(ch.isdigit() for ch in token) or any(ch in "+-=/<>.^%" for ch in token)


def _is_structured_query(tokens: list[str]) -> bool:
    return bool(tokens) and len(tokens) <= 6 and any(_token_has_structure(token) for token in tokens)


def build_query_token_weights(tokens: list[str]) -> dict[str, float]:
    entries, _by_id, token_index = search_corpus()
    total_docs = max(len(entries), 1)
    weights: dict[str, float] = {}
    for token in tokens:
        df = len(token_index.get(token, []))
        idf = 1.0 + math.log((total_docs + 1.0) / (df + 1.0))
        structured_bonus = 1.2 if _token_has_structure(token) else 1.0
        weights[token] = token_importance(token) * idf * structured_bonus
    return weights


@lru_cache(maxsize=512)
def fallback_page_numbers(subject: str, paper: str, qp_pdf_path: str, question_no: int) -> tuple[int, ...]:
    doc = fitz.open(qp_pdf_path)
    try:
        starts = merged_question_starts(doc)
        max_question = expected_question_limit(subject, paper)
        starts = [start for start in starts if 1 <= start.number <= max_question]
        index_by_no = {start.number: idx for idx, start in enumerate(starts)}
        idx = index_by_no.get(question_no)
        if idx is None:
            return ()
        return tuple(question_page_numbers(doc, starts, idx))
    finally:
        doc.close()


def preview_urls_for_row(row) -> list[str]:
    page_numbers = decode_json_field(row["page_numbers_json"]) or []
    if page_numbers:
        return [f"/api/questions/{row['id']}/regions/{idx}.png" for idx in range(1, len(page_numbers) + 1)]
    return [f"/api/questions/{row['id']}/preview/1.png"]


def row_to_result(row, score: float, score_kind: str) -> SearchResult:
    return SearchResult(
        id=row["id"],
        subject=row["subject"],
        year=row["year"],
        season=row["season"],
        paper=row["paper"],
        question_no=row["question_no"],
        qp_pdf_url=to_public_url(row["qp_pdf_path"]) or "",
        ms_pdf_url=to_public_url(row["ms_pdf_path"]),
        image_urls=preview_urls_for_row(row),
        score=score,
        score_kind=score_kind,
        snippet=display_snippet_for_row(row),
    )


def fetch_all_rows():
    with get_conn() as conn:
        return conn.execute("SELECT * FROM questions").fetchall()


def fetch_search_rows():
    columns = ", ".join(SEARCH_CORPUS_COLUMNS)
    with get_conn() as conn:
        return conn.execute(f"SELECT {columns} FROM questions").fetchall()


def fetch_embedding_rows(column: str):
    select_columns = ", ".join((*VECTOR_INDEX_COLUMNS, column))
    with get_conn() as conn:
        return conn.execute(
            f"""
            SELECT {select_columns}
            FROM questions
            WHERE {column} IS NOT NULL
              AND {column} != ''
              AND {column} != '[]'
            """
        ).fetchall()


def fetch_rows_by_ids(ids: list[str]):
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    with get_conn() as conn:
        return conn.execute(f"SELECT * FROM questions WHERE id IN ({placeholders})", ids).fetchall()


def _cache_get(cache: OrderedDict, key: str):
    with _upload_cache_lock:
        value = cache.get(key)
        if value is None:
            return None
        cache.move_to_end(key)
        return value


def _cache_set(cache: OrderedDict, key: str, value):
    with _upload_cache_lock:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > UPLOAD_CACHE_MAX:
            cache.popitem(last=False)


def _upload_cache_base(kind: str) -> Path:
    path = settings.upload_cache_dir / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def _upload_cache_path(kind: str, key: str, suffix: str) -> Path:
    safe_key = key.replace(":", "__")
    return _upload_cache_base(kind) / f"{safe_key}{suffix}"


def _disk_cache_read_text(kind: str, key: str) -> str | None:
    path = _upload_cache_path(kind, key, ".txt")
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def _disk_cache_write_text(kind: str, key: str, value: str) -> None:
    path = _upload_cache_path(kind, key, ".txt")
    try:
        path.write_text(value, encoding="utf-8")
    except Exception:
        return


def _disk_cache_read_json(kind: str, key: str):
    path = _upload_cache_path(kind, key, ".json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _disk_cache_write_json(kind: str, key: str, value) -> None:
    path = _upload_cache_path(kind, key, ".json")
    try:
        path.write_text(json.dumps(value, ensure_ascii=True), encoding="utf-8")
    except Exception:
        return


def upload_file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sqlite_signature() -> str:
    stat = settings.sqlite_path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _serialize_corpus_rows(rows) -> list[dict]:
    serialized: list[dict] = []
    for row in rows:
        if isinstance(row, dict):
            serialized.append(dict(row))
        else:
            serialized.append(dict(row))
    return serialized


def _rebuild_corpus_from_serialized_rows(
    serialized_rows: list[dict],
    serialized_token_index: dict[str, list[str]] | None = None,
):
    entries: list[CorpusEntry] = []
    by_id: dict[str, CorpusEntry] = {}
    token_index: dict[str, list[CorpusEntry]] = defaultdict(list)

    for row in serialized_rows:
        text_norm = row.get("text_norm") or normalize_text(row.get("text_content") or "")
        ocr_norm = row.get("ocr_norm") or normalize_text(row.get("ocr_text") or "")
        row["text_norm"] = text_norm
        row["ocr_norm"] = ocr_norm
        entry = CorpusEntry(
            row=row,
            text_norm=text_norm,
            ocr_norm=ocr_norm,
            text_tokens=frozenset(text_norm.split()),
            ocr_tokens=frozenset(ocr_norm.split()),
        )
        entries.append(entry)
        by_id[row["id"]] = entry

    if serialized_token_index:
        for token, row_ids in serialized_token_index.items():
            token_index[token] = [by_id[row_id] for row_id in row_ids if row_id in by_id]
        return entries, by_id, token_index

    for entry in entries:
        seen_tokens = set(index_tokens(entry.text_norm))
        seen_tokens.update(index_tokens(entry.ocr_norm))
        for token in seen_tokens:
            token_index[token].append(entry)

    return entries, by_id, token_index


def _serialize_token_index(token_index: dict[str, list[CorpusEntry]]) -> dict[str, list[str]]:
    return {
        token: [entry.row["id"] for entry in entries]
        for token, entries in token_index.items()
    }


def _load_cached_search_corpus():
    cache_path = settings.search_corpus_cache_path
    if not cache_path.exists():
        return None

    try:
        with cache_path.open("rb") as fh:
            payload = pickle.load(fh)
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    if payload.get("version") != SEARCH_CORPUS_CACHE_VERSION:
        return None
    if payload.get("signature") != _sqlite_signature():
        return None

    rows = payload.get("rows")
    if not isinstance(rows, list):
        return None
    token_index = payload.get("token_index")
    if token_index is not None and not isinstance(token_index, dict):
        return None
    return _rebuild_corpus_from_serialized_rows(rows, token_index)


def _store_search_corpus_cache(
    serialized_rows: list[dict],
    token_index: dict[str, list[CorpusEntry]],
) -> None:
    cache_path = settings.search_corpus_cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SEARCH_CORPUS_CACHE_VERSION,
        "signature": _sqlite_signature(),
        "rows": serialized_rows,
        "token_index": _serialize_token_index(token_index),
    }
    temp_path = cache_path.with_suffix(f"{cache_path.suffix}.tmp")
    try:
        with temp_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(cache_path)
    except Exception:
        temp_path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def search_corpus():
    cached = _load_cached_search_corpus()
    if cached is not None:
        return cached

    rows = fetch_search_rows()
    serialized_rows = _serialize_corpus_rows(rows)
    corpus = _rebuild_corpus_from_serialized_rows(serialized_rows)
    _store_search_corpus_cache(serialized_rows, corpus[2])
    return corpus


@lru_cache(maxsize=1)
def vector_index():
    rows = fetch_embedding_rows("embedding_json")
    vectors: list[np.ndarray] = []
    indexed_rows = []
    for row in rows:
        raw = row["embedding_json"]
        if not raw:
            continue
        vector = np.asarray(json.loads(raw), dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not norm:
            continue
        vectors.append(vector / norm)
        indexed_rows.append({column: row[column] for column in VECTOR_INDEX_COLUMNS})
    if not vectors:
        return [], np.zeros((0, 0), dtype=np.float32)
    matrix = np.vstack(vectors)
    return indexed_rows, matrix


def image_vector_index_version() -> int:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT count(*)
            FROM questions
            WHERE image_embedding_json IS NOT NULL
              AND image_embedding_json != ''
              AND image_embedding_json != '[]'
            """
        ).fetchone()
    return int(row[0]) if row else 0


@lru_cache(maxsize=4)
def image_vector_index(version: int):
    rows = fetch_embedding_rows("image_embedding_json")
    vectors: list[np.ndarray] = []
    indexed_rows = []
    for row in rows:
        raw = row["image_embedding_json"]
        if not raw:
            continue
        data = json.loads(raw)
        if not isinstance(data, list) or not data:
            continue
        vector = np.asarray(data, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not norm:
            continue
        vectors.append(vector / norm)
        indexed_rows.append({column: row[column] for column in VECTOR_INDEX_COLUMNS})
    if not vectors:
        return [], np.zeros((0, 0), dtype=np.float32)
    matrix = np.vstack(vectors)
    return indexed_rows, matrix


def clear_search_caches() -> None:
    search_corpus.cache_clear()
    vector_index.cache_clear()
    image_vector_index.cache_clear()
    fallback_page_numbers.cache_clear()


def row_sort_key(row, score: float, image_score: float = 0.0):
    return (
        round(score, 6),
        image_score,
        int(row["year"]),
        SEASON_RANK.get(row["season"], 0),
        int(row["paper"]),
        int(row["question_no"]),
    )


def text_score(query: str, row_text: str) -> float:
    q_norm = normalize_text(query)
    tokens = tokenize(q_norm)
    t_norm = normalize_text(row_text)
    return score_normalized_text(
        q_norm,
        tokens,
        t_norm,
        frozenset(t_norm.split()),
        build_query_token_weights(tokens),
    )


def score_normalized_text(
    q_norm: str,
    tokens: list[str],
    t_norm: str,
    t_tokens: frozenset[str],
    token_weights: dict[str, float],
) -> float:
    if not q_norm or not t_norm:
        return 0.0

    token_hits = sum(1 for token in tokens if token in t_tokens)
    total_weight = sum(token_weights.get(token, token_importance(token)) for token in tokens)
    weighted_hits = sum(token_weights.get(token, token_importance(token)) for token in tokens if token in t_tokens)
    query_is_long = len(q_norm) >= 120 or len(tokens) >= 16
    structured_query = _is_structured_query(tokens)
    if not token_hits and q_norm not in t_norm:
        return 0.0

    coverage = (weighted_hits / max(total_weight, 1.0)) * 100.0
    phrase_bonus = 40.0 if q_norm in t_norm else 0.0
    density_bonus = min(24.0, weighted_hits * (1.6 if query_is_long else 0.65))
    all_token_bonus = 42.0 if tokens and token_hits == len(tokens) else 0.0
    missing_weight = max(0.0, total_weight - weighted_hits)
    if structured_query:
        missing_penalty = missing_weight * 14.0
    elif not query_is_long and len(tokens) <= 6:
        missing_penalty = missing_weight * 4.5
    else:
        missing_penalty = missing_weight * 1.2
    if query_is_long:
        return coverage + phrase_bonus + density_bonus + all_token_bonus
    return coverage + phrase_bonus + density_bonus + all_token_bonus - missing_penalty


def question_no_hint_adjustment(question_no: int, hint: int | None) -> float:
    if hint is None:
        return 0.0
    if question_no == hint:
        return 42.0
    delta = abs(int(question_no) - int(hint))
    if delta == 1:
        return 6.0
    return -min(48.0, float(delta * 6))


def hint_candidate_ids(question_no_hint: int, limit: int = 240) -> list[str]:
    entries, _by_id, _token_index = search_corpus()
    exact: list[str] = []
    near: list[str] = []
    for entry in entries:
        question_no = int(entry.row["question_no"])
        if question_no == question_no_hint:
            exact.append(entry.row["id"])
        elif abs(question_no - question_no_hint) == 1:
            near.append(entry.row["id"])
    return exact[:limit] + near[: max(limit - len(exact), 0)]


def _fts_rank_signal(rank: float, position: int) -> float:
    order_signal = 42.0 / (1.0 + position)
    if rank < 0:
        return order_signal + min(18.0, -rank * 100.0)
    return order_signal + (6.0 / (1.0 + rank))


def fts_candidates(query: str, limit: int = 240) -> tuple[list[str], dict[str, float]]:
    tokens = dedupe_tokens(fts_tokens(query), max_tokens=8)
    if not tokens:
        return [], {}

    clauses = list(tokens)
    if len(tokens) >= 2:
        clauses.append(f"NEAR({' '.join(tokens[:4])}, 10)")
    fts_query = " OR ".join(clauses)

    merged: dict[str, float] = {}
    ordered: list[str] = []
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, rank
            FROM questions_fts
            WHERE questions_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        for row in rows:
            row_id = row["id"]
            rank = float(row["rank"])
            if row_id not in merged:
                ordered.append(row_id)
                merged[row_id] = rank
            else:
                merged[row_id] = min(merged[row_id], rank)

    signal_by_id = {
        row_id: _fts_rank_signal(merged[row_id], position)
        for position, row_id in enumerate(ordered)
    }
    return ordered[:limit], signal_by_id


def lexical_candidate_ids(query: str, limit: int = 320) -> list[str]:
    q_norm = normalize_text(query)
    if len(q_norm) < 3:
        return []
    candidate_tokens = index_tokens(q_norm)
    token_weights = build_query_token_weights(candidate_tokens)
    _entries, _by_id, token_index = search_corpus()
    candidates: list[CorpusEntry] = []
    seen = set()

    for token in candidate_tokens:
        for entry in token_index.get(token, []):
            row_id = entry.row["id"]
            if row_id in seen:
                continue
            seen.add(row_id)
            candidates.append(entry)

    if not candidates:
        return []

    scored = []
    for entry in candidates:
        best = max(
            _token_overlap_score(candidate_tokens, entry.text_tokens, token_weights),
            _token_overlap_score(candidate_tokens, entry.ocr_tokens, token_weights) * 1.1,
        )
        if best > 0:
            scored.append((best, entry.row["id"]))
    scored.sort(reverse=True)
    return [row_id for _score, row_id in scored[:limit]]


def semantic_search(query: str, limit: int = 200) -> dict[str, float]:
    if not settings.enable_semantic_search:
        return {}
    normalized = normalize_text(query)
    if len(normalized) < 4:
        return {}

    rows, matrix = vector_index()
    if matrix.size == 0:
        return {}

    query_vector = np.asarray(embed_texts([normalized])[0], dtype=np.float32)
    norm = float(np.linalg.norm(query_vector))
    if not norm:
        return {}

    query_vector /= norm
    similarities = matrix @ query_vector
    take = min(limit, len(rows))
    if take <= 0:
        return {}

    top_idx = np.argpartition(-similarities, take - 1)[:take]
    ranked = sorted(
        ((float(similarities[idx]), rows[idx]) for idx in top_idx if similarities[idx] > 0.25),
        key=lambda item: row_sort_key(item[1], item[0]),
        reverse=True,
    )
    return {row["id"]: score for score, row in ranked}


def image_similarity_search_from_vector(query_vector: np.ndarray, limit: int | None = None) -> dict[str, float]:
    if not settings.enable_image_vector_search:
        return {}

    rows, matrix = image_vector_index(image_vector_index_version())
    if matrix.size == 0:
        return {}

    query_vector = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(query_vector))
    if not norm:
        return {}

    query_vector /= norm
    similarities = matrix @ query_vector
    take = min(limit or settings.image_vector_search_limit, len(rows))
    if take <= 0:
        return {}

    top_idx = np.argpartition(-similarities, take - 1)[:take]
    ranked = sorted(
        ((float(similarities[idx]), rows[idx]) for idx in top_idx if similarities[idx] > 0.12),
        key=lambda item: row_sort_key(item[1], item[0]),
        reverse=True,
    )
    if not ranked:
        return {}

    best_score = ranked[0][0]
    cutoff = max(0.25, best_score * 0.78)
    filtered = [(score, row) for score, row in ranked if score >= cutoff]
    if not filtered:
        filtered = [(score, row) for score, row in ranked[: min(3, len(ranked))] if score >= 0.18]
    return {row["id"]: score * 100.0 for score, row in filtered}


def image_similarity_search(image_path: Path, limit: int | None = None) -> dict[str, float]:
    return image_similarity_search_from_vector(np.asarray(embed_image_file(image_path), dtype=np.float32), limit=limit)


def cached_upload_ocr(path: Path, provider_override: str | None = None) -> str:
    provider = resolve_upload_ocr_provider(provider_override)
    key = f"{provider}:{upload_file_digest(path)}"
    cached = _cache_get(_upload_ocr_cache, key)
    if cached is not None:
        return cached
    disk_cached = _disk_cache_read_text("ocr", key)
    if disk_cached is not None:
        _cache_set(_upload_ocr_cache, key, disk_cached)
        return disk_cached

    if provider == "volcengine":
        text = extract_text_from_file_volcengine(path)
    else:
        text = extract_text_from_file_local(path)
    _cache_set(_upload_ocr_cache, key, text)
    _disk_cache_write_text("ocr", key, text)
    return text


def cached_upload_clip_vector(path: Path) -> list[float]:
    key = upload_file_digest(path)
    cached = _cache_get(_upload_clip_cache, key)
    if cached is not None:
        return cached
    disk_cached = _disk_cache_read_json("clip", key)
    if isinstance(disk_cached, list) and disk_cached:
        _cache_set(_upload_clip_cache, key, disk_cached)
        return disk_cached
    vector = embed_image_file(path)
    _cache_set(_upload_clip_cache, key, vector)
    _disk_cache_write_json("clip", key, vector)
    return vector


def compact_ocr_query(query: str, max_tokens: int = 48, max_chars: int = 320) -> str:
    ordered_tokens = dedupe_tokens(ocr_query_tokens(query), max_tokens=max_tokens)
    if ordered_tokens:
        preferred: list[str] = []
        deferred: list[str] = []
        for token in ordered_tokens:
            if len(token) >= 5 or any(ch.isdigit() for ch in token):
                preferred.append(token)
            else:
                deferred.append(token)
        compact = " ".join((preferred + deferred)[:max_tokens])
        return compact[:max_chars].strip()

    fallback = " ".join(query.strip().split()).split()
    if not fallback:
        return ""
    compact = " ".join(fallback[:max_tokens])
    return compact[:max_chars].strip()


def _token_overlap_score(tokens: list[str], text_tokens: frozenset[str], token_weights: dict[str, float]) -> float:
    if not tokens or not text_tokens:
        return 0.0
    hits = 0
    weighted = 0.0
    for token in tokens:
        if token not in text_tokens:
            continue
        hits += 1
        weighted += token_weights.get(token, token_importance(token))
    return weighted + (hits / max(len(tokens), 1)) * 25.0


def _preselect_ocr_entries(
    selected_entries: list[CorpusEntry],
    tokens: list[str],
    token_weights: dict[str, float],
    limit: int,
) -> list[CorpusEntry]:
    if not selected_entries:
        return []
    scored: list[tuple[float, CorpusEntry]] = []
    for entry in selected_entries:
        quick = max(
            _token_overlap_score(tokens, entry.ocr_tokens, token_weights) * 1.1,
            _token_overlap_score(tokens, entry.text_tokens, token_weights),
        )
        if quick <= 0:
            continue
        scored.append((quick, entry))
    if not scored:
        return selected_entries[:limit]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entry for _score, entry in scored[:limit]]


def _preselect_text_entries(
    selected_entries: list[CorpusEntry],
    tokens: list[str],
    token_weights: dict[str, float],
    fts_signal: dict[str, float],
    limit: int,
) -> list[CorpusEntry]:
    if not selected_entries:
        return []
    scored: list[tuple[float, CorpusEntry]] = []
    for entry in selected_entries:
        row_id = entry.row["id"]
        quick = max(
            _token_overlap_score(tokens, entry.text_tokens, token_weights),
            _token_overlap_score(tokens, entry.ocr_tokens, token_weights) * 1.1,
        ) + fts_signal.get(row_id, 0.0) * 0.65
        if quick <= 0:
            continue
        scored.append((quick, entry))
    if not scored:
        return selected_entries[:limit]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entry for _score, entry in scored[:limit]]


def _dynamic_score_cutoff(scores: list[float], ratio: float = 0.15) -> float:
    if not scores:
        return 0.0
    top_score = max(scores)
    return top_score * ratio


def _should_force_lexical_recall(tokens: list[str]) -> bool:
    return any(any(ch.isdigit() for ch in token) for token in tokens)


def _token_hit_count(tokens: list[str], text_tokens: frozenset[str]) -> int:
    return sum(1 for token in tokens if token in text_tokens)


def search_ocr_text(
    query: str,
    limit: int = 20,
    question_no_hint: int | None = None,
    image_search: bool = False,
) -> list[SearchResult]:
    query = compact_ocr_query(query)
    q_norm = normalize_text(query)
    tokens = dedupe_tokens(ocr_query_tokens(q_norm), max_tokens=24)
    if not q_norm or not tokens:
        return []
    token_weights = build_query_token_weights(tokens)

    fts_limit = max(limit * (4 if image_search else 8), 80 if image_search else 120)
    lexical_limit = max(limit * (4 if image_search else 8), 80 if image_search else 120)
    hint_limit = max(limit * (6 if image_search else 12), 120 if image_search else 180)
    preselect_limit = max(limit * (3 if image_search else 5), 36 if image_search else 50)

    candidate_ids = []
    fts_ids, fts_signal = fts_candidates(query, limit=fts_limit)
    if question_no_hint is not None:
        candidate_ids.extend(hint_candidate_ids(question_no_hint, limit=hint_limit))
    candidate_ids.extend(fts_ids)
    if _should_force_lexical_recall(tokens) or len(fts_ids) < max(limit * 3, 30):
        candidate_ids.extend(lexical_candidate_ids(query, limit=lexical_limit))

    seen = set()
    deduped_ids = []
    for row_id in candidate_ids:
        if row_id in seen:
            continue
        seen.add(row_id)
        deduped_ids.append(row_id)

    entries, by_id, _token_index = search_corpus()
    selected_entries = [by_id[row_id] for row_id in deduped_ids if row_id in by_id]
    selected_entries = _preselect_ocr_entries(selected_entries, tokens, token_weights, limit=preselect_limit)

    ranked = []
    for entry in selected_entries:
        row = entry.row
        lexical = score_normalized_text(q_norm, tokens, entry.text_norm, entry.text_tokens, token_weights)
        ocr_lexical = score_normalized_text(q_norm, tokens, entry.ocr_norm, entry.ocr_tokens, token_weights)
        question_no = int(row["question_no"])
        hint_adjust = question_no_hint_adjustment(question_no, question_no_hint)
        score = lexical * 0.15 + ocr_lexical * 1.0 + hint_adjust + fts_signal.get(row["id"], 0.0) * 0.6
        ranked.append((score, row))

    ranked.sort(key=lambda item: row_sort_key(item[1], item[0]), reverse=True)
    cutoff = _dynamic_score_cutoff([score for score, _row in ranked], ratio=0.15)
    filtered = [(score, row) for score, row in ranked if score >= cutoff]
    return [row_to_result(row, float(score), "ocr-text") for score, row in filtered[:limit]]


def search_text(query: str, limit: int = 20) -> list[SearchResult]:
    query = " ".join(query.strip().split())
    q_norm = normalize_text(query)
    tokens = tokenize(q_norm)
    token_weights = build_query_token_weights(tokens)
    structured_query = _is_structured_query(tokens)
    allow_semantic_only = len(tokens) >= 6 and not structured_query
    vector_rank = semantic_search(query, limit=max(limit * 12, 200))
    candidate_ids = []
    fts_ids, fts_signal = fts_candidates(query, limit=max(limit * 12, 200))
    candidate_ids.extend(fts_ids)
    if _should_force_lexical_recall(tokens) or len(fts_ids) < max(limit * 4, 40):
        candidate_ids.extend(lexical_candidate_ids(query, limit=max(limit * 12, 200)))
    candidate_ids.extend(vector_rank.keys())
    seen = set()
    deduped_ids = []
    for row_id in candidate_ids:
        if row_id in seen:
            continue
        seen.add(row_id)
        deduped_ids.append(row_id)
    entries, by_id, _token_index = search_corpus()
    selected_entries = [by_id[row_id] for row_id in deduped_ids if row_id in by_id]
    selected_entries = _preselect_text_entries(
        selected_entries,
        tokens,
        token_weights,
        fts_signal,
        limit=max(limit * 5, 50),
    )
    ranked = []
    for entry in selected_entries:
        row = entry.row
        text_hits = _token_hit_count(tokens, entry.text_tokens)
        ocr_hits = _token_hit_count(tokens, entry.ocr_tokens)
        best_hits = max(text_hits, ocr_hits)
        if structured_query and best_hits < len(tokens):
            continue
        if not structured_query and 3 <= len(tokens) <= 4 and best_hits < 2:
            continue
        lexical = score_normalized_text(q_norm, tokens, entry.text_norm, entry.text_tokens, token_weights)
        ocr_lexical = score_normalized_text(q_norm, tokens, entry.ocr_norm, entry.ocr_tokens, token_weights) * 1.1
        semantic = vector_rank.get(row["id"], 0.0) * 100.0
        if not allow_semantic_only and lexical <= 0.0 and ocr_lexical <= 0.0:
            continue
        semantic_weight = 0.0 if structured_query else (0.2 if len(tokens) <= 5 else 0.45)
        score = (
            lexical * 0.55
            + ocr_lexical * 0.8
            + semantic * semantic_weight
            + fts_signal.get(row["id"], 0.0) * 0.75
        )
        ranked.append((score, row))
    ranked.sort(key=lambda item: row_sort_key(item[1], item[0]), reverse=True)
    cutoff = _dynamic_score_cutoff([score for score, _row in ranked], ratio=0.15)
    filtered = [(score, row) for score, row in ranked if score >= cutoff]
    return [row_to_result(row, float(score), "text+embedding") for score, row in filtered]


def _search_image_text_branch(image_path: Path, limit: int) -> tuple[str, list[SearchResult], str]:
    active_provider = resolve_upload_ocr_provider()
    fallback_provider = ""
    if active_provider == "volcengine":
        fallback_provider = "local"
    elif active_provider == "local" and has_volcengine_upload_ocr():
        fallback_provider = "volcengine"

    try:
        primary_text = cached_upload_ocr(image_path, provider_override=active_provider)
    except (LocalOCRError, VolcengineOCRError, VolcengineOCRConfigError) as exc:
        if not fallback_provider:
            return "", [], str(exc)
        try:
            primary_text = cached_upload_ocr(image_path, provider_override=fallback_provider)
            active_provider = fallback_provider
        except (LocalOCRError, VolcengineOCRError, VolcengineOCRConfigError) as fallback_exc:
            return "", [], str(fallback_exc)

    primary_hint = extract_question_no_hint(primary_text)
    primary_limit = max(limit * 4, 18)
    primary_results = (
        search_ocr_text(primary_text, limit=primary_limit, question_no_hint=primary_hint, image_search=True)
        if normalize_text(primary_text)
        else []
    )

    if primary_results:
        return primary_text, primary_results, ""

    if not fallback_provider or fallback_provider == active_provider:
        return primary_text, primary_results, ""

    try:
        fallback_text = cached_upload_ocr(image_path, provider_override=fallback_provider)
    except (LocalOCRError, VolcengineOCRError, VolcengineOCRConfigError) as exc:
        return primary_text, primary_results, str(exc)

    fallback_hint = extract_question_no_hint(fallback_text)
    fallback_results = (
        search_ocr_text(fallback_text, limit=primary_limit, question_no_hint=fallback_hint, image_search=True)
        if normalize_text(fallback_text)
        else []
    )
    return fallback_text, fallback_results, ""


def _search_image_clip_branch(image_path: Path, limit: int) -> tuple[dict[str, float], str]:
    if not settings.enable_image_vector_search:
        return {}, ""
    try:
        clip_vector = np.asarray(cached_upload_clip_vector(image_path), dtype=np.float32)
        return (
            image_similarity_search_from_vector(
                clip_vector,
                limit=max(limit * 3, min(int(settings.image_vector_search_limit), 60)),
            ),
            "",
        )
    except ImageEmbeddingError as exc:
        return {}, str(exc)


def _should_skip_clip_search(ocr_text: str, text_results: list[SearchResult]) -> bool:
    if not text_results:
        return False

    quality = assess_ocr_text_quality(ocr_text)
    if bool(quality.get("low_quality")):
        return False

    normalized = normalize_text(ocr_text)
    if len(normalized) < int(settings.image_skip_clip_min_chars):
        return False

    informative = int(quality.get("informative_count", 0) or 0)
    if informative < max(int(settings.image_skip_clip_min_tokens), 8):
        return False

    top_score = float(text_results[0].score)
    second_score = float(text_results[1].score) if len(text_results) > 1 else 0.0
    score_gap = top_score - second_score

    if top_score >= 125.0:
        return True
    if top_score >= 110.0 and informative >= 80 and len(normalized) >= 500:
        return True
    if top_score >= 100.0 and score_gap >= 12.0:
        return True
    if top_score >= 90.0 and score_gap >= 24.0 and informative >= 24:
        return True
    return False


def search_image(image_path: Path, limit: int = 20) -> list[SearchResult]:
    text_rank: dict[str, float] = {}
    image_rank: dict[str, float] = {}
    image_error = ""
    ocr_text, text_results, ocr_error = _search_image_text_branch(image_path, limit)
    if not _should_skip_clip_search(ocr_text, text_results):
        image_rank, image_error = _image_executor.submit(_search_image_clip_branch, image_path, limit).result()

    ocr_norm = normalize_text(ocr_text)
    ocr_tokens = tokenize(ocr_norm)
    question_no_hint = extract_question_no_hint(ocr_text)
    if text_results:
        text_rank = {item.id: item.score for item in text_results}

    candidate_ids = []
    candidate_ids.extend(item.id for item in text_results)
    candidate_ids.extend(image_rank.keys())
    seen = set()
    deduped_ids = []
    for row_id in candidate_ids:
        if row_id in seen:
            continue
        seen.add(row_id)
        deduped_ids.append(row_id)

    if not deduped_ids:
        errors = [detail for detail in [ocr_error, image_error] if detail]
        if errors:
            raise ImageSearchError("；".join(errors))
        raise ImageSearchError("没有找到可用的 OCR 或图像相似结果，请换一张更清晰的图片或 PDF")

    entries, by_id, _token_index = search_corpus()
    ranked = []
    rich_ocr = len(ocr_norm) >= 80 and len(ocr_tokens) >= 12
    ocr_weight = float(settings.image_ocr_score_weight)
    top_ocr_score = max(text_rank.values(), default=0.0)
    top_clip_score = max(image_rank.values(), default=0.0)
    if question_no_hint is not None and top_ocr_score >= 90.0 and top_clip_score >= 90.0:
        clip_weight = float(settings.image_vector_score_weight) * 0.16
    elif top_ocr_score >= 90.0:
        clip_weight = float(settings.image_vector_score_weight) * 0.02
    elif rich_ocr:
        clip_weight = float(settings.image_vector_score_weight) * 0.08
    else:
        clip_weight = float(settings.image_vector_score_weight)
    for row_id in deduped_ids:
        entry = by_id.get(row_id)
        if entry is None:
            continue
        row = entry.row
        ocr_score = text_rank.get(row_id, 0.0)
        clip_score = image_rank.get(row_id, 0.0)
        score = (
            ocr_score * ocr_weight
            + clip_score * clip_weight
            + question_no_hint_adjustment(int(row["question_no"]), question_no_hint) * 0.65
        )
        if ocr_score and clip_score:
            score_kind = "image-ocr+clip"
        elif clip_score:
            score_kind = "image-clip"
        else:
            score_kind = "image-ocr"
        ranked.append((score, row, score_kind, clip_score))

    ranked.sort(key=lambda item: row_sort_key(item[1], item[0], item[3]), reverse=True)
    cutoff = _dynamic_score_cutoff([score for score, _row, _score_kind, _clip_score in ranked], ratio=0.15)
    filtered = [(score, row, score_kind) for score, row, score_kind, _clip_score in ranked if score >= cutoff]
    return [row_to_result(row, float(score), score_kind) for score, row, score_kind in filtered]
