import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import fitz
from rapidocr_onnxruntime import RapidOCR

from .config import settings
from .db import get_conn, init_db, replace_questions
from .text_normalization import normalize_text as normalize_search_text


TOP_CONTENT_Y = 56.0
BOTTOM_MARGIN = 36.0
LEFT_QUESTION_X_MAX = 110.0
QUESTION_GAP = 10.0
QUESTION_TOP_PAD = 8.0
RE_QUESTION = re.compile(r"^\d{1,2}$")
OCR_X_MAX = 120.0
ZOOM = 2.0
OCR_MARGIN_ZOOM = 4.0
LEFT_CLIP_WIDTH = 140.0
TOP_PAD = 40.0
BOTTOM_PAD = 40.0
MANUAL_QUESTION_START_PAGES: dict[tuple[str, str, str, str], list[int]] = {
    ("9701", "25", "s", "44"): [3, 6, 8, 12, 14, 17, 20, 22],
    ("9701", "22", "w", "33"): [2, 6, 8],
    ("9701", "19", "w", "35"): [2, 5, 8],
    ("9701", "19", "w", "31"): [2, 5, 8],
    ("9701", "18", "s", "31"): [2, 5, 9],
}


def expected_question_limit(subject: str, paper: str) -> int:
    paper_kind = paper[:1]
    if subject == "9231":
        return {"1": 12, "2": 12, "3": 10, "4": 10}.get(paper_kind, 12)
    if subject == "9701":
        return {"1": 40, "2": 8, "3": 6, "4": 8, "5": 8}.get(paper_kind, 40)
    return 40


@dataclass(frozen=True)
class QuestionStart:
    number: int
    page_index: int
    y: float


def manual_question_starts(subject: str, year: str, season: str, paper: str) -> list[QuestionStart]:
    pages = MANUAL_QUESTION_START_PAGES.get((subject, year, season, paper), [])
    return [
        QuestionStart(number=idx, page_index=max(0, page_no - 1), y=TOP_CONTENT_Y)
        for idx, page_no in enumerate(pages, start=1)
    ]


@lru_cache(maxsize=1)
def ocr_engine() -> RapidOCR:
    return RapidOCR()


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_garbled_text(text: str) -> bool:
    if not text:
        return True
    sample = text[:1200]
    ascii_controls = sum(ord(ch) < 32 and ch not in "\n\r\t" for ch in sample)
    c1_controls = sum(0x7F <= ord(ch) <= 0x9F for ch in sample)
    replacement_marks = sample.count("\ufffd")
    if ascii_controls > 0 or c1_controls > 0 or replacement_marks > 0:
        return True

    printable = sum(ch.isprintable() and ord(ch) >= 32 for ch in sample)
    if printable / max(len(sample), 1) < 0.92:
        return True
    return False


def needs_ocr(text: str) -> bool:
    if not text.strip():
        return True
    sample = text[:1200]
    alpha = sum(ch.isascii() and ch.isalpha() for ch in sample)
    controls = sum(ord(ch) < 32 and ch not in "\n\r\t" for ch in sample)
    alpha_ratio = alpha / max(len(sample), 1)
    normalized = normalize_text(sample)
    return controls > 0 or alpha_ratio < 0.45 or len(normalized) < 80 or is_garbled_text(sample)


def detect_question_starts(doc: fitz.Document) -> list[QuestionStart]:
    starts: list[QuestionStart] = []
    for page_index, page in enumerate(doc):
        words = sorted(page.get_text("words"), key=lambda w: (round(w[1], 1), w[0]))
        upper_y = page.rect.height - BOTTOM_MARGIN - 20
        seen_on_page: set[int] = set()
        for word in words:
            x0, y0, _, _, text, *_ = word
            if x0 > LEFT_QUESTION_X_MAX or y0 < TOP_CONTENT_Y or y0 > upper_y:
                continue
            if not RE_QUESTION.fullmatch(text):
                continue
            number = int(text)
            if number in seen_on_page:
                continue
            line_words = [w for w in words if abs(w[1] - y0) < 3.5 and w[0] < 180]
            if not any(w[0] > 88 for w in line_words):
                continue
            seen_on_page.add(number)
            starts.append(QuestionStart(number=number, page_index=page_index, y=float(y0)))
    starts.sort(key=lambda s: (s.page_index, s.y))
    return starts


def detect_question_starts_ocr(doc: fitz.Document) -> list[QuestionStart]:
    starts: list[QuestionStart] = []
    for page_index, page in enumerate(doc):
        upper_y = page.rect.height - BOTTOM_MARGIN - 20
        pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), alpha=False)
        result, _ = ocr_engine()(pix.tobytes("png"))
        if not result:
            continue

        seen_on_page: set[int] = set()
        for item in result:
            if len(item) < 2:
                continue
            box, text = item[0], item[1]
            match = re.match(r"^\s*(\d{1,2})(?:\D|$)", text or "")
            if not match:
                continue

            number = int(match.group(1))
            xs = [point[0] for point in box]
            ys = [point[1] for point in box]
            x0 = min(xs) / ZOOM
            y0 = min(ys) / ZOOM
            if x0 > OCR_X_MAX or y0 < TOP_CONTENT_Y or y0 > upper_y:
                continue
            if number in seen_on_page:
                continue

            seen_on_page.add(number)
            starts.append(QuestionStart(number=number, page_index=page_index, y=float(y0)))

    starts.sort(key=lambda s: (s.page_index, s.y))
    return starts


def detect_question_starts_ocr_margin(doc: fitz.Document, max_question: int) -> list[QuestionStart]:
    starts: list[QuestionStart] = []
    for page_index, page in enumerate(doc):
        clip = fitz.Rect(0, TOP_PAD, LEFT_CLIP_WIDTH, page.rect.height - BOTTOM_PAD)
        pix = page.get_pixmap(matrix=fitz.Matrix(OCR_MARGIN_ZOOM, OCR_MARGIN_ZOOM), clip=clip, alpha=False)
        result, _ = ocr_engine()(pix.tobytes("png"))
        if not result:
            continue

        seen_on_page: set[int] = set()
        for item in result:
            if len(item) < 2:
                continue
            box, text = item[0], item[1]
            match = re.match(r"^\s*(\d{1,2})(?:\D|$)", text or "")
            if not match:
                continue
            number = int(match.group(1))
            if number <= 0 or number > max_question or number in seen_on_page:
                continue
            y0 = min(point[1] for point in box) / OCR_MARGIN_ZOOM + TOP_PAD
            seen_on_page.add(number)
            starts.append(QuestionStart(number=number, page_index=page_index, y=float(y0)))

    starts.sort(key=lambda s: (s.page_index, s.y))
    return starts


def load_cached_page_ocr(qp_pdf_path: str) -> dict[int, dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT page_no, image_width, image_height, lines_json
            FROM page_ocr_cache
            WHERE qp_pdf_path = ?
            ORDER BY page_no
            """,
            (qp_pdf_path,),
        ).fetchall()

    cache: dict[int, dict] = {}
    for row in rows:
        cache[int(row["page_no"])] = {
            "image_width": int(row["image_width"]),
            "image_height": int(row["image_height"]),
            "lines": json.loads(row["lines_json"] or "[]"),
        }
    return cache


def detect_question_starts_cached_ocr(doc: fitz.Document, qp_pdf_path: str, max_question: int) -> list[QuestionStart]:
    page_cache = load_cached_page_ocr(qp_pdf_path)
    starts: list[QuestionStart] = []
    for page_no, cached in sorted(page_cache.items()):
        page_index = page_no - 1
        if page_index < 0 or page_index >= doc.page_count:
            continue

        page = doc[page_index]
        image_width = max(int(cached["image_width"]), 1)
        image_height = max(int(cached["image_height"]), 1)
        scale_x = image_width / max(float(page.rect.width), 1.0)
        scale_y = image_height / max(float(page.rect.height), 1.0)
        upper_y = page.rect.height - BOTTOM_MARGIN - 20
        seen_on_page: set[int] = set()

        for line in cached["lines"]:
            text = str(line.get("text") or "")
            match = re.match(r"^\s*(\d{1,2})(?:\D|$)", text)
            if not match:
                continue

            number = int(match.group(1))
            if number <= 0 or number > max_question or number in seen_on_page:
                continue

            x0 = float(line.get("x", 0) or 0) / scale_x
            y0 = float(line.get("y", 0) or 0) / scale_y
            if x0 > LEFT_CLIP_WIDTH or y0 < TOP_CONTENT_Y or y0 > upper_y:
                continue

            seen_on_page.add(number)
            starts.append(QuestionStart(number=number, page_index=page_index, y=float(y0)))

    starts.sort(key=lambda s: (s.page_index, s.y))
    return starts


def infer_question_count_from_ms(ms_pdf_path: str | None, max_question: int) -> int | None:
    if not ms_pdf_path:
        return None
    path = Path(ms_pdf_path)
    if not path.exists():
        return None

    numbers: set[int] = set()
    try:
        with fitz.open(path) as doc:
            for page in doc:
                text = page.get_text("text")
                for match in re.finditer(r"\b(\d{1,2})\s*\([a-z]\)", text, flags=re.IGNORECASE):
                    number = int(match.group(1))
                    if 1 <= number <= max_question:
                        numbers.add(number)
    except Exception:
        return None

    if not numbers:
        return None
    return max(numbers)


def detect_question_starts_from_page_openers(
    doc: fitz.Document,
    qp_pdf_path: str,
    question_count: int,
) -> list[QuestionStart]:
    page_cache = load_cached_page_ocr(qp_pdf_path)
    starts: list[QuestionStart] = []

    for page_no, cached in sorted(page_cache.items()):
        page_index = page_no - 1
        if page_index < 0 or page_index >= doc.page_count:
            continue

        page = doc[page_index]
        image_width = max(int(cached["image_width"]), 1)
        image_height = max(int(cached["image_height"]), 1)
        scale_x = image_width / max(float(page.rect.width), 1.0)
        scale_y = image_height / max(float(page.rect.height), 1.0)

        normalized_lines = []
        for line in cached["lines"]:
            text = normalize_text(str(line.get("text") or ""))
            if not text:
                continue
            x0 = float(line.get("x", 0) or 0) / scale_x
            y0 = float(line.get("y", 0) or 0) / scale_y
            normalized_lines.append((text, x0, y0))

        top_lines = [
            (text, x0, y0)
            for text, x0, y0 in normalized_lines
            if 55 <= y0 <= 330
            and 80 <= x0 <= 260
            and "do not write in this margin" not in text.lower()
            and "blank page" not in text.lower()
            and not text.startswith("*")
            and not re.fullmatch(r"\d{1,2}", text)
        ]
        if not top_lines:
            continue

        first_text, _x0, first_y = min(top_lines, key=lambda item: (item[2], item[1]))
        lower_texts = [text.lower() for text, _x0, y0 in normalized_lines if 70 <= y0 <= 360]
        if first_text.lower().startswith("if you use the following page"):
            continue

        has_a = any("(a)" in text for text in lower_texts)
        has_later_only = any("(b)" in text or "(c)" in text or "(d)" in text for text in lower_texts)
        if not has_a and has_later_only:
            continue

        starts.append(QuestionStart(number=0, page_index=page_index, y=float(first_y)))

    starts.sort(key=lambda s: (s.page_index, s.y))
    if question_count > 0:
        starts = starts[:question_count]
    return [
        QuestionStart(number=idx, page_index=start.page_index, y=start.y)
        for idx, start in enumerate(starts, start=1)
    ]


def looks_like_cover_page_false_starts(starts: list[QuestionStart]) -> bool:
    if not starts:
        return False
    first_page = min(start.page_index for start in starts)
    if first_page != 0:
        return False
    on_first_page = sorted(
        [start for start in starts if start.page_index == first_page],
        key=lambda start: (start.y, start.number),
    )
    if len(on_first_page) < 4:
        return False
    numbers = [start.number for start in on_first_page[:6]]
    if numbers[:4] != list(range(1, 1 + min(4, len(numbers[:4])))):
        return False
    span = float(on_first_page[min(3, len(on_first_page) - 1)].y - on_first_page[0].y)
    return span <= 90.0


def has_implausible_adjacent_starts(starts: list[QuestionStart]) -> bool:
    if len(starts) < 2:
        return False
    ordered = sorted(starts, key=lambda start: (start.number, start.page_index, start.y))
    for prev, current in zip(ordered, ordered[1:]):
        if current.number != prev.number + 1:
            continue
        if current.page_index != prev.page_index:
            continue
        if float(current.y - prev.y) <= 18.0:
            return True
    return False


def detect_structured_question_starts_from_page_signals(
    doc: fitz.Document,
    qp_pdf_path: str,
    question_count: int,
) -> list[QuestionStart]:
    if question_count <= 1 or question_count > 12 or doc.page_count < question_count + 2:
        return []

    page_cache = load_cached_page_ocr(qp_pdf_path)
    descriptors: list[dict] = []

    for page_no, cached in sorted(page_cache.items()):
        page_index = page_no - 1
        if page_index <= 0 or page_index >= doc.page_count:
            continue

        page = doc[page_index]
        image_width = max(int(cached["image_width"]), 1)
        image_height = max(int(cached["image_height"]), 1)
        scale_x = image_width / max(float(page.rect.width), 1.0)
        scale_y = image_height / max(float(page.rect.height), 1.0)

        top_lines: list[tuple[float, float, str]] = []
        bottom_lines: list[str] = []
        explicit_number = None
        explicit_y = TOP_CONTENT_Y
        a_y = None

        for line in cached["lines"]:
            text = normalize_text(str(line.get("text") or ""))
            if not text:
                continue

            lower = text.lower()
            if "do not write in this margin" in lower:
                continue

            x0 = float(line.get("x", 0) or 0) / scale_x
            y0 = float(line.get("y", 0) or 0) / scale_y
            if 50 <= y0 <= 240 and x0 <= 260:
                top_lines.append((y0, x0, text))

                match = re.match(r"^(\d{1,2})\s*(?:\([a-z]\)|[A-Za-z]|$)", text, flags=re.IGNORECASE)
                if match and x0 <= 120:
                    number = int(match.group(1))
                    if 1 <= number <= question_count and explicit_number is None:
                        explicit_number = number
                        explicit_y = float(y0)

                if "(a)" in lower and a_y is None:
                    a_y = float(y0)

            if y0 >= page.rect.height - 180:
                bottom_lines.append(text)

        top_lines.sort(key=lambda item: (item[0], item[1]))
        if not top_lines:
            continue

        first_y, _first_x, first_text = top_lines[0]
        first_lower = first_text.lower()
        later_subpart = bool(
            re.match(r"^\((?:[b-z]|ii|iii|iv|v|vi|vii|viii|ix|x)\)", first_lower)
        )
        has_total = any("total" in text.lower() for text in bottom_lines)

        descriptors.append(
            {
                "page_index": page_index,
                "start_y": explicit_y if explicit_number is not None else float(first_y),
                "explicit_number": explicit_number,
                "has_a": a_y is not None,
                "a_y": a_y,
                "later_subpart": later_subpart,
                "has_total": has_total,
            }
        )

    if not descriptors:
        return []

    by_page = {int(item["page_index"]): item for item in descriptors}
    candidate_pages: dict[int, dict] = {}
    prev_has_total = False
    prev_page_index = None
    for item in descriptors:
        page_index = int(item["page_index"])
        is_candidate = False
        start_y = float(item["start_y"])

        if item["explicit_number"] is not None:
            is_candidate = True
        elif prev_has_total and prev_page_index is not None and page_index == prev_page_index + 1:
            is_candidate = True
        elif item["has_a"] and not item["later_subpart"]:
            is_candidate = True
            start_y = float(item["a_y"] or start_y)

        if is_candidate:
            candidate_pages[page_index] = {
                "page_index": page_index,
                "start_y": start_y,
                "explicit_number": item["explicit_number"],
            }

        prev_has_total = bool(item["has_total"])
        prev_page_index = page_index

    explicit = sorted(
        (
            (int(item["page_index"]), int(item["explicit_number"]), float(item["start_y"]))
            for item in candidate_pages.values()
            if item["explicit_number"] is not None
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not explicit:
        return []

    anchors: list[tuple[int, int, float]] = []
    last_number = 0
    for page_index, number, start_y in explicit:
        if number <= last_number:
            continue
        anchors.append((page_index, number, start_y))
        last_number = number

    if not anchors:
        return []

    unnumbered = sorted(
        (
            (int(item["page_index"]), float(item["start_y"]))
            for item in candidate_pages.values()
            if item["explicit_number"] is None
        ),
        key=lambda item: item[0],
    )

    starts: list[QuestionStart] = []

    first_page, first_number, first_y = anchors[0]
    if first_number > 1:
        prefix = [(page_index, start_y) for page_index, start_y in unnumbered if page_index < first_page]
        if len(prefix) < first_number - 1:
            return []
        for offset, (page_index, start_y) in enumerate(prefix[: first_number - 1], start=1):
            starts.append(QuestionStart(number=offset, page_index=page_index, y=start_y))

    for page_index, number, start_y in anchors:
        starts.append(QuestionStart(number=number, page_index=page_index, y=start_y))

    for (prev_page, prev_number, _prev_y), (next_page, next_number, _next_y) in zip(anchors, anchors[1:]):
        gap = next_number - prev_number - 1
        if gap <= 0:
            continue
        between = [
            (page_index, start_y)
            for page_index, start_y in unnumbered
            if prev_page < page_index < next_page
        ]
        if len(between) < gap:
            return []
        for offset, (page_index, start_y) in enumerate(between[:gap], start=1):
            starts.append(QuestionStart(number=prev_number + offset, page_index=page_index, y=start_y))

    last_page, last_number, _last_y = anchors[-1]
    if last_number < question_count:
        suffix = [(page_index, start_y) for page_index, start_y in unnumbered if page_index > last_page]
        if len(suffix) < question_count - last_number:
            return []
        for offset, (page_index, start_y) in enumerate(suffix[: question_count - last_number], start=1):
            starts.append(QuestionStart(number=last_number + offset, page_index=page_index, y=start_y))

    starts = dedupe_starts(starts)
    starts = [start for start in starts if 1 <= start.number <= question_count]
    if coverage(starts) != question_count:
        return []
    return sorted(starts, key=lambda item: item.number)


def _cached_page_rows(doc: fitz.Document, qp_pdf_path: str) -> list[tuple[int, float, float, str]]:
    page_cache = load_cached_page_ocr(qp_pdf_path)
    rows: list[tuple[int, float, float, str]] = []

    for page_no, cached in sorted(page_cache.items()):
        page_index = page_no - 1
        if page_index <= 0 or page_index >= doc.page_count:
            continue

        page = doc[page_index]
        image_width = max(int(cached["image_width"]), 1)
        image_height = max(int(cached["image_height"]), 1)
        scale_x = image_width / max(float(page.rect.width), 1.0)
        scale_y = image_height / max(float(page.rect.height), 1.0)

        buckets: list[dict] = []
        for line in sorted(cached["lines"], key=lambda item: (float(item.get("y", 0) or 0), float(item.get("x", 0) or 0))):
            text = normalize_text(str(line.get("text") or ""))
            if not text:
                continue

            x0 = float(line.get("x", 0) or 0) / scale_x
            y0 = float(line.get("y", 0) or 0) / scale_y
            if y0 < 50 or y0 > page.rect.height - 40:
                continue

            placed = False
            for bucket in buckets:
                if abs(bucket["y"] - y0) <= 5:
                    bucket["items"].append((x0, text))
                    bucket["y"] = (bucket["y"] + y0) / 2.0
                    placed = True
                    break
            if not placed:
                buckets.append({"y": y0, "items": [(x0, text)]})

        for bucket in buckets:
            items = sorted(bucket["items"], key=lambda item: item[0])
            row_text = normalize_text(" ".join(text for _x0, text in items))
            if not row_text:
                continue
            rows.append((page_index, float(bucket["y"]), float(min(x0 for x0, _text in items)), row_text))

    return rows


def _is_multiple_choice_paper(doc: fitz.Document, qp_pdf_path: str, question_count: int) -> bool:
    if question_count < 20:
        return False

    page_cache = load_cached_page_ocr(qp_pdf_path)
    cover = page_cache.get(1)
    if cover:
        cover_text = normalize_text(" ".join(str(line.get("text") or "") for line in cover["lines"])).lower()
        if "multiple choice" in cover_text:
            return True

    first_page_text = normalize_text(doc[0].get_text("text")).lower() if doc.page_count else ""
    return "multiple choice" in first_page_text


def detect_multiple_choice_question_starts(
    doc: fitz.Document,
    qp_pdf_path: str,
    question_count: int,
) -> list[QuestionStart]:
    if not _is_multiple_choice_paper(doc, qp_pdf_path, question_count):
        return []

    rows = _cached_page_rows(doc, qp_pdf_path)
    if not rows:
        return []

    indexed_rows: list[dict] = []
    for idx, (page_index, y, x0, text) in enumerate(rows):
        lower_text = text.lower()
        if (
            "9701/" in text
            or "9231/" in text
            or "cucles" in lower_text
            or "[turn over" in lower_text
            or "permission to reproduce" in lower_text
        ):
            continue

        explicit = None
        match = re.match(r"^(\d{1,2})(?:\s+|(?=[A-Za-z]))", text)
        if match and x0 <= 85:
            number = int(match.group(1))
            if 1 <= number <= question_count and not re.match(r"^\d+\.\d", text):
                explicit = number

        option_like = bool(re.match(r"^(?:A|B|C|D)(?:\b|\s)", text))
        indexed_rows.append(
            {
                "idx": idx,
                "page_index": page_index,
                "y": y,
                "x0": x0,
                "text": text,
                "explicit": explicit,
                "option_like": option_like,
                "boundary": False,
            }
        )

    by_page: dict[int, list[dict]] = {}
    for row in indexed_rows:
        by_page.setdefault(int(row["page_index"]), []).append(row)

    for page_rows in by_page.values():
        prev = None
        for row in page_rows:
            gap = row["y"] - prev["y"] if prev is not None else 999.0
            if row["x0"] <= 100 and not row["option_like"] and (prev is None or gap >= 32):
                row["boundary"] = True
            prev = row

    boundary_rows = [row for row in indexed_rows if row["boundary"]]
    explicit_rows = [row for row in indexed_rows if row["explicit"] is not None]
    if not boundary_rows:
        return []

    selected: list[QuestionStart] = [
        QuestionStart(number=1, page_index=int(boundary_rows[0]["page_index"]), y=float(boundary_rows[0]["y"]))
    ]
    expected = 2
    last_idx = int(boundary_rows[0]["idx"])

    for row in explicit_rows:
        row_idx = int(row["idx"])
        if row_idx <= last_idx:
            continue

        observed = int(row["explicit"])
        if expected >= 10 and observed < 10 and observed == expected % 10:
            observed = expected
        if observed < expected:
            continue
        if observed > question_count:
            continue

        if observed > expected:
            between = [
                candidate
                for candidate in boundary_rows
                if last_idx < int(candidate["idx"]) < row_idx
            ]
            needed = observed - expected
            if len(between) < needed:
                continue
            for candidate in between[:needed]:
                selected.append(
                    QuestionStart(
                        number=expected,
                        page_index=int(candidate["page_index"]),
                        y=float(candidate["y"]),
                    )
                )
                expected += 1
                last_idx = int(candidate["idx"])

        selected.append(
            QuestionStart(
                number=expected,
                page_index=int(row["page_index"]),
                y=float(row["y"]),
            )
        )
        expected += 1
        last_idx = row_idx
        if expected > question_count:
            break

    if len(selected) != question_count:
        return []
    return selected


def longest_consecutive_chain(starts: list[QuestionStart]) -> list[QuestionStart]:
    if not starts:
        return []
    ordered = sorted(starts, key=lambda s: (s.page_index, s.y, s.number))
    n = len(ordered)
    dp = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if ordered[i].number == ordered[j].number + 1 and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                prev[i] = j
    best = max(range(n), key=lambda idx: dp[idx])
    chain: list[QuestionStart] = []
    while best != -1:
        chain.append(ordered[best])
        best = prev[best]
    chain.reverse()
    return chain


def coverage(starts: list[QuestionStart]) -> int:
    return len({start.number for start in starts})


def longest_consecutive_prefix(starts: list[QuestionStart]) -> int:
    if not starts:
        return 0
    numbers = sorted({start.number for start in starts})
    expected = 1
    for number in numbers:
        if number != expected:
            break
        expected += 1
    return expected - 1


def dedupe_starts(starts: list[QuestionStart]) -> list[QuestionStart]:
    ordered = sorted(starts, key=lambda s: (s.page_index, s.y, s.number))
    seen: set[tuple[int, int, int]] = set()
    deduped: list[QuestionStart] = []
    for start in ordered:
        key = (start.number, start.page_index, round(start.y))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(start)
    return deduped


def extend_chain_with_gaps(starts: list[QuestionStart], chain: list[QuestionStart]) -> list[QuestionStart]:
    if not chain:
        return []
    ordered = sorted(starts, key=lambda s: (s.page_index, s.y, s.number))
    by_sig = {(s.page_index, s.number, round(s.y, 1)): idx for idx, s in enumerate(ordered)}
    last_idx = by_sig[(chain[-1].page_index, chain[-1].number, round(chain[-1].y, 1))]
    extended = list(chain)
    last_num = chain[-1].number
    for cand in ordered[last_idx + 1 :]:
        if cand.number > last_num and cand.number - last_num <= 3:
            extended.append(cand)
            last_num = cand.number
    return extended


def infer_missing_starts(chain: list[QuestionStart]) -> list[QuestionStart]:
    if not chain:
        return []
    inferred = list(chain)

    first = chain[0]
    if first.number > 1 and first.page_index > 0:
        start_page = max(0, first.page_index - (first.number - 1))
        for num in range(1, first.number):
            inferred.append(QuestionStart(num, start_page + (num - 1), TOP_CONTENT_Y))

    for prev, curr in zip(chain, chain[1:]):
        gap = curr.number - prev.number
        if gap <= 1:
            continue
        page_gap = curr.page_index - prev.page_index
        for offset in range(1, gap):
            if page_gap <= 0:
                ratio = offset / gap
                interp_y = prev.y + (curr.y - prev.y) * ratio
                inferred.append(QuestionStart(prev.number + offset, prev.page_index, float(interp_y)))
                continue
            interp_page = prev.page_index + min(page_gap, max(1, math.ceil(page_gap * offset / gap)))
            inferred.append(QuestionStart(prev.number + offset, interp_page, TOP_CONTENT_Y))

    inferred.sort(key=lambda s: (s.number, s.page_index, s.y))
    by_number: dict[int, QuestionStart] = {}
    for start in inferred:
        by_number.setdefault(start.number, start)
    return sorted(by_number.values(), key=lambda s: (s.page_index, s.y))


def is_monotonic_page_order(starts: list[QuestionStart]) -> bool:
    if not starts:
        return False
    ordered = sorted(starts, key=lambda s: (s.page_index, s.y))
    numbers = [start.number for start in ordered]
    return numbers == sorted(numbers) and len(numbers) == len(set(numbers))


def is_plausible_starts(starts: list[QuestionStart], max_question: int) -> bool:
    if not is_monotonic_page_order(starts):
        return False
    numbers = [start.number for start in starts if 1 <= start.number <= max_question]
    if not numbers:
        return False
    unique = sorted(set(numbers))
    if unique[0] > 2:
        return False
    longest = 1
    current = 1
    for prev, curr in zip(unique, unique[1:]):
        if curr == prev + 1:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    if max_question <= 12:
        return len(unique) >= 4 and longest >= 3
    return len(unique) >= min(6, max_question) and longest >= 4


def build_best_starts(starts: list[QuestionStart], max_question: int) -> list[QuestionStart]:
    filtered = [start for start in starts if 1 <= start.number <= max_question]
    if not filtered:
        return []
    chain = longest_consecutive_chain(filtered)
    if not chain:
        return []
    chain = extend_chain_with_gaps(filtered, chain)
    inferred = infer_missing_starts(chain)
    return inferred if inferred else chain


def infer_trailing_starts(
    doc: fitz.Document,
    starts: list[QuestionStart],
    max_question: int,
) -> list[QuestionStart]:
    if not starts:
        return []

    ordered = sorted(starts, key=lambda s: (s.page_index, s.y))
    last = ordered[-1]
    if last.number >= max_question:
        return ordered

    prefix = longest_consecutive_prefix(ordered)
    if prefix < max(4, math.ceil(max_question * 0.55)):
        return ordered

    missing = max_question - last.number
    page_count = max(doc.page_count, 1)
    remaining_pages = max(0, page_count - 1 - last.page_index)
    bottom_y = doc[last.page_index].rect.height - BOTTOM_MARGIN - 20
    inferred = list(ordered)

    for offset in range(1, missing + 1):
        number = last.number + offset
        if remaining_pages > 0:
            page_step = math.ceil(remaining_pages * offset / missing)
            page_index = min(page_count - 1, last.page_index + page_step)
            y = TOP_CONTENT_Y if page_index > last.page_index else min(bottom_y, last.y + 24.0 * offset)
        else:
            y = min(bottom_y, last.y + max(22.0, (bottom_y - last.y) / max(missing, 1) * offset))
            page_index = last.page_index
        inferred.append(QuestionStart(number=number, page_index=page_index, y=float(y)))

    return sorted(inferred, key=lambda s: (s.page_index, s.y))


def candidate_score(starts: list[QuestionStart], max_question: int) -> tuple[int, int, int, int]:
    if not starts:
        return (-1, -1, -1, -1)
    unique = coverage(starts)
    prefix = longest_consecutive_prefix(starts)
    last_number = max(start.number for start in starts)
    starts_at_one = 1 if min(start.number for start in starts) == 1 else 0
    capped_last = min(last_number, max_question)
    return (prefix, unique, capped_last, starts_at_one)


def best_candidate(candidates: list[list[QuestionStart]], max_question: int) -> list[QuestionStart]:
    pool = [dedupe_starts(candidate) for candidate in candidates if candidate]
    if not pool:
        return []
    plausible = [candidate for candidate in pool if is_plausible_starts(candidate, max_question)]
    source = plausible or pool
    return max(source, key=lambda candidate: candidate_score(candidate, max_question))


def finalize_question_starts(
    doc: fitz.Document,
    starts: list[QuestionStart],
    max_question: int,
) -> list[QuestionStart]:
    filtered = [start for start in starts if 1 <= start.number <= max_question]
    if not filtered:
        return []

    candidate = best_candidate(
        [
            build_ordered_starts(filtered, max_question),
            build_best_starts(filtered, max_question),
            filtered,
        ],
        max_question,
    )
    if not candidate:
        return []

    completed = infer_trailing_starts(doc, candidate, max_question)
    final = best_candidate(
        [
            build_ordered_starts(completed, max_question),
            build_best_starts(completed, max_question),
            completed,
        ],
        max_question,
    )
    if not final:
        final = completed

    by_number: dict[int, QuestionStart] = {}
    for start in sorted(final, key=lambda s: (s.number, s.page_index, s.y)):
        by_number.setdefault(start.number, start)
    return sorted(by_number.values(), key=lambda s: (s.page_index, s.y))


def build_ordered_starts(starts: list[QuestionStart], max_question: int) -> list[QuestionStart]:
    filtered = [start for start in starts if 1 <= start.number <= max_question]
    if not filtered:
        return []

    by_number: dict[int, list[QuestionStart]] = {}
    for start in sorted(filtered, key=lambda s: (s.number, s.page_index, s.y)):
        by_number.setdefault(start.number, []).append(start)

    numbers = sorted(by_number)
    first_number = numbers[0]
    if first_number > 2:
        return []

    selected: list[QuestionStart] = []
    prev: QuestionStart | None = None
    current_number = 1

    if 1 not in by_number:
        first_actual = by_number[first_number][0]
        if first_number != 2 or first_actual.page_index == 0:
            return []
        inferred = QuestionStart(1, max(0, first_actual.page_index - 1), TOP_CONTENT_Y)
        selected.append(inferred)
        prev = inferred
        current_number = 2

    max_number = numbers[-1]
    while current_number <= max_number:
        candidates = by_number.get(current_number, [])
        chosen = None
        for candidate in candidates:
            if prev is None or (candidate.page_index, candidate.y) > (prev.page_index, prev.y):
                chosen = candidate
                break

        if chosen is not None:
            selected.append(chosen)
            prev = chosen
            current_number += 1
            continue

        if prev is None:
            break

        next_actual_number = None
        next_actual = None
        for future_number in range(current_number + 1, max_number + 1):
            for candidate in by_number.get(future_number, []):
                if (candidate.page_index, candidate.y) > (prev.page_index, prev.y):
                    next_actual_number = future_number
                    next_actual = candidate
                    break
            if next_actual is not None:
                break

        if next_actual is None or next_actual_number is None:
            break

        gap = next_actual_number - prev.number
        offset = current_number - prev.number
        if gap <= 1 or offset <= 0:
            break

        page_gap = next_actual.page_index - prev.page_index
        if page_gap <= 0:
            ratio = offset / gap
            interp_y = prev.y + (next_actual.y - prev.y) * ratio
            inferred = QuestionStart(current_number, prev.page_index, float(interp_y))
        else:
            interp_page = prev.page_index + min(page_gap, max(1, math.ceil(page_gap * offset / gap)))
            inferred = QuestionStart(current_number, interp_page, TOP_CONTENT_Y)

        selected.append(inferred)
        prev = inferred
        current_number += 1

    return selected


def extract_ocr_text(image_paths: list[Path]) -> str:
    parts: list[str] = []
    for image_path in image_paths[:2]:
        result, _ = ocr_engine()(str(image_path))
        if not result:
            continue
        words = [item[1] for item in result if len(item) >= 2 and item[1]]
        if words:
            parts.append(" ".join(words))
    return normalize_text(" ".join(parts))


def merged_question_starts(doc: fitz.Document) -> list[QuestionStart]:
    return merged_question_starts_for_limit(doc, 40)


def merged_question_starts_for_limit(
    doc: fitz.Document,
    max_question: int,
    qp_pdf_path: str | None = None,
) -> list[QuestionStart]:
    if qp_pdf_path:
        mcq_starts = detect_multiple_choice_question_starts(doc, qp_pdf_path, max_question)
        if coverage(mcq_starts) >= max_question:
            return mcq_starts

        structured_starts = detect_structured_question_starts_from_page_signals(doc, qp_pdf_path, max_question)
        if coverage(structured_starts) >= max_question:
            return structured_starts

    text_starts = detect_question_starts(doc)
    text_candidates = [
        build_ordered_starts(text_starts, max_question),
        build_best_starts(text_starts, max_question),
    ]
    best_text = best_candidate(text_candidates, max_question)
    completed_text = dedupe_starts(infer_trailing_starts(doc, best_text, max_question)) if best_text else []
    if completed_text and coverage(completed_text) >= max_question:
        return finalize_question_starts(doc, completed_text, max_question)

    cached_starts = detect_question_starts_cached_ocr(doc, qp_pdf_path, max_question) if qp_pdf_path else []
    cached_candidates = [
        build_ordered_starts(cached_starts, max_question),
        build_best_starts(cached_starts, max_question),
        build_ordered_starts(dedupe_starts(text_starts + cached_starts), max_question),
        build_best_starts(dedupe_starts(text_starts + cached_starts), max_question),
    ]
    best_cached = best_candidate(text_candidates + cached_candidates, max_question)
    completed_cached = dedupe_starts(infer_trailing_starts(doc, best_cached, max_question)) if best_cached else completed_text
    if completed_cached and coverage(completed_cached) >= max_question:
        return finalize_question_starts(doc, completed_cached, max_question)

    return finalize_question_starts(doc, completed_cached, max_question)


def extract_question_text(doc: fitz.Document, starts: list[QuestionStart], idx: int) -> str:
    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    parts: list[str] = []
    end_page_index = next_start.page_index if next_start else doc.page_count - 1
    for page_index in range(start.page_index, end_page_index + 1):
        page = doc[page_index]
        page_bottom = page.rect.height - BOTTOM_MARGIN
        top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
        bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
        rect = fitz.Rect(0, max(0, top_y), page.rect.width, max(top_y + 1, bottom_y))
        text = page.get_text("text", clip=rect)
        if text.strip():
            parts.append(text)
    return normalize_text("\n".join(parts))


def question_page_numbers(doc: fitz.Document, starts: list[QuestionStart], idx: int) -> list[int]:
    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    end_page_index = next_start.page_index if next_start else doc.page_count - 1
    return list(range(start.page_index + 1, end_page_index + 2))


def extract_question_cached_ocr_text(
    doc: fitz.Document,
    starts: list[QuestionStart],
    idx: int,
    page_cache: dict[int, dict],
) -> str:
    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    parts: list[str] = []
    end_page_index = next_start.page_index if next_start else doc.page_count - 1

    for page_index in range(start.page_index, end_page_index + 1):
        cached = page_cache.get(page_index + 1)
        if not cached:
            continue

        page = doc[page_index]
        image_height = max(int(cached["image_height"]), 1)
        scale_y = image_height / max(float(page.rect.height), 1.0)
        page_bottom = page.rect.height - BOTTOM_MARGIN
        top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
        bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
        top_px = max(0.0, top_y * scale_y)
        bottom_px = max(top_px + 1.0, bottom_y * scale_y)

        for line in cached["lines"]:
            center_y = float(line.get("y", 0) or 0) + (float(line.get("height", 0) or 0) / 2.0)
            if top_px <= center_y <= bottom_px:
                parts.append(str(line.get("text") or ""))

    return normalize_text(" ".join(parts))


def extract_question_ocr_text(doc: fitz.Document, starts: list[QuestionStart], idx: int) -> str:
    start = starts[idx]
    next_start = starts[idx + 1] if idx + 1 < len(starts) else None
    end_page_index = next_start.page_index if next_start else doc.page_count - 1
    parts: list[str] = []

    for page_index in range(start.page_index, min(end_page_index + 1, start.page_index + 2)):
        page = doc[page_index]
        page_bottom = page.rect.height - BOTTOM_MARGIN
        top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
        bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
        clip = fitz.Rect(0, max(0, top_y), page.rect.width, max(top_y + 1, bottom_y))
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
        result, _ = ocr_engine()(pix.tobytes("png"))
        if not result:
            continue
        text = " ".join(item[1] for item in result if len(item) >= 2 and item[1])
        if text:
            parts.append(text)

    return normalize_text(" ".join(parts))


def iter_qp_papers() -> list[tuple[str, str, str, str]]:
    seen: set[tuple[str, str, str, str]] = set()
    for pdf_path in sorted(settings.papers_root.glob("*/*/*/qp/*/*.pdf")):
        try:
            subject, year, season, qp_dir, paper, _filename = pdf_path.relative_to(settings.papers_root).parts
        except ValueError:
            continue
        if qp_dir != "qp":
            continue
        seen.add((subject, year, season, paper))
    return sorted(seen)


def build_rows_for_paper(subject: str, year: str, season: str, paper: str) -> list[dict]:
    qp_pdf_dir = settings.papers_root / subject / year / season / "qp" / paper
    qp_candidates = sorted(qp_pdf_dir.glob("*.pdf"))
    if not qp_candidates:
        return []

    qp_pdf_path = qp_candidates[0]
    ms_pdf_path = settings.papers_root / subject / year / season / "ms" / paper / qp_pdf_path.name.replace("_qp_", "_ms_")
    ms_pdf_value = str(ms_pdf_path) if ms_pdf_path.exists() else None

    doc = fitz.open(qp_pdf_path)
    default_max_question = expected_question_limit(subject, paper)
    inferred_question_count = infer_question_count_from_ms(ms_pdf_value, default_max_question) if ms_pdf_value else None
    max_question = inferred_question_count or default_max_question
    starts = manual_question_starts(subject, year, season, paper)
    if not starts:
        starts = merged_question_starts_for_limit(doc, max_question, str(qp_pdf_path))
    starts = [start for start in starts if 1 <= start.number <= max_question]

    opener_starts = detect_question_starts_from_page_openers(doc, str(qp_pdf_path), max_question)
    opener_starts = finalize_question_starts(doc, opener_starts, max_question) if opener_starts else []
    if not starts:
        starts = opener_starts
    elif opener_starts:
        if coverage(opener_starts) > coverage(starts):
            starts = opener_starts
        elif coverage(opener_starts) == coverage(starts) and (
            looks_like_cover_page_false_starts(starts) or has_implausible_adjacent_starts(starts)
        ):
            starts = opener_starts

    index_by_no = {start.number: idx for idx, start in enumerate(starts)}
    page_cache = load_cached_page_ocr(str(qp_pdf_path))

    rows: list[dict] = []
    try:
        for start in starts:
            idx = index_by_no.get(start.number)
            if idx is None:
                continue

            question_no = start.number
            text_content = extract_question_text(doc, starts, idx)
            text_is_noisy = needs_ocr(text_content)
            normalized_text = normalize_text(text_content)
            weak_text = (
                len(normalized_text) < 60
                or len(normalized_text.split()) < 10
                or normalized_text in {f"question {question_no}", f"q {question_no}"}
            )
            ocr_text = ""
            if text_is_noisy or weak_text:
                ocr_text = extract_question_cached_ocr_text(doc, starts, idx, page_cache)
            if (text_is_noisy or weak_text) and ocr_text:
                text_content = ocr_text
            page_numbers = question_page_numbers(doc, starts, idx)
            preview_source = ocr_text if ocr_text else text_content
            searchable_text = preview_source or text_content or ocr_text
            preview = (searchable_text or f"Question {question_no}")[:240]
            embedding_source = normalize_text(
                " ".join(
                    part
                    for part in [
                        searchable_text,
                        f"subject {subject}",
                        f"year 20{year}",
                        f"season {season}",
                        f"paper {paper}",
                        f"question {question_no}",
                    ]
                    if part
                )
            )

            rows.append(
                {
                    "id": f"{subject}_{year}_{season}_{paper}_q{question_no:02d}",
                    "subject": subject,
                    "year": year,
                    "season": season,
                    "paper": paper,
                    "question_no": question_no,
                    "qp_pdf_path": str(qp_pdf_path),
                    "ms_pdf_path": ms_pdf_value,
                    "page_numbers_json": json.dumps(page_numbers, ensure_ascii=True),
                    "image_paths_json": json.dumps([], ensure_ascii=True),
                    "text_content": text_content,
                    "text_norm": normalize_search_text(text_content),
                    "ocr_text": ocr_text,
                    "ocr_norm": normalize_search_text(ocr_text),
                    "text_preview": preview,
                    "hash_json": json.dumps([], ensure_ascii=True),
                    "embedding_source": embedding_source,
                    "image_embedding_json": None,
                }
            )
    finally:
        doc.close()
    return rows


def merge_duplicate_rows(rows: list[dict]) -> tuple[list[dict], int]:
    merged: dict[str, dict] = {}
    collisions = 0

    for row in rows:
        existing = merged.get(row["id"])
        if existing is None:
            merged[row["id"]] = row
            continue

        collisions += 1
        existing_pages = sorted(
            {
                int(page_no)
                for page_no in json.loads(existing["page_numbers_json"] or "[]")
                + json.loads(row["page_numbers_json"] or "[]")
            }
        )
        existing["page_numbers_json"] = json.dumps(existing_pages, ensure_ascii=True)

        existing_text = existing.get("text_content", "")
        row_text = row.get("text_content", "")
        if is_garbled_text(existing_text) and not is_garbled_text(row_text):
            existing["text_content"] = row_text
        elif len(row_text) > len(existing_text):
            existing["text_content"] = row["text_content"]
        existing["text_norm"] = normalize_search_text(existing.get("text_content", ""))
        if len(row.get("ocr_text", "")) > len(existing.get("ocr_text", "")):
            existing["ocr_text"] = row["ocr_text"]
        existing["ocr_norm"] = normalize_search_text(existing.get("ocr_text", ""))
        existing_preview = existing.get("text_preview", "")
        row_preview = row.get("text_preview", "")
        if is_garbled_text(existing_preview) and not is_garbled_text(row_preview):
            existing["text_preview"] = row_preview
        elif len(row_preview) > len(existing_preview):
            existing["text_preview"] = row["text_preview"]
        if row.get("ms_pdf_path") and not existing.get("ms_pdf_path"):
            existing["ms_pdf_path"] = row["ms_pdf_path"]

    return list(merged.values()), collisions


def build_index() -> int:
    init_db()
    with get_conn() as conn:
        existing_vectors = {
            row["id"]: (row["embedding_json"], row["image_embedding_json"])
            for row in conn.execute("SELECT id, embedding_json, image_embedding_json FROM questions")
        }
    rows = []
    papers = iter_qp_papers()
    total = len(papers)
    for idx, (subject, year, season, paper) in enumerate(papers, start=1):
        paper_rows = build_rows_for_paper(subject, year, season, paper)
        rows.extend(paper_rows)
        print(
            f"indexed={idx}/{total} key={subject}/{year}/{season}/{paper} rows={len(paper_rows)} total_rows={len(rows)}",
            flush=True,
        )
    rows, collisions = merge_duplicate_rows(rows)
    if collisions:
        print(f"deduped_duplicate_rows={collisions} final_rows={len(rows)}", flush=True)
    for row in rows:
        embedding_json, image_embedding_json = existing_vectors.get(row["id"], (None, None))
        row.pop("embedding_source", None)
        row["embedding_json"] = embedding_json
        row["image_embedding_json"] = image_embedding_json
    replace_questions(rows)
    return len(rows)
