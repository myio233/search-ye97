import shutil
import time
import uuid
from functools import lru_cache
from pathlib import Path

import fitz
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .auth import (
    AuthValidationError,
    UserExistsError,
    authenticate_user,
    clear_email_code,
    create_token,
    register_user,
    require_auth,
    send_email_code,
    verify_email_code,
    VerificationCodeError,
)
from .config import FRONTEND_DIR, settings
from .db import decode_json_field, get_conn, init_db
from .emailer import EmailDeliveryError
from .embeddings import warmup_text_embeddings
from .image_embeddings import image_embedding_model, warmup_image_embedding
from .indexer import (
    BOTTOM_MARGIN,
    QUESTION_GAP,
    QUESTION_TOP_PAD,
    TOP_CONTENT_Y,
    build_index,
    expected_question_limit,
    merged_question_starts_for_limit,
)
from .local_ocr import ocr_engine, warmup_ocr
from .models import SearchResponse
from .search import (
    ImageSearchError,
    clear_search_caches,
    fallback_page_numbers,
    image_vector_index,
    image_vector_index_version,
    search_image,
    search_corpus,
    search_text,
    vector_index,
)


app = FastAPI(title="Ye97 Paper Search", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin] if settings.frontend_origin != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()
    ocr_engine()
    image_embedding_model()
    warmup_ocr()
    warmup_text_embeddings()
    warmup_image_embedding()
    search_corpus()
    vector_index()
    image_vector_index(image_vector_index_version())


app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")
app.mount("/media/papers", StaticFiles(directory=str(settings.papers_root)), name="papers")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/login")
def login_page():
    return FileResponse(FRONTEND_DIR / "login.html")


@app.get("/api/health")
def health():
    return {"ok": True, "name": "ye97-paper-search"}


class LoginRequest(BaseModel):
    identifier: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    email: str
    email_code: str
    password: str
    password_confirm: str


class SendCodeRequest(BaseModel):
    email: str


class UploadImageResponse(BaseModel):
    upload_id: str
    filename: str
    size: int


def cleanup_stale_prefetch_uploads(max_age_seconds: int = 24 * 3600) -> None:
    now = time.time()
    for path in settings.upload_dir.glob("prefetch_*"):
        try:
            if not path.is_file():
                continue
            if now - path.stat().st_mtime > max_age_seconds:
                path.unlink(missing_ok=True)
        except Exception:
            continue


def find_prefetch_upload(upload_id: str) -> Path | None:
    matches = list(settings.upload_dir.glob(f"prefetch_{upload_id}.*"))
    if not matches:
        return None
    return matches[0]


@app.post("/api/auth/send-code")
def send_code(body: SendCodeRequest):
    try:
        payload = send_email_code(body.email)
    except UserExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VerificationCodeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AuthValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmailDeliveryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True, **payload}


@app.post("/api/uploads/image", response_model=UploadImageResponse)
def upload_image(file: UploadFile = File(...), username: str = Depends(require_auth)):
    cleanup_stale_prefetch_uploads()
    ext = Path(file.filename or "upload.png").suffix or ".png"
    upload_id = uuid.uuid4().hex
    upload_path = settings.upload_dir / f"prefetch_{upload_id}{ext}"
    with upload_path.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    return UploadImageResponse(
        upload_id=upload_id,
        filename=file.filename or upload_path.name,
        size=upload_path.stat().st_size,
    )


@app.post("/api/auth/register")
def register(body: RegisterRequest):
    if body.password != body.password_confirm:
        raise HTTPException(status_code=400, detail="两次输入的密码不一致")
    try:
        verify_email_code(body.email, body.email_code)
        user = register_user(body.username, body.email, body.password)
        clear_email_code(body.email)
    except UserExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VerificationCodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AuthValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    token = create_token(user["username"])
    return {"token": token, "ttl_days": settings.token_ttl_days, "username": user["username"]}


@app.post("/api/auth/login")
def login(body: LoginRequest):
    try:
        username = authenticate_user(body.identifier, body.password)
    except AuthValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if username is None:
        raise HTTPException(status_code=401, detail="用户名/邮箱或密码错误")
    token = create_token(username)
    return {"token": token, "ttl_days": settings.token_ttl_days, "username": username}


@app.get("/api/auth/me")
def me(username: str = Depends(require_auth)):
    return {"username": username}


@app.post("/api/index")
def reindex(username: str = Depends(require_auth)):
    count = build_index()
    clear_search_caches()
    return {"ok": True, "count": count}


@app.get("/api/search/text", response_model=SearchResponse)
def text_search(q: str, limit: int = 20, offset: int = 0, username: str = Depends(require_auth)):
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    page_limit = min(max(limit, 1), 50)
    page_offset = max(offset, 0)
    results = search_text(query, page_limit + page_offset)
    total = len(results)
    return SearchResponse(total=total, offset=page_offset, limit=page_limit, results=results[page_offset : page_offset + page_limit])


def render_pdf_page(
    question_id: str,
    pdf_path: Path,
    page_no: int,
    *,
    clip_top: float | None = None,
    clip_bottom: float | None = None,
    cache_variant: str = "full",
):
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="source pdf not found")

    stat = pdf_path.stat()
    clip_key = "full"
    if clip_top is not None or clip_bottom is not None:
        clip_key = f"{(clip_top or 0.0):.1f}_{(clip_bottom or 0.0):.1f}"
    cache_key = f"{question_id}_{cache_variant}_p{page_no}_{clip_key}_{stat.st_mtime_ns}_{stat.st_size}.png"
    cache_path = settings.preview_cache_dir / cache_key
    if cache_path.exists():
        return FileResponse(cache_path, media_type="image/png")

    doc = fitz.open(pdf_path)
    try:
        if page_no > doc.page_count:
            raise HTTPException(status_code=404, detail="page not found")
        page = doc[page_no - 1]
        clip = None
        if clip_top is not None or clip_bottom is not None:
            top = max(0.0, float(clip_top or 0.0))
            bottom = float(clip_bottom or page.rect.height)
            bottom = min(float(page.rect.height), max(top + 1.0, bottom))
            clip = fitz.Rect(0, top, page.rect.width, bottom)
        pix = page.get_pixmap(
            matrix=fitz.Matrix(settings.preview_render_scale, settings.preview_render_scale),
            clip=clip,
            alpha=False,
        )
        pix.save(cache_path)
    finally:
        doc.close()

    return FileResponse(cache_path, media_type="image/png")


@app.get("/api/questions/{question_id}/pages/{page_no}.png")
def question_page_preview(question_id: str, page_no: int):
    if page_no <= 0:
        raise HTTPException(status_code=400, detail="invalid page number")

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, qp_pdf_path FROM questions WHERE id = ?",
            (question_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="question not found")

    return render_pdf_page(question_id, Path(row["qp_pdf_path"]), page_no)


@lru_cache(maxsize=4096)
def question_region_specs(
    question_id: str,
    subject: str,
    paper: str,
    question_no: int,
    qp_pdf_path: str,
    pdf_mtime_ns: int,
    pdf_size: int,
) -> tuple[tuple[int, float, float], ...]:
    del question_id, pdf_mtime_ns, pdf_size
    doc = fitz.open(qp_pdf_path)
    try:
        max_question = expected_question_limit(subject, paper)
        starts = merged_question_starts_for_limit(doc, max_question, qp_pdf_path)
        index_by_no = {start.number: idx for idx, start in enumerate(starts)}
        idx = index_by_no.get(question_no)
        if idx is None:
            return ()

        start = starts[idx]
        next_start = starts[idx + 1] if idx + 1 < len(starts) else None
        end_page_index = next_start.page_index if next_start else doc.page_count - 1
        regions: list[tuple[int, float, float]] = []
        for page_index in range(start.page_index, end_page_index + 1):
            page = doc[page_index]
            page_bottom = page.rect.height - BOTTOM_MARGIN
            top_y = start.y - QUESTION_TOP_PAD if page_index == start.page_index else TOP_CONTENT_Y
            bottom_y = next_start.y - QUESTION_GAP if next_start and page_index == next_start.page_index else page_bottom
            regions.append((page_index + 1, max(0.0, float(top_y)), max(float(top_y) + 1.0, float(bottom_y))))
        return tuple(regions)
    finally:
        doc.close()


@app.get("/api/questions/{question_id}/regions/{region_index}.png")
def question_region_preview(question_id: str, region_index: int):
    if region_index <= 0:
        raise HTTPException(status_code=400, detail="invalid region index")

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, subject, paper, question_no, qp_pdf_path
            FROM questions
            WHERE id = ?
            """,
            (question_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="question not found")

    pdf_path = Path(row["qp_pdf_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="source pdf not found")
    stat = pdf_path.stat()
    specs = question_region_specs(
        question_id,
        row["subject"],
        row["paper"],
        int(row["question_no"]),
        row["qp_pdf_path"],
        stat.st_mtime_ns,
        stat.st_size,
    )
    if not specs or region_index > len(specs):
        raise HTTPException(status_code=404, detail="question region not found")

    page_no, clip_top, clip_bottom = specs[region_index - 1]
    return render_pdf_page(
        question_id,
        pdf_path,
        page_no,
        clip_top=clip_top,
        clip_bottom=clip_bottom,
        cache_variant=f"region{region_index}",
    )


@app.get("/api/questions/{question_id}/preview/{preview_index}.png")
def question_preview_slot(question_id: str, preview_index: int):
    if preview_index <= 0:
        raise HTTPException(status_code=400, detail="invalid preview index")

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, subject, paper, question_no, qp_pdf_path, page_numbers_json
            FROM questions
            WHERE id = ?
            """,
            (question_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="question not found")

    page_numbers = decode_json_field(row["page_numbers_json"]) or list(
        fallback_page_numbers(
            row["subject"],
            row["paper"],
            row["qp_pdf_path"],
            int(row["question_no"]),
        )
    )
    if preview_index > len(page_numbers):
        raise HTTPException(status_code=404, detail="preview page not found")

    return render_pdf_page(question_id, Path(row["qp_pdf_path"]), int(page_numbers[preview_index - 1]))


@app.post("/api/search/image", response_model=SearchResponse)
def image_search(
    file: UploadFile | None = File(default=None),
    upload_id: str | None = Form(default=None),
    limit: int = Form(20),
    offset: int = Form(0),
    username: str = Depends(require_auth),
):
    cleanup_stale_prefetch_uploads()
    cleanup_after_search = False
    if upload_id:
        upload_path = find_prefetch_upload(upload_id)
        if upload_path is None or not upload_path.exists():
            raise HTTPException(status_code=404, detail="上传文件不存在，请重新选择图片")
    elif file is not None:
        ext = Path(file.filename or "upload.png").suffix or ".png"
        upload_path = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
        with upload_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        cleanup_after_search = True
    else:
        raise HTTPException(status_code=400, detail="missing upload file")
    try:
        try:
            page_limit = min(max(limit, 1), 50)
            page_offset = max(offset, 0)
            results = search_image(upload_path, page_limit + page_offset)
        except ImageSearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        total = len(results)
        return SearchResponse(
            total=total,
            offset=page_offset,
            limit=page_limit,
            results=results[page_offset : page_offset + page_limit],
        )
    finally:
        if cleanup_after_search:
            upload_path.unlink(missing_ok=True)
