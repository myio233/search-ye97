from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
STORAGE_DIR = BASE_DIR / "storage"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_DIR / ".env"), str(BASE_DIR / ".env")),
        extra="ignore",
    )

    backend_host: str = Field(default="127.0.0.1")
    backend_port: int = Field(default=8093)
    frontend_origin: str = Field(default="*")

    papers_root: Path = Field(default=BASE_DIR / "papers")
    sqlite_path: Path = Field(default=STORAGE_DIR / "paper_search.db")
    upload_dir: Path = Field(default=STORAGE_DIR / "uploads")
    preview_cache_dir: Path = Field(default=STORAGE_DIR / "preview_cache")
    upload_cache_dir: Path = Field(default=STORAGE_DIR / "upload_cache")
    search_corpus_cache_path: Path = Field(default=STORAGE_DIR / "search_corpus_cache.pkl")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    enable_semantic_search: bool = Field(default=True)
    image_embedding_model: str = Field(default="Qdrant/clip-ViT-B-32-vision")
    enable_image_vector_search: bool = Field(default=True)
    image_embedding_render_scale: float = Field(default=2.0)
    image_embedding_max_pages: int = Field(default=2)
    image_vector_search_limit: int = Field(default=96)
    image_vector_score_weight: float = Field(default=1.05)
    image_ocr_score_weight: float = Field(default=0.82)
    image_skip_clip_min_chars: int = Field(default=18)
    image_skip_clip_min_tokens: int = Field(default=4)

    # Auth
    auth_secret: str = Field(default="change-me-now")
    auth_password: str = Field(default="")
    token_ttl_days: int = Field(default=30)
    verification_code_ttl_minutes: int = Field(default=10)
    verification_code_cooldown_seconds: int = Field(default=60)

    # SMTP
    smtp_host: str = Field(default="")
    smtp_port: int = Field(default=587)
    smtp_username: str = Field(default="")
    smtp_password: str = Field(default="")
    smtp_from_email: str = Field(default="")
    smtp_from_name: str = Field(default="Ye97 Search")
    smtp_use_tls: bool = Field(default=True)
    smtp_use_ssl: bool = Field(default=False)

    # Volcengine OCR
    volcengine_ocr_access_key_id: str = Field(default="")
    volcengine_ocr_secret_access_key: str = Field(default="")
    volcengine_ocr_region: str = Field(default="cn-north-1")
    volcengine_ocr_service: str = Field(default="cv")
    volcengine_ocr_host: str = Field(default="visual.volcengineapi.com")
    volcengine_ocr_action: str = Field(default="OCRNormal")
    volcengine_ocr_version: str = Field(default="2020-08-26")
    volcengine_ocr_mode: str = Field(default="default")
    volcengine_ocr_filter_thresh: int = Field(default=80)
    volcengine_ocr_half_to_full: bool = Field(default=False)
    volcengine_ocr_timeout_seconds: int = Field(default=20)
    volcengine_ocr_retry_attempts: int = Field(default=8)
    volcengine_ocr_retry_base_seconds: float = Field(default=1.5)
    volcengine_ocr_page_render_scale: float = Field(default=1.5)
    volcengine_ocr_rebuild_concurrency: int = Field(default=1)
    volcengine_ocr_rebuild_delay_seconds: float = Field(default=1.2)
    upload_ocr_provider: str = Field(default="auto")
    local_ocr_pdf_render_scale: float = Field(default=1.5)
    local_ocr_image_max_side: int = Field(default=1200)
    preview_render_scale: float = Field(default=1.8)


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.preview_cache_dir.mkdir(parents=True, exist_ok=True)
settings.upload_cache_dir.mkdir(parents=True, exist_ok=True)
settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
