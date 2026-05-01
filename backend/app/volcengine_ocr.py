import base64
import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from PIL import Image

from .config import settings


class VolcengineOCRConfigError(RuntimeError):
    pass


class VolcengineOCRError(RuntimeError):
    pass


def _sha256_hex(value: bytes | str) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _hmac_bytes(key: bytes, value: str) -> bytes:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).digest()


def _encode_query(params: dict[str, str]) -> str:
    pairs = []
    for key in sorted(params):
        pairs.append(f"{quote(key, safe='-_.~')}={quote(params[key], safe='-_.~')}")
    return "&".join(pairs)


def _sign_headers(canonical_request: str, x_date: str) -> str:
    short_date = x_date[:8]
    credential_scope = (
        f"{short_date}/{settings.volcengine_ocr_region}/"
        f"{settings.volcengine_ocr_service}/request"
    )
    string_to_sign = (
        "HMAC-SHA256\n"
        f"{x_date}\n"
        f"{credential_scope}\n"
        f"{_sha256_hex(canonical_request)}"
    )
    secret = settings.volcengine_ocr_secret_access_key
    signing_key = _hmac_bytes(secret.encode("utf-8"), short_date)
    signing_key = _hmac_bytes(signing_key, settings.volcengine_ocr_region)
    signing_key = _hmac_bytes(signing_key, settings.volcengine_ocr_service)
    signing_key = _hmac_bytes(signing_key, "request")
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return (
        "HMAC-SHA256 "
        f"Credential={settings.volcengine_ocr_access_key_id}/{credential_scope}, "
        "SignedHeaders=content-type;host;x-content-sha256;x-date, "
        f"Signature={signature}"
    )


def _compress_image_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    if len(raw) <= 5_500_000:
        return raw

    image = Image.open(path)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    width, height = image.size
    for max_side in (2400, 2000, 1600, 1280):
        candidate = image.copy()
        candidate.thumbnail((max_side, max_side))
        buffer = BytesIO()
        candidate.save(buffer, format="JPEG", quality=85, optimize=True)
        data = buffer.getvalue()
        if len(data) <= 5_500_000:
            return data

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=70, optimize=True)
    return buffer.getvalue()


def _prepare_payload(path: Path) -> bytes:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".pdf"}:
        raw = _compress_image_bytes(path) if suffix != ".pdf" else path.read_bytes()
    else:
        raw = _compress_image_bytes(path)

    encoded = base64.b64encode(raw).decode("ascii")
    form = {
        "image_base64": encoded,
        "mode": settings.volcengine_ocr_mode,
        "filter_thresh": str(settings.volcengine_ocr_filter_thresh),
        "half_to_full": "true" if settings.volcengine_ocr_half_to_full else "false",
    }
    return urlencode(form).encode("utf-8")


def recognize_file(path: Path) -> dict:
    if not settings.volcengine_ocr_access_key_id or not settings.volcengine_ocr_secret_access_key:
        raise VolcengineOCRConfigError("Volcengine OCR credentials are not configured")

    body = _prepare_payload(path)
    payload_hash = _sha256_hex(body)
    x_date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    query = _encode_query(
        {
            "Action": settings.volcengine_ocr_action,
            "Version": settings.volcengine_ocr_version,
        }
    )
    canonical_headers = (
        f"content-type:application/x-www-form-urlencoded; charset=utf-8\n"
        f"host:{settings.volcengine_ocr_host}\n"
        f"x-content-sha256:{payload_hash}\n"
        f"x-date:{x_date}\n"
    )
    canonical_request = (
        "POST\n"
        "/\n"
        f"{query}\n"
        f"{canonical_headers}\n"
        "content-type;host;x-content-sha256;x-date\n"
        f"{payload_hash}"
    )
    authorization = _sign_headers(canonical_request, x_date)

    request = Request(
        url=f"https://{settings.volcengine_ocr_host}/?{query}",
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
            "Host": settings.volcengine_ocr_host,
            "X-Date": x_date,
            "X-Content-Sha256": payload_hash,
            "Authorization": authorization,
        },
        method="POST",
    )

    attempts = max(int(settings.volcengine_ocr_retry_attempts), 1)
    base_delay = max(float(settings.volcengine_ocr_retry_base_seconds), 0.1)

    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=settings.volcengine_ocr_timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as exc:
            last_exc = exc
            if exc.code != 429 or attempt >= attempts:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                detail = f"Volcengine OCR request failed: {exc}"
                if body:
                    detail = f"{detail} body={body}"
                raise VolcengineOCRError(detail) from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after:
                try:
                    delay = max(float(retry_after), base_delay)
                except ValueError:
                    delay = base_delay * attempt
            else:
                delay = base_delay * attempt
            time.sleep(delay)
        except Exception as exc:
            last_exc = exc
            raise VolcengineOCRError(f"Volcengine OCR request failed: {exc}") from exc
    else:
        raise VolcengineOCRError(f"Volcengine OCR request failed: {last_exc}")

    if payload.get("code") != 10000:
        message = payload.get("message") or payload.get("Message") or "Volcengine OCR failed"
        raise VolcengineOCRError(message)

    return payload


def extract_text_from_file(path: Path) -> str:
    payload = recognize_file(path)

    texts = payload.get("data", {}).get("line_texts") or []
    return " ".join(str(item).strip() for item in texts if str(item).strip())
