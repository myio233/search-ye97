import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import time

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import settings
from .db import get_conn
from .emailer import EmailDeliveryError, send_verification_email

_bearer = HTTPBearer(auto_error=False)
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,31}$")
_PASSWORD_ITERATIONS = 200_000


class AuthValidationError(ValueError):
    pass


class UserExistsError(AuthValidationError):
    pass


class VerificationCodeError(AuthValidationError):
    pass


def _sign(payload: str) -> str:
    return hmac.new(
        settings.auth_secret.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()


def create_token(username: str) -> str:
    expires = int(time.time()) + settings.token_ttl_days * 86400
    payload = f"{username}:{expires}"
    sig = _sign(payload)
    raw = f"{payload}:{sig}"
    return base64.urlsafe_b64encode(raw.encode()).decode()


def decode_token(token: str) -> str | None:
    """Return username if token is valid and unexpired, else None."""
    try:
        raw = base64.urlsafe_b64decode(token.encode() + b"==").decode()
        # format: username:expires:sig (sig itself may contain colons? no — it's hex)
        # split from right to isolate sig (64-char hex) then the rest
        idx = raw.rfind(":")
        if idx == -1:
            return None
        sig = raw[idx + 1:]
        payload = raw[:idx]
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        parts = payload.split(":", 1)
        if len(parts) != 2:
            return None
        username, expires_str = parts
        if int(expires_str) < int(time.time()):
            return None
        return username
    except Exception:
        return None


def normalize_username(username: str) -> str:
    return username.strip().lower()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_username(username: str) -> str:
    cleaned = username.strip()
    if not _USERNAME_RE.fullmatch(cleaned):
        raise AuthValidationError("用户名需为 3-32 位，只能包含字母、数字、点、下划线或连字符")
    return cleaned


def validate_email(email: str) -> str:
    cleaned = normalize_email(email)
    if not _EMAIL_RE.fullmatch(cleaned):
        raise AuthValidationError("邮箱格式不正确")
    return cleaned


def validate_password(password: str) -> str:
    if len(password) < 8:
        raise AuthValidationError("密码至少需要 8 位")
    return password


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        _PASSWORD_ITERATIONS,
    )
    encoded = base64.urlsafe_b64encode(digest).decode()
    return f"pbkdf2_sha256${_PASSWORD_ITERATIONS}${salt}${encoded}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt, expected = stored_hash.split("$", 3)
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        int(iterations),
    )
    actual = base64.urlsafe_b64encode(digest).decode()
    return hmac.compare_digest(actual, expected)


def _hash_verification_code(email: str, code: str) -> str:
    payload = f"{normalize_email(email)}:{code}"
    return _sign(payload)


def send_email_code(email: str) -> dict[str, int | str]:
    clean_email = validate_email(email)
    now = int(time.time())

    with get_conn() as conn:
        existing_user = conn.execute(
            "SELECT 1 FROM users WHERE email_normalized = ? LIMIT 1",
            (clean_email,),
        ).fetchone()
        if existing_user:
            raise UserExistsError("邮箱已注册")

        existing_code = conn.execute(
            """
            SELECT last_sent_at
            FROM email_verification_codes
            WHERE email_normalized = ?
            LIMIT 1
            """,
            (clean_email,),
        ).fetchone()
        if existing_code:
            remaining = settings.verification_code_cooldown_seconds - (now - existing_code["last_sent_at"])
            if remaining > 0:
                raise VerificationCodeError(f"发送过于频繁，请在 {remaining} 秒后重试")

    code = f"{secrets.randbelow(1_000_000):06d}"
    send_verification_email(clean_email, code)

    expires_at = now + settings.verification_code_ttl_minutes * 60
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO email_verification_codes (
                email_normalized, code_hash, expires_at, created_at, last_sent_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(email_normalized) DO UPDATE SET
                code_hash = excluded.code_hash,
                expires_at = excluded.expires_at,
                created_at = excluded.created_at,
                last_sent_at = excluded.last_sent_at
            """,
            (
                clean_email,
                _hash_verification_code(clean_email, code),
                expires_at,
                now,
                now,
            ),
        )

    return {
        "email": clean_email,
        "ttl_minutes": settings.verification_code_ttl_minutes,
        "cooldown_seconds": settings.verification_code_cooldown_seconds,
    }


def verify_email_code(email: str, code: str) -> None:
    clean_email = validate_email(email)
    clean_code = code.strip()
    if not re.fullmatch(r"\d{6}", clean_code):
        raise VerificationCodeError("请输入 6 位验证码")

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT code_hash, expires_at
            FROM email_verification_codes
            WHERE email_normalized = ?
            LIMIT 1
            """,
            (clean_email,),
        ).fetchone()

    if row is None:
        raise VerificationCodeError("请先发送邮箱验证码")
    if row["expires_at"] < int(time.time()):
        raise VerificationCodeError("验证码已过期，请重新发送")
    if not hmac.compare_digest(row["code_hash"], _hash_verification_code(clean_email, clean_code)):
        raise VerificationCodeError("验证码错误")


def clear_email_code(email: str) -> None:
    clean_email = normalize_email(email)
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM email_verification_codes WHERE email_normalized = ?",
            (clean_email,),
        )


def register_user(username: str, email: str, password: str) -> dict[str, str]:
    clean_username = validate_username(username)
    clean_email = validate_email(email)
    clean_password = validate_password(password)
    username_normalized = normalize_username(clean_username)
    email_normalized = normalize_email(clean_email)

    with get_conn() as conn:
        existing = conn.execute(
            """
            SELECT username_normalized, email_normalized
            FROM users
            WHERE username_normalized = ? OR email_normalized = ?
            LIMIT 1
            """,
            (username_normalized, email_normalized),
        ).fetchone()
        if existing:
            if existing["username_normalized"] == username_normalized:
                raise UserExistsError("用户名已存在")
            raise UserExistsError("邮箱已注册")

        try:
            conn.execute(
                """
                INSERT INTO users (
                    username, username_normalized, email, email_normalized,
                    password_hash, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_username,
                    username_normalized,
                    clean_email,
                    email_normalized,
                    hash_password(clean_password),
                    int(time.time()),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise UserExistsError("用户名或邮箱已存在") from exc

    return {"username": clean_username, "email": clean_email}


def authenticate_user(identifier: str, password: str) -> str | None:
    clean_identifier = identifier.strip()
    if not clean_identifier:
        raise AuthValidationError("请输入用户名或邮箱")
    if not password:
        raise AuthValidationError("请输入密码")

    identifier_normalized = clean_identifier.lower()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT username, password_hash
            FROM users
            WHERE username_normalized = ? OR email_normalized = ?
            LIMIT 1
            """,
            (identifier_normalized, identifier_normalized),
        ).fetchone()

    if row is None:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return row["username"]


def require_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    if creds is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    username = decode_token(creds.credentials)
    if username is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return username
