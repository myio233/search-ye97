import smtplib
from email.message import EmailMessage
from email.utils import formataddr

from .config import settings


class EmailDeliveryError(RuntimeError):
    pass


def send_verification_email(email: str, code: str) -> None:
    if not settings.smtp_host or not settings.smtp_from_email:
        raise EmailDeliveryError("邮件服务未配置，请先设置 SMTP 参数")

    message = EmailMessage()
    message["Subject"] = "Ye97 Search 邮箱验证码"
    message["From"] = formataddr((settings.smtp_from_name, settings.smtp_from_email))
    message["To"] = email
    message.set_content(
        "\n".join(
            [
                "你正在注册 Ye97 Search 账号。",
                f"验证码：{code}",
                f"有效期：{settings.verification_code_ttl_minutes} 分钟",
                "如果这不是你的操作，请忽略这封邮件。",
            ]
        )
    )

    try:
        if settings.smtp_use_ssl:
            smtp: smtplib.SMTP = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=15)
        else:
            smtp = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15)

        with smtp:
            if settings.smtp_use_tls and not settings.smtp_use_ssl:
                smtp.starttls()
            if settings.smtp_username:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
    except Exception as exc:
        raise EmailDeliveryError(f"验证码发送失败: {exc}") from exc
