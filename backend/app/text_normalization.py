from __future__ import annotations

import re
import unicodedata


_TRANSLATION_MAP = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "₊": "+",
        "₋": "-",
        "₌": "=",
        "⁺": "+",
        "⁻": "-",
        "⁼": "=",
        "−": "-",
        "–": "-",
        "—": "-",
        "≤": "<=",
        "≥": ">=",
        "≦": "<=",
        "≧": ">=",
        "≠": "!=",
        "≈": "~",
        "×": "x",
        "·": ".",
    }
)

_PRESERVED_SYMBOLS = {
    "+",
    "-",
    "=",
    "<",
    ">",
    "~",
    "%",
    "/",
    ".",
    ":",
    "!",
    "_",
    "^",
    "±",
    "°",
    "(",
    ")",
    "[",
    "]",
}


def normalize_text(value: str) -> str:
    if not value:
        return ""

    value = unicodedata.normalize("NFKC", value).translate(_TRANSLATION_MAP).casefold()
    parts: list[str] = []

    for ch in value:
        category = unicodedata.category(ch)
        if ch.isspace():
            parts.append(" ")
        elif category.startswith("L") or category.startswith("N") or ch == "_":
            parts.append(ch)
        elif ch in _PRESERVED_SYMBOLS:
            parts.append(ch)
        else:
            parts.append(" ")

    normalized = "".join(parts)
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    normalized = re.sub(r"\s*(>=|<=|!=|±)\s*", r" \1 ", normalized)
    normalized = re.sub(r"\s*([+\-/:%.^~>()\[\]])\s*", r" \1 ", normalized)
    normalized = re.sub(r"\s*([<>])\s*", r" \1 ", normalized)
    normalized = normalized.replace("> =", ">=").replace("< =", "<=")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()
