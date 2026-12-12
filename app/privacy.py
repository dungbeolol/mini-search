"""Sensitive-document handling: files flagged as sensitive are never sent to a remote LLM (Gemini)."""
import os
import re
import unicodedata

# Hints matched against the accent-stripped file name ("Báo cáo bí mật.txt" -> "bao cao bi mat txt").
DEFAULT_HINTS = ("nhay cam", "bi mat", "mat khau", "noi bo", "rieng tu", "cccd",
                 "confidential", "private", "secret", "sensitive", "internal", "password")


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[-_.\s]+", " ", s)


def looks_sensitive(name: str) -> bool:
    """True if the file name suggests sensitive content. Extra hints: env SENSITIVE_NAME_HINTS="luong,hop dong"."""
    extra = [_fold(h).strip() for h in os.getenv("SENSITIVE_NAME_HINTS", "").split(",") if h.strip()]
    f = _fold(name)
    return any(h in f for h in (*DEFAULT_HINTS, *extra))
