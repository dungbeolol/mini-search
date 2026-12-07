"""Validate and decode uploaded files. Every file gets an explicit verdict so the UI never fails silently."""
import re
import unicodedata

MAX_FILE_BYTES = 2 * 1024 * 1024        # per file
MAX_DOCS = 100                          # per session
MAX_TOTAL_BYTES = 20 * 1024 * 1024      # per session (sum of stored text, in UTF-8 bytes)

# Tried in order when a file is not valid UTF-8. cp1258 = Windows Vietnamese, cp1252 = Western Europe.
FALLBACK_ENCODINGS = ("cp1258", "cp1252")


def clean_name(filename: str) -> str:
    """Base name only (drops any directory part, either separator) with control characters removed."""
    name = re.split(r"[\\/]", filename or "")[-1]
    return "".join(c for c in name if c.isprintable()).strip()


def decode_text(raw: bytes):
    """Return (text, encoding_label). Raises ValueError with a user-facing reason if it is not text."""
    if b"\x00" in raw[:8192] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError("không phải tệp văn bản (chứa byte nhị phân)")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            raise ValueError("mã hóa UTF-16 không hợp lệ")
    try:
        return raw.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        pass
    for enc in FALLBACK_ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("không đọc được mã hóa (hãy lưu lại dưới dạng UTF-8)")


def ingest(files, existing: dict):
    """files: iterable of (filename, raw_bytes_or_None_if_too_big).
    Returns (accepted {name: text}, report [{name, status, message}]) where status is
    added | replaced | warning | skipped. `existing` is the session's current {name: text}."""
    accepted, report = {}, []
    total = sum(len(t.encode("utf-8")) for n, t in existing.items())
    for filename, raw in files:
        name = clean_name(filename)

        def skip(msg):
            report.append({"name": name or filename or "(không tên)", "status": "skipped", "message": msg})

        if not name:
            skip("tên tệp trống")
        elif not name.lower().endswith(".txt"):
            skip("chỉ nhận tệp .txt")
        elif raw is None:
            skip(f"vượt giới hạn {MAX_FILE_BYTES // (1024 * 1024)} MB")
        elif not raw.strip():
            skip("tệp rỗng")
        else:
            try:
                text, enc = decode_text(raw)
            except ValueError as e:
                skip(str(e))
                continue
            text = unicodedata.normalize("NFC", text)
            if not text.strip():
                skip("tệp rỗng")
                continue
            old = accepted.get(name, existing.get(name))
            new_total = total - (len(old.encode("utf-8")) if old is not None else 0) + len(text.encode("utf-8"))
            if old is None and len(existing.keys() | accepted.keys()) >= MAX_DOCS:
                skip(f"đã đủ {MAX_DOCS} tài liệu")
            elif new_total > MAX_TOTAL_BYTES:
                skip(f"vượt tổng dung lượng {MAX_TOTAL_BYTES // (1024 * 1024)} MB")
            else:
                total = new_total
                accepted[name] = text
                if old is not None:
                    msg = "đã ghi đè tệp cùng tên"
                    if enc != "utf-8":
                        msg += f" (không phải UTF-8, đã đọc bằng {enc}; kiểm tra lại dấu tiếng Việt)"
                    report.append({"name": name, "status": "replaced", "message": msg})
                elif enc != "utf-8":
                    report.append({"name": name, "status": "warning",
                                   "message": f"không phải UTF-8, đã đọc bằng {enc}; kiểm tra lại dấu tiếng Việt"})
                else:
                    report.append({"name": name, "status": "added", "message": "đã thêm"})
    return accepted, report
