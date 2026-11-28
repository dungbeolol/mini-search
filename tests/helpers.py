"""Shared test helpers."""
import unicodedata


def to_cp1258(text: str) -> bytes:
    """Encode like a real Windows-1258 file: the longest precomposed prefix of each letter that the code page
    has (e.g. 'ơ', 'ư') stays one byte, remaining tone marks become separate combining bytes."""
    out = bytearray()
    for ch in unicodedata.normalize("NFC", text):
        parts = unicodedata.normalize("NFD", ch)
        for i in range(len(parts), 0, -1):
            try:
                head = unicodedata.normalize("NFC", parts[:i]).encode("cp1258")
            except UnicodeEncodeError:
                continue
            out += head + b"".join(p.encode("cp1258") for p in parts[i:])
            break
        else:
            raise ValueError(f"cannot encode {ch!r} in cp1258")
    return bytes(out)
