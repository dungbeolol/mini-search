from dataclasses import dataclass


@dataclass
class Chunk:
    id: int
    doc: str
    text: str


def split_words(text: str, size: int = 60, overlap: int = 15) -> list[str]:
    """Sliding word window; overlap keeps sentences that straddle a boundary retrievable."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = max(1, size - overlap)
    out = []
    for i in range(0, len(words), step):
        out.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
    return out
