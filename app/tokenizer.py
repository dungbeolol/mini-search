import re
import unicodedata

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOP_EN = frozenset((
    "a an and are as at be but by for from has have he her his i if in into is it its of on or she so "
    "that the their them then there these they this to was we were what when which who will with you your"
).split())
STOP_VI = frozenset((
    "và của là có không được cho một những các này đó khi thì mà để trong với tại từ như cũng đã sẽ đang "
    "rất nên hay hoặc bị về theo ra vào lên nhưng nếu vì do bởi nó họ chúng tôi ta"
).split())
EN_HINTS = frozenset((
    "and are be but for from has have he her his i is it its she that the their them then there these "
    "they this was we were what when which who will with you your"
).split())
VI_SPECIFIC = frozenset("ăâđêôơư")
VI_COMBINING_MARKS = frozenset("\u0306\u0309\u031b\u0323")


def normalize(tok: str, fold: bool = False) -> str:
    tok = unicodedata.normalize("NFC", tok.lower())
    if fold:
        tok = unicodedata.normalize("NFD", tok)
        tok = "".join(c for c in tok if not unicodedata.combining(c)).replace("đ", "d")
    return tok


def tokenize(text: str, fold: bool = False, use_stop: bool = True) -> list[str]:
    text = unicodedata.normalize("NFC", text)
    raw_tokens = [m.group() for m in TOKEN_RE.finditer(text)]
    stop_en = {normalize(w, fold) for w in STOP_EN}
    stop_vi = {normalize(w, fold) for w in STOP_VI}

    decomposed = unicodedata.normalize("NFD", text)
    has_vietnamese_marks = (
        any(c in VI_SPECIFIC for c in text)
        or any(c in VI_COMBINING_MARKS for c in decomposed)
    )
    normalized_tokens = [normalize(t, fold) for t in raw_tokens]
    if has_vietnamese_marks or any(t in stop_vi for t in normalized_tokens):
        stop = stop_vi
    elif any(t in EN_HINTS for t in normalized_tokens):
        stop = stop_en
    else:
        stop = set()

    out = []
    # NFC *before* splitting: in NFD text the combining marks are not \w, so the regex would cut "ngược" into pieces.
    for t in normalized_tokens:
        if use_stop and t in stop:
            continue
        if len(t) < 2 and not t.isdigit():
            continue
        out.append(t)
    return out

