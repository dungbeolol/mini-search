import re
import unicodedata

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set((
    "a an and are as at be but by for from has have he her his i if in into is it its of on or she so "
    "that the their them then there these they this to was we were what when which who will with you your "
    "và của là có không được cho một những các này đó khi thì mà để trong với tại từ như cũng đã sẽ đang "
    "rất nên hay hoặc bị về theo ra vào lên nhưng nếu vì do bởi nó họ chúng tôi ta"
).split())


def normalize(tok: str, fold: bool = False) -> str:
    tok = unicodedata.normalize("NFC", tok.lower())
    if fold:
        tok = unicodedata.normalize("NFD", tok)
        tok = "".join(c for c in tok if not unicodedata.combining(c)).replace("đ", "d")
    return tok


def tokenize(text: str, fold: bool = False, use_stop: bool = True) -> list[str]:
    stop = {normalize(w, fold) for w in STOP}
    out = []
    # NFC *before* splitting: in NFD text the combining marks are not \w, so the regex would cut "ngược" into pieces.
    for m in TOKEN_RE.finditer(unicodedata.normalize("NFC", text)):
        t = normalize(m.group(), fold)
        if use_stop and t in stop:
            continue
        if len(t) < 2 and not t.isdigit():
            continue
        out.append(t)
    return out

