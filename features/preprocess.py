import re

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = s.lower()
    s = URL_RE.sub(" url ", s)
    s = HTML_RE.sub(" ", s)
    s = re.sub(r"\d+", " 0 ", s)
    s = re.sub(r"[^\w\s@.-]", " ", s)
    s = WS_RE.sub(" ", s).strip()
    return s