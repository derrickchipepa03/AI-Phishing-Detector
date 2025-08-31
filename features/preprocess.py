import re

_patterns = [
    (re.compile(r"\s+"), " "),
]

def clean_text(text: str) -> str:
    t = text.lower()
    for pat, repl in _patterns:
        t = pat.sub(repl, t)
    return t.strip()