import re

RED_FLAGS = [
    r"verify (your|my) account",
    r"password (expired|reset|confirm)",
    r"urgent|immediately|act now|limited time",
    r"unusual login attempt",
    r"click (here|link)",
    r"wire transfer|gift card|bitcoin|crypto",
    r"update billing|payment declined",
]

compiled = [re.compile(pat, re.IGNORECASE) for pat in RED_FLAGS]

def heuristic_flags(text: str):
    hits = []
    for pat in compiled:
        m = pat.search(text or "")
        if m:
            hits.append(pat.pattern)
    return hits