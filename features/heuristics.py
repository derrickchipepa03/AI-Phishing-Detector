import re

RED_FLAGS = [
    r"verify your account",
    r"password.*(reset|expired|confirm)",
    r"(unusual|suspicious) login",
    r"click here",
    r"urgent|immediately|24h|24 hours",
    r"bank (details|account)",
    r"invoice #?\d+",
    r"bit\.ly|tinyurl|shorturl|ow\.ly",
]

compiled = [re.compile(pat, re.I) for pat in RED_FLAGS]

def heuristic_flags(text: str):
    return [pat.pattern for pat in compiled if pat.search(text or "")]