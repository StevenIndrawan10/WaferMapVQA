import re


def tokens(s):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def jaccard(a, b):
    A, B = tokens(a), tokens(b)
    if not A and not B:
        return 1.0
    return len(A & B) / max(len(A | B), 1)


def norm_text(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%.\- ]", " ", (s or "").lower())).strip()


def dir_tokens(s):
    """Compass tokens in a string (N, NE, ...), ignoring orientation pairs like N-S."""
    s2 = re.sub(r"\b(NE-SW|NW-SE|E-W|N-S)\b", " ", s or "")
    out = re.findall(r"(?<![A-Za-z-])(NE|NW|SE|SW|N|E|S|W)(?![A-Za-z-])", s2)
    words = {"north": "N", "south": "S", "east": "E", "west": "W", "northeast": "NE", "northwest": "NW",
             "southeast": "SE", "southwest": "SW", "upper": "N", "top": "N", "lower": "S", "bottom": "S",
             "left": "W", "right": "E"}
    low = (s or "").lower().replace("-", "")
    for w, d in words.items():
        if re.search(rf"\b{w}\b", low):
            out.append(d)
    return out
