"""Small text/SRT helpers shared by the runner: cue wrapping, hallucination and credit patterns,
SRT timestamps. Pure functions, no I/O."""
import re
from functools import lru_cache

import languages as L

MAX_CHARS_PER_LINE = 42
MAX_LINES = 2

def hallucinations():
    """Phrases Whisper invents over silence or music (lowercase, whole-cue match), for the active language."""
    return L.current()["halluc"]


def src_pat():
    """A subtitle-credit line is never speech: pattern of the active language."""
    return _compiled(L.current()["credit"])


@lru_cache(maxsize=None)
def _compiled(pattern):
    return re.compile(pattern, re.I)


DOT_PAT = re.compile(r"^\.\.\.$")
EMPTY_PAT = re.compile(r"^\s*$")


def ts_to_s(t: str) -> float:
    """'00:01:02,500' (or with '.') -> seconds."""
    t = t.replace(",", ":").replace(".", ":")
    p = t.split(":")
    ms = int(p[-1])
    s = int(p[-2])
    m = int(p[-3]) if len(p) > 3 else 0
    h = int(p[-4]) if len(p) > 4 else 0
    return h * 3600 + m * 60 + s + ms / 1000.0


def is_hallucination(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return True
    if t in hallucinations():
        return True
    # exact token loop: the same word >= 6 times in a row
    toks = t.split()
    return len(toks) >= 6 and len(set(toks)) == 1


def wrap_text(text: str) -> str:
    raw_words = text.split()
    # hard-split long words with no spaces (e.g. 100-char URLs) at 42 chars
    words: list[str] = []
    for w in raw_words:
        while len(w) > MAX_CHARS_PER_LINE:
            words.append(w[:MAX_CHARS_PER_LINE])
            w = w[MAX_CHARS_PER_LINE:]
        if w:
            words.append(w)
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        if len(cand) <= MAX_CHARS_PER_LINE:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) <= MAX_LINES:
        return "\n".join(lines)
    # Reflow overflow into at most MAX_LINES (2) lines. The old code merged
    # the last two lines then re-split them, which nets the same line count
    # for 3-line inputs (1 + 2 re-split = 3) and loops forever.
    # Strategy: try every word-level split point for a balanced 2-line
    # layout where both lines fit; pick the one minimizing max line length.
    # Terminates in O(n) with no loop. Falls back to truncating greedy
    # lines (preserving prior [:MAX_LINES] behaviour) when text cannot
    # fit in 2x42 chars.
    best: list[str] | None = None
    best_cost: tuple[int, int] | None = None
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) > MAX_CHARS_PER_LINE or len(l2) > MAX_CHARS_PER_LINE:
            continue
        cost = (max(len(l1), len(l2)), abs(len(l1) - len(l2)))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best = [l1, l2]
    if best is not None:
        return "\n".join(best)
    return "\n".join(lines[:MAX_LINES])

