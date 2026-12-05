"""Meaning-preserving perturbations of benchmark questions for a robustness test.

Each perturbation keeps the gold answer unchanged (tickers, numbers and periods are never altered), so the
same ground truth scores the perturbed question. Randomness is seeded by (question id, perturbation), so
the perturbed set is reproducible and identical for every method. Perturbations model how users really
type to a chat box in Vietnamese: no diacritics, all lowercase, a typo, polite filler, "teen code"
abbreviations, and combinations.
"""

import hashlib
import random
import re
import unicodedata

TICKER = re.compile(r"^[A-Z0-9]{3}$")
WORD = re.compile(r"\S+")
# Common chat abbreviations (applied to whole words/phrases, case-insensitive on the original text).
TEENCODE = [
    (r"\bdoanh nghiệp\b", "dn"), (r"\bcông ty\b", "cty"), (r"\bbao nhiêu\b", "bn"), (r"\bkhông\b", "ko"),
    (r"\bđược\b", "dc"), (r"\bnhững\b", "nhg"), (r"\btrong\b", "trg"), (r"\bquý (\d)", r"q\1"),
    (r"\bnăm (\d{4})", r"\1"), (r"\bvới\b", "vs"),
]
FILLERS = [("cho mình hỏi ", ""), ("bạn ơi, ", " với"), ("ad ơi ", " nhé"), ("", " ạ"), ("mình cần biết ", "")]


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _protected(token: str) -> bool:
    core = token.strip(".,?!:;()\"'")
    return bool(TICKER.match(core)) or any(ch.isdigit() for ch in core) or len(core) < 4


def typo(text: str, rng: random.Random) -> str:
    """Swap two adjacent inner letters of one unprotected word (a transposition, the most frequent typo)."""
    words = WORD.findall(text)
    candidates = [i for i, w in enumerate(words) if not _protected(w) and w.isalpha()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def teencode(text: str, rng: random.Random | None = None) -> str:
    out = text
    for pattern, repl in TEENCODE:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def filler(text: str, rng: random.Random) -> str:
    head, tail = rng.choice(FILLERS)
    body = text.rstrip(" ?")
    if head:
        body = body[0].lower() + body[1:] if body[:1].isupper() and not TICKER.match(body.split()[0]) else body
    return f"{head}{body}{tail}" + ("?" if text.rstrip().endswith("?") else "")


def lowercase(text: str, rng: random.Random | None = None) -> str:
    return text.lower()


PERTURBATIONS = {
    "original": lambda t, r: t,
    "no_diacritics": lambda t, r: strip_diacritics(t),
    "lowercase": lowercase,
    "typo": typo,
    "filler": filler,
    "teencode": teencode,
    "chat_style": lambda t, r: lowercase(strip_diacritics(teencode(filler(t, r)))),
    "chat_style_typo": lambda t, r: typo(lowercase(strip_diacritics(teencode(filler(t, r)))), r),
}


def rng_for(question_id: str, name: str, salt: str = "v1") -> random.Random:
    """Seeded generator; salt "v1" is the frozen pre-fix draw, other salts give fresh held-out draws."""
    key = f"{question_id}|{name}" if salt == "v1" else f"{question_id}|{name}|{salt}"
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    return random.Random(seed)


def perturb(question: dict, name: str, salt: str = "v1") -> str:
    return PERTURBATIONS[name](question["question"], rng_for(question["question_id"], name, salt))
