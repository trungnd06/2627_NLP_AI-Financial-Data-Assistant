"""Conservative spelling correction for folded (no-diacritics, lowercase) questions.

Users type fast: "loi nhaun", "doanh tuh", "cnog ty". The rule-based parser matches exact phrases, so a
single transposed letter used to turn an answerable question into a refusal. This module corrects a word
only when all of the following hold:

* the word has at least 4 letters, contains no digit and is *not* already a known word;
* exactly one known word is reachable by the cheapest edit: an adjacent transposition first (the most
  frequent typing error); for words of 6+ letters also one substitution, insertion or deletion;
* the vocabulary is closed and comes from the system itself - every string literal of the parser and
  lexicon modules (so words used inside regexes count) plus the catalog's company/industry aliases.
  Nothing is learned from benchmark or evaluation questions.

Tickers are never touched (they are matched on the original text before folding).
"""

import ast
from functools import lru_cache
from pathlib import Path
import re

from .terms import fold

WORD = re.compile(r"[a-z]+")
SOURCE_MODULES = ("terms.py", "semantic_parser.py", "schema_linking/catalog.py")
MIN_LEN = 4
LONG_WORD = 6
LETTERS = "abcdefghijklmnopqrstuvwxyz"


@lru_cache(maxsize=1)
def lexicon_words() -> frozenset:
    """Folded words of every string literal in the parser/lexicon source (inline regexes included)."""
    here = Path(__file__).parent
    words = set()
    for rel in SOURCE_MODULES:
        tree = ast.parse((here / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                words.update(WORD.findall(fold(node.value)))
    return frozenset(words)


def VI_LOWER_TICKER_GUARD(token: str) -> bool:
    """True when a lower-case 3-letter token may be a word (so it must not be read as an unknown ticker)."""
    from .schema_linking.catalog import ACRONYMS, COMMON_SYLLABLES, VI_SYLLABLE

    t = token.lower()
    return (bool(VI_SYLLABLE.match(t)) or t in COMMON_SYLLABLES or t.upper() in ACRONYMS
            or t in lexicon_words() or t in {label for label, _, _ in ABBREVIATIONS})


def catalog_vocabulary(catalog) -> frozenset:
    cached = getattr(catalog, "_spelling_vocabulary", None)
    if cached is None:
        words = set(lexicon_words())
        for phrase in list(catalog.aliases) + list(catalog.industries):
            words.update(WORD.findall(phrase))
        cached = frozenset(words)
        object.__setattr__(catalog, "_spelling_vocabulary", cached)
    return cached


def _transpositions(word: str):
    for i in range(len(word) - 1):
        if word[i] != word[i + 1]:
            yield word[:i] + word[i + 1] + word[i] + word[i + 2:]


def _single_edits(word: str):
    for i in range(len(word) + 1):
        for c in LETTERS:
            yield word[:i] + c + word[i:]                       # insertion
            if i < len(word) and c != word[i]:
                yield word[:i] + c + word[i + 1:]               # substitution
        if i < len(word):
            yield word[:i] + word[i + 1:]                       # deletion


def correct_word(word: str, vocabulary: frozenset) -> str | None:
    """The unique known word one cheap edit away, or None."""
    if len(word) < MIN_LEN or word in vocabulary:
        return None
    candidates = {w for w in _transpositions(word) if w in vocabulary}
    if not candidates and len(word) >= LONG_WORD:
        candidates = {w for w in _single_edits(word) if w in vocabulary and len(w) >= MIN_LEN}
    return next(iter(candidates)) if len(candidates) == 1 else None


# Chat abbreviations on folded text: (pattern, expansion). "bn" is "bao nhiêu" except in "bn ơi" (= bạn);
# "vs" is "với" after "so" or at the end of the sentence (elsewhere it stays "versus").
ABBREVIATIONS = [
    ("cty", r"\bcty\b", "cong ty"), ("dn", r"\bdn\b", "doanh nghiep"),
    ("bn", r"\bbn\b(?!\s+oi\b)", "bao nhieu"), ("trg", r"\btrg\b", "trong"), ("ko", r"\bko\b", "khong"),
    ("khg", r"\bkhg\b", "khong"), ("dc", r"\bdc\b", "duoc"), ("nhg", r"\bnhg\b", "nhung"),
    ("vs", r"\bso vs\b", "so voi"), ("vs", r"\bvs(?=\s*[,.]?\s*$)", "voi"),
]


def expand_abbreviations(text: str) -> tuple[str, list[str]]:
    used = []
    for label, pattern, repl in ABBREVIATIONS:
        new = re.sub(pattern, repl, text)
        if new != text:
            used.append(label)
            text = new
    return text, list(dict.fromkeys(used))


def correct_folded(text: str, vocabulary: frozenset) -> tuple[str, list[tuple[str, str]]]:
    """Return (corrected text, [(typed, corrected), ...])."""
    changes = []

    def fix(match):
        word = match.group(0)
        fixed = correct_word(word, vocabulary)
        if fixed is None:
            return word
        changes.append((word, fixed))
        return fixed

    return WORD.sub(fix, text), changes
