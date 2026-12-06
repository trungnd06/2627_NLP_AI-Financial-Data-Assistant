"""Read company exclusions separately from positive company references.

Only catalog entities or explicit three-character codes may follow an exclusion
cue. Unresolved lists are clarified, never silently ignored or used as lookups.
"""

import re

from .schema_linking.catalog import ACRONYMS, COMMON_SYLLABLES

CUE = re.compile(r"(?<![a-z0-9])(?:khong bao gom|khong tinh den|khong tinh|khong gom|khong lay|"
                 r"loai tru|ngoai tru|bo qua|loai bo|loai|tru|excluding|exclude|except)(?![a-z0-9])")
PREFIX = re.compile(r"\s*[:(\[]?\s*(?:(?:cac ma|cac doanh nghiep|cac cong ty|ma|doanh nghiep|cong ty|ctcp|tap doan)\s+)*")
SEPARATOR = re.compile(r"\s*(?:,|/|&|\bva\b|\bhoac\b|\band\b)\s*")
RESUME = re.compile(r"(?:quy|nam|trong|tinh den|theo|co|nhung|dong thoi|top|xep hang|liet ke|cho biet|"
                    r"doanh thu|loi nhuan|lnst|dong tien|roe|roa|tong tai san|no phai tra|von chu)(?![a-z0-9])")


def extract_exclusions(text: str, catalog):
    """Return (text with exclusion clauses masked, excluded tickers, error message)."""
    if not CUE.search(text):
        return text, [], None
    entities = {**catalog.aliases, **{t.lower(): t for t in sorted(catalog.tickers)}}
    names = sorted(entities, key=lambda name: (-len(name), name))
    entity = re.compile(r"(?:" + "|".join(map(re.escape, names)) + r")(?![a-z0-9])")
    entity_spans = [(match.start(), match.end()) for match in entity.finditer(text)]
    excluded, spans = [], []
    for cue in CUE.finditer(text):
        # Words inside a complete company name (e.g. 'Kim Loại') are not operators.
        if any(start <= cue.start() and cue.end() <= end and end - start > len(cue[0])
               for start, end in entity_spans):
            continue
        if spans and cue.start() < spans[-1][1]:
            continue
        start, pos = cue.start(), PREFIX.match(text, cue.end()).end()
        while True:
            match = entity.match(text, pos)
            if match is None:
                token = re.match(r"[a-z][a-z0-9]{2}(?![a-z0-9])", text[pos:])
                if token and token[0] not in COMMON_SYLLABLES and token[0].upper() not in ACRONYMS:
                    return text, excluded, f"Không xác định được mã loại trừ {token[0].upper()} trong bộ dữ liệu. Hãy kiểm tra lại mã."
                return text, excluded, "Chưa xác định đầy đủ doanh nghiệp cần loại trừ. Hãy nêu mã hoặc tên doanh nghiệp trong dữ liệu."
            ticker = entities[match[0]]
            if ticker not in excluded:
                excluded.append(ticker)
            end = match.end()
            separator = SEPARATOR.match(text, end)
            if separator is None:
                break
            next_pos = PREFIX.match(text, separator.end()).end()
            if entity.match(text, next_pos):
                pos = next_pos
                continue
            tail = text[next_pos:]
            # A connector followed by a query/period starts the surrounding query,
            # while a connector followed by an unknown entity is an incomplete list.
            if CUE.match(text, next_pos) or RESUME.match(tail):
                break
            token = re.match(r"[a-z][a-z0-9]{2}(?![a-z0-9])", tail)
            if token and token[0] not in COMMON_SYLLABLES and token[0].upper() not in ACRONYMS:
                return text, excluded, f"Không xác định được mã loại trừ {token[0].upper()} trong bộ dữ liệu. Hãy kiểm tra lại mã."
            if separator[0].strip() == "," and not tail.strip(" )."):
                break  # optional trailing punctuation
            return text, excluded, "Danh sách loại trừ chưa rõ. Hãy nêu đầy đủ các mã, ngăn cách bằng dấu phẩy hoặc 'và'."
        # Remove a wrapper that belongs to the exclusion clause, e.g. '(trừ HPG)'.
        left = re.search(r"\(\s*$", text[:start])
        right = re.match(r"\s*\)", text[end:])
        if left and right:
            start, end = left.start(), end + right.end()
        # '... lợi nhuận âm và loại trừ HPG' must not leave a dangling AND.
        connector = re.search(r"\b(?:va|dong thoi|nhung)\s*$", text[:start])
        if connector:
            start = connector.start()
        spans.append((start, end))
    cleaned = text
    for start, end in reversed(spans):
        cleaned = cleaned[:start] + " " * (end - start) + cleaned[end:]
    return cleaned, excluded, None
