"""Bind every predicate to its metric and preserve AND/OR grouping.

Input is folded Vietnamese with period mentions removed. Unsupported Boolean
clauses fail closed: the caller asks for clarification instead of running a subset.
"""

import re

from .frame import Condition, ConditionGroup
from .terms import CHANGE_METRICS, metric_lexicon, mask_trend_cues

METRIC = r"@(?P<metric>[a-z_]+)@"
OPS = {
    "khong nho hon": ">=", "khong thap hon": ">=", "khong duoi": ">=",
    "lon hon hoac bang": ">=", "cao hon hoac bang": ">=", "it nhat": ">=", "toi thieu": ">=", ">=": ">=",
    "khong lon hon": "<=", "khong cao hon": "<=", "khong vuot qua": "<=",
    "khong vuot": "<=", "khong qua": "<=", "nho hon hoac bang": "<=", "thap hon hoac bang": "<=",
    "nhieu nhat": "<=", "toi da": "<=", "<=": "<=",
    "lon hon": ">", "cao hon": ">", "vuot qua": ">", "vuot": ">", "tren": ">",
    "qua": ">", "hon": ">", ">": ">",
    "nho hon": "<", "thap hon": "<", "it hon": "<", "duoi": "<", "<": "<",
    "bang": "==", "==": "==", "=": "==",
}
OP = r"(?P<op>" + "|".join(map(re.escape, sorted(OPS, key=len, reverse=True))) + r")"
NUMBER = r"(?P<number>[+-]?\d+(?:[.,]\d+)*)"
UNIT = r"\s*(?P<unit>%|phan tram|nghin ty|ngan ty|ty dong|ty|lan)?"
FILL = r"\s*(?:(?:phai dat|phai|co|la|dat|o muc|bi|dang|van|giam|tang)\s+)*"
NUMERIC = re.compile(METRIC + FILL + OP + r"\s*" + NUMBER + UNIT)
RELATIVE = re.compile(METRIC + FILL + OP + r"\s*@(?P<other>[a-z_]+)@")
SIGN_AFTER = re.compile(METRIC + FILL + r"(?P<sign>am|duong|thua lo|bi lo|positiveprofit|lo)(?![a-z])")
SIGN_BEFORE = re.compile(r"(?<![a-z])(?P<sign>am|duong)\s*" + METRIC)
IMPLICIT = re.compile(r"(?<![a-z_])(?P<sign>thua lo|bi lo|lo rong|lo|positiveprofit)(?![a-z_])")
INHERITED = re.compile(OP + r"\s*" + NUMBER + UNIT)
CONNECTOR = re.compile(r"(?<![a-z])(dong thoi|nhung|va|hoac|hay|and|or)(?![a-z])")


def number(text: str) -> float:
    if re.fullmatch(r"[+-]?\d{1,3}(\.\d{3})+", text):
        return float(text.replace(".", ""))
    return float(text.replace(",", "."))


def _numeric(match, metric, prefix):
    op, value = OPS[match["op"]], number(match["number"])
    if match["unit"] in ("nghin ty", "ngan ty"):
        value *= 1000
    local_prefix = re.split(r"\b(?:va|hoac|dong thoi|nhung)\b", prefix)[-1]
    if metric in CHANGE_METRICS and op in (">", ">=") and re.search(r"\bgiam\b", local_prefix + match[0]):
        op, value = ("<=" if op == ">=" else "<"), -value
    return Condition(metric, op, value)


def _tree(tokens):
    """Recursive descent: parentheses first, AND before OR."""
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("missing predicate")
        token = tokens[pos]
        pos += 1
        if token == "(":
            result = expression()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("missing closing parenthesis")
            pos += 1
            return result
        if not isinstance(token, Condition):
            raise ValueError("expected predicate")
        return token

    def conjunction():
        nonlocal pos
        children = [atom()]
        while pos < len(tokens) and tokens[pos] == "and":
            pos += 1
            children.append(atom())
        return children[0] if len(children) == 1 else ConditionGroup("and", children)

    def expression():
        nonlocal pos
        children = [conjunction()]
        while pos < len(tokens) and tokens[pos] == "or":
            pos += 1
            children.append(conjunction())
        return children[0] if len(children) == 1 else ConditionGroup("or", children)

    result = expression()
    if pos != len(tokens):
        raise ValueError("unparsed Boolean expression")
    return result


def normalize_comparison_operators(text: str) -> str:
    """Keep the equality sign when normalizing mathematical comparison symbols."""
    text = text.replace("≥", ">=").replace("≤", "<=")
    return re.sub(r"([<>])\s+=", r"\1=", text)


def extract_conditions(text: str, lexicon=None):
    """Return (expression, error). Each recognized predicate retains its own metric."""
    text = normalize_comparison_operators(text)
    text = mask_trend_cues(text)
    # Protect this idiom from the metric alias "lai" (profit).
    text = re.sub(r"\bco lai\b", "positiveprofit", text)
    aliases = dict(metric_lexicon() if lexicon is None else lexicon)
    pattern = re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, aliases)) + r")(?![a-z0-9])")
    tagged = pattern.sub(lambda m: "@" + aliases[m[0]] + "@", text)
    candidates = []
    for pattern in (RELATIVE, NUMERIC, SIGN_AFTER, SIGN_BEFORE, IMPLICIT):
        for match in pattern.finditer(tagged):
            if pattern is NUMERIC:
                condition = _numeric(match, match["metric"], tagged[:match.start()])
            elif pattern is RELATIVE:
                condition = Condition(match["metric"], OPS[match["op"]], 0.0, match["other"])
            else:
                sign = match["sign"]
                metric = "net_income" if pattern is IMPLICIT else match["metric"]
                condition = Condition(metric, ">" if sign in ("duong", "positiveprofit") else "<", 0.0)
            candidates.append((match.start(), match.end(), condition))
    spans = []
    for start, end, condition in sorted(candidates, key=lambda s: (s[0], -s[1])):
        if not spans or start >= spans[-1][1]:
            spans.append((start, end, condition))
    # Inherit a metric only across an explicit connector: "doanh thu > 1000 va < 2000".
    for match in INHERITED.finditer(tagged):
        if any(start <= match.start() < end for start, end, _ in spans):
            continue
        previous = [span for span in spans if span[1] <= match.start()]
        if previous:
            start, end, condition = previous[-1]
            gap = tagged[end:match.start()]
            if CONNECTOR.search(gap) and not re.search(r"[@\w]", CONNECTOR.sub("", gap)):
                spans.append((match.start(), match.end(), _numeric(match, condition.metric, "")))
                spans.sort(key=lambda s: s[0])
    if not spans:
        unparsed_predicate = re.search(r"[<>=]|\b(tren|duoi|hon|am|duong|lo)\b|\b(tu|den|khoang)\s*[+-]?\d", tagged)
        if "@" in tagged and unparsed_predicate:
            return None, "Chưa hiểu đầy đủ điều kiện kết hợp. Hãy đặt chỉ tiêu ngay trước ngưỡng, ví dụ doanh thu > 1000 và lợi nhuận < 0."
        if "@" in tagged and re.search(r"\bkhong\b.*\b(am|duong)\b", tagged):
            return None, "Chưa hiểu rõ điều kiện phủ định. Hãy dùng ngưỡng rõ ràng, ví dụ lợi nhuận >= 0."
        return None, None
    tokens = []
    first, last = spans[0][0], spans[-1][1]
    prefix, suffix = tagged[:first], tagged[last:]
    # Never execute a known predicate while dropping an unknown condition or negation.
    rank_target = re.search(r"@[a-z_]+@\s*(cao nhat|lon nhat|nhieu nhat|thap nhat|nho nhat|it nhat)\s*(va|co)?\s*$", prefix)
    if (re.search(r"\b(khong|ngoai tru|loai tru|tru)\b", prefix)
            or (CONNECTOR.search(prefix) and "@" in prefix and not rank_target)
            or CONNECTOR.search(suffix)
            or re.search(r"\b(khong|ngoai tru|loai tru)\b", suffix)
            or "@" in suffix):
        return None, "Có điều kiện chưa xác định được. Hãy nêu rõ chỉ tiêu và ngưỡng cho từng điều kiện."
    tokens.extend("(" for _ in re.search(r"[\s(]*$", prefix)[0] if _ == "(")
    for index, (start, end, condition) in enumerate(spans):
        if index:
            gap = tagged[spans[index - 1][1]:start]
            # Only Boolean connectors and harmless grammatical fillers may separate predicates.
            residue = CONNECTOR.sub("", gap)
            residue = re.sub(r"\b(co|la|phai|vua|nhung|dong thoi)\b", "", residue)
            if residue.strip(" () ,"):
                return None, "Chưa hiểu đầy đủ các điều kiện kết hợp. Hãy viết mỗi điều kiện với chỉ tiêu và ngưỡng rõ ràng."
            parts = re.findall(r"\(|\)|dong thoi|nhung|va|hoac|hay|and|or", gap)
            operators = [p for p in parts if p not in ("(", ")")]
            if len(operators) > 1 and operators != ["va", "dong thoi"]:
                return None, "Chưa rõ cách kết hợp VÀ/HOẶC giữa các điều kiện."
            op = "or" if any(p in ("hoac", "hay", "or") for p in operators) else "and"
            closes = sum(p == ")" for p in parts)
            opens = sum(p == "(" for p in parts)
            tokens.extend([
                *(")" for _ in range(closes)), op, *("(" for _ in range(opens)),
            ])
        tokens.append(condition)
    tokens.extend(")" for _ in re.match(r"[\s)]*", suffix)[0] if _ == ")")
    try:
        return _tree(tokens), None
    except ValueError:
        return None, "Chưa rõ nhóm điều kiện. Hãy kiểm tra dấu ngoặc và các từ VÀ/HOẶC."
