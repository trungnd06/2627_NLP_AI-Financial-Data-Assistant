"""Bounded references to the last company table: store identities, never table data."""

from dataclasses import dataclass
import re

from .exclusions import extract_exclusions
from .frame import Period
from .semantic_parser import extract_metrics, extract_periods, extract_tickers, extract_k, parse
from .terms import ASC_WORDS, DESC_WORDS, AVG_WORDS, MEDIAN_WORDS, SUM_WORDS, COUNT_WORDS, METRICS, fold, has_any

MAX_RESULT_COMPANIES = 100
WORDS = {"mot": 1, "nhat": 1, "hai": 2, "nhi": 2, "ba": 3, "bon": 4, "tu": 4,
         "nam": 5, "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10}
NUMBER = r"(?:\d+|mot|nhat|hai|nhi|ba|bon|tu|nam|sau|bay|tam|chin|muoi)"
ENTITY = r"(?:cong ty|doanh nghiep|ma)"
TAKE = re.compile(rf"\b({NUMBER}) {ENTITY} (dau tien|cuoi cung)\b")
ORDINAL = re.compile(rf"\b{ENTITY} (dau tien|cuoi cung|thu\s+({NUMBER}))\b")
EXACT_COUNT = re.compile(rf"\b({NUMBER}) {ENTITY} (?:nay|do)\b")
GROUP = re.compile(
    rf"\b(?:cac|nhung) {ENTITY} (?:trong|tu) (?:danh sach|ket qua) (?:do|nay|tren)\b"
    rf"|\b(?:cac|nhung) {ENTITY}(?: o)? (?:do|nay|tren|vua tim duoc|vua tim thay)\b"
    r"|\btrong (?:do|so (?:do|nay)|nhom (?:do|nay)|danh sach (?:do|nay|tren)|ket qua (?:do|nay|tren))\b"
    r"|\b(?:danh sach|ket qua|bang(?: ket qua)?) (?:tren|truoc|vua roi)\b"
)


@dataclass(frozen=True)
class ResultContext:
    tickers: tuple = ()
    company_periods: tuple = ()  # (ticker, one actual period code or None), <= 100 pairs
    metrics: tuple = ()
    reason: str | None = None
    turn: int = 0


@dataclass
class ResultReference:
    question: str
    tickers: tuple = ()
    period: str | None = None
    turn: int = 0
    message: str | None = None


def _number(token):
    return int(token) if token.isdigit() else WORDS[token]


def decode_period(value):
    value = str(value)
    match = re.fullmatch(r"(20\d{2})Q([1-4])", value)
    if match:
        return Period("quarter", int(match[1]), int(match[2]))
    if re.fullmatch(r"20\d{2}", value):
        return Period("year", int(value))
    return None


def capture_result(payload, catalog, *, turn=0):
    """Keep only <=100 identities and period labels, in original response order."""
    result = payload.get("result") or {}
    if result.get("kind") != "table":
        return ResultContext(reason="not_table", turn=turn)
    if result.get("truncated"):
        return ResultContext(reason="truncated", turn=turn)
    columns, rows = result.get("columns", []), result.get("rows", [])
    if "ticker" not in columns:
        return ResultContext(reason="not_companies", turn=turn)
    if not rows:
        return ResultContext(reason="empty", turn=turn)
    index = columns.index("ticker")
    period_column = next((columns.index(name) for name in ("period", "year", "window_end_period") if name in columns), None)
    tickers, periods = [], {}
    for row in rows:
        if index >= len(row) or row[index] not in catalog.tickers:
            return ResultContext(reason="invalid", turn=turn)
        ticker = row[index]
        value = str(row[period_column]) if period_column is not None and period_column < len(row) else None
        if decode_period(value) is None:
            value = None
        if ticker not in periods:
            if len(tickers) >= MAX_RESULT_COMPANIES:
                return ResultContext(reason="too_large", turn=turn)
            tickers.append(ticker)
            periods[ticker] = value
        elif periods[ticker] != value:
            periods[ticker] = None
    return ResultContext(tuple(tickers), tuple((ticker, periods[ticker]) for ticker in tickers),
                         tuple(name for name in columns if name in METRICS), turn=turn)


def resolve_reference(question, context, catalog):
    """Return None for ordinary questions; references fail closed if the table is unusable."""
    text = fold(question)
    if not (GROUP.search(text) or TAKE.search(text) or ORDINAL.search(text) or EXACT_COUNT.search(text)):
        return None
    messages = {
        "not_table": "Kết quả vừa rồi là một giá trị, không phải danh sách doanh nghiệp. Hãy yêu cầu một bảng trước.",
        "not_companies": "Bảng vừa rồi không phải danh sách mã doanh nghiệp. Hãy chọn một bảng có mã doanh nghiệp.",
        "empty": "Danh sách vừa trả về đang rỗng; không có doanh nghiệp để lọc hoặc so sánh tiếp.",
        "truncated": "Bảng trước đã bị cắt bớt. Hãy thu hẹp kết quả rồi hỏi tiếp để tránh bỏ sót doanh nghiệp.",
        "too_large": "Danh sách trước vượt 100 mã. Hãy thu hẹp kết quả xuống tối đa 100 mã rồi hỏi tiếp.",
        "invalid": "Chưa xác định được đầy đủ mã trong bảng trước. Hãy tạo lại danh sách doanh nghiệp.",
    }
    if context is None or context.reason:
        message = messages.get(context.reason if context else None, "Chưa có bảng doanh nghiệp để tham chiếu. Hãy tra cứu hoặc xếp hạng trước.")
        return ResultReference(question, message=message)
    chosen = []
    # Consume a prefix/suffix selection before matching its overlapping singular phrase.
    for match in TAKE.finditer(text):
        count = _number(match[1])
        if not 1 <= count <= len(context.tickers):
            return ResultReference(question, message=f"Bảng trước có {len(context.tickers)} doanh nghiệp; số lượng bạn chọn nằm ngoài danh sách.")
        chosen.extend(context.tickers[:count] if match[2] == "dau tien" else context.tickers[-count:])
    clean = TAKE.sub(" ", text)
    for match in ORDINAL.finditer(clean):
        position = (1 if match[1] == "dau tien" else len(context.tickers)
                    if match[1] == "cuoi cung" else _number(match[2]))
        if not 1 <= position <= len(context.tickers):
            return ResultReference(question, message=f"Bảng trước có {len(context.tickers)} doanh nghiệp; không có vị trí {position}.")
        chosen.append(context.tickers[position - 1])
    clean = ORDINAL.sub(" ", clean)
    for match in EXACT_COUNT.finditer(clean):
        if _number(match[1]) != len(context.tickers):
            return ResultReference(question, message=f"Bảng trước có {len(context.tickers)} mã. Bạn muốn chọn những mã nào? Hãy nêu tên hoặc thứ tự.")
    clean = EXACT_COUNT.sub(" ", clean)
    clean = GROUP.sub(" ", clean)
    # Strip only a yes/no question tag, never the negation in "không âm" or "bằng không".
    clean = re.sub(r"(\b(?:am|duong|lo|\d+))\s+khong\s*$", r"\1", clean)
    without_exclusions, excluded, error = extract_exclusions(clean, catalog)
    if error:
        return ResultReference(question, message=error)
    explicit, unknown = extract_tickers(question, without_exclusions, catalog)
    if unknown:
        return ResultReference(question, message=f"Chưa xác định được mã {', '.join(unknown)} trong yêu cầu.")
    if any(ticker not in context.tickers for ticker in explicit):
        return ResultReference(question, message="Có mã nằm ngoài kết quả trước. Hãy hỏi một câu độc lập nếu muốn mở rộng sang doanh nghiệp khác.")
    if chosen and explicit and set(explicit) != set(chosen):
        return ResultReference(question, message="Mã bạn nêu và thứ tự bạn chọn không khớp. Hãy chọn một cách xác định doanh nghiệp.")
    clean = without_exclusions
    selected = tuple(dict.fromkeys(chosen or explicit or context.tickers))
    if not set(selected) - set(excluded):
        return ResultReference(question, message="Các mã được chọn đều đã bị loại trừ. Hãy chọn lại doanh nghiệp.")
    selected = tuple(ticker for ticker in selected if ticker not in excluded)
    period_values = {dict(context.company_periods).get(ticker) for ticker in selected}
    anchor = decode_period(next(iter(period_values))) if len(period_values) == 1 else None
    mentions, interval, _ = extract_periods(clean)
    bare_quarter = re.search(r"\bquy\s+([1-4])\b", clean)
    latest = has_any(clean, ["mới nhất", "gần nhất", "hiện tại"])
    relative = re.search(r"\b(?:nam truoc|quy truoc|cung ky)\b", clean)
    period_suffix = ""
    period_label = None
    if not mentions and interval is None and not latest:
        if anchor is None:
            return ResultReference(question, message="Các dòng được chọn không có một kỳ dữ liệu thống nhất. Hãy nêu rõ năm hoặc quý muốn xem.")
        if bare_quarter and not relative:
            clean = re.sub(r"\bquy\s+[1-4]\b", " ", clean)
            anchor = Period("quarter", anchor.year, int(bare_quarter[1]))
        if relative:
            previous = Period(anchor.kind, anchor.year - 1, anchor.quarter)
            if "quy truoc" in clean:
                if anchor.kind != "quarter":
                    return ResultReference(question, message="Bảng trước là số liệu năm; hãy chọn quý làm mốc trước.")
                year, remainder = divmod(anchor.year * 4 + anchor.quarter - 2, 4)
                previous = Period("quarter", year, remainder + 1)
            clean = re.sub(r"\b(?:cung ky\s+)?(?:nam truoc|quy truoc)\b", " ", clean)
            if "so voi" in clean:
                clean = clean.replace("so voi", " ")
                period_suffix = anchor.label + " so với " + previous.label
            else:
                period_suffix, anchor = previous.label, previous
        else:
            period_suffix = anchor.label
        period_label = anchor.label
    _, non_metric_text = extract_metrics(clean)
    if has_any(non_metric_text, AVG_WORDS + MEDIAN_WORDS + SUM_WORDS):
        return ResultReference(question, message="Hãy yêu cầu lọc, so sánh hoặc xếp hạng các mã này. Tổng hợp cả nhóm chưa được hỗ trợ trong câu tham chiếu.")
    metrics, _ = extract_metrics(clean)
    partial = parse(clean, catalog)
    if has_any(clean, COUNT_WORDS) and not partial.condition_expression:
        return ResultReference(question, message=f"Nhóm trước có {len(selected)} mã. Hãy nêu điều kiện nếu muốn đếm doanh nghiệp thỏa điều kiện.")
    if not metrics and not partial.condition_expression and partial.intent not in ("risk", "risk_explain"):
        metrics = list(context.metrics)
        if not metrics:
            return ResultReference(question, message="Bạn muốn xem chỉ tiêu nào cho các doanh nghiệp này?")
        clean += " " + " và ".join(METRICS[metric][3][0] for metric in metrics)
    ranking_text = re.sub(r"\b(it nhat|nhieu nhat)\s*(?=[+-]?\d)", "", clean)
    if has_any(ranking_text, ASC_WORDS + DESC_WORDS) and extract_k(clean) is None:
        clean = "Top 1 doanh nghiệp " + clean
    if partial.intent in ("risk", "risk_explain"):
        if mentions or interval or relative or bare_quarter:
            return ResultReference(question, message="Điểm cảnh báo đang phục vụ là bản gần nhất; chưa hỗ trợ chọn kỳ khác trong câu tham chiếu rủi ro.")
        period_suffix, period_label = "", None
    # Resolve by the established parser, without inheriting the previous top-k/filter.
    query = clean + " của " + ", ".join(selected) + " " + period_suffix
    if excluded:
        query += " loại trừ " + ", ".join(excluded)
    if len(query) > 2000:
        return ResultReference(question, message="Yêu cầu tham chiếu quá dài. Hãy thu hẹp danh sách hoặc viết câu hỏi ngắn hơn.")
    frame = parse(query, catalog)
    if frame.action == "clarify":
        return ResultReference(question, message=frame.message or "Hãy nêu rõ phép phân tích cho nhóm doanh nghiệp này.")
    if frame.intent in ("growth", "best_period", "vs_industry") and len(selected) != 1:
        return ResultReference(question, message="Phép phân tích này cần chọn một doanh nghiệp. Hãy nêu mã hoặc thứ tự cụ thể.")
    if frame.intent == "vs_industry" or (frame.intent in ("risk", "risk_explain") and frame.k):
        return ResultReference(question, message="Yêu cầu này vượt phạm vi nhóm đang chọn. Hãy xem từng mã hoặc hỏi một câu độc lập.")
    expected = set(selected) - set(excluded)
    if frame.action == "execute" and (set(frame.tickers) != expected or frame.intent in ("industry_agg", "industry_rank", "company_count")):
        return ResultReference(question, message="Chưa thể giữ chính xác phạm vi kết quả trước cho phép phân tích này. Hãy viết lại yêu cầu.")
    if frame.period:
        period_label = frame.period.label
    return ResultReference(query.strip(), selected, period_label, context.turn)
