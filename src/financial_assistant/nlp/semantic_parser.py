"""Rule-based Vietnamese semantic parser: question -> ``QueryFrame``.

This is the offline baseline (method ``rule_based``) and the schema-linking front end of
the hybrid method. It resolves tickers/company names, ICB industries, periods, metrics,
comparisons and thresholds, then chooses an intent and an action (execute / clarify /
no_data / out_of_scope) following the benchmark contract in ``configs/evaluation.yaml``.
"""

import re

from .frame import Period, QueryFrame, condition_leaves
from .conditions import extract_conditions, normalize_comparison_operators
from .exclusions import extract_exclusions
from .knowledge import explanation_request, explain
from .messages import UNAVAILABLE_METRICS, industry_rank_assumption, unavailable_metric_message
from .schema_linking.catalog import ACRONYMS, COMMON_SYLLABLES, Catalog
from .spelling import VI_LOWER_TICKER_GUARD, catalog_vocabulary, correct_folded, expand_abbreviations
from .terms import (
    ASC_WORDS, AVG_WORDS, BEST_PERIOD_WORDS, COMPARE_WORDS, CONSECUTIVE_WORDS, COUNT_WORDS,
    DESC_WORDS, GROWTH_WORDS, INDUSTRY_AVG_WORDS, LATEST_WORDS, LIST_WORDS, MEDIAN_WORDS, METRICS,
    OUT_OF_SCOPE, RISK_WORDS, ROMAN, SUM_WORDS, TREND_WORDS, WHY_WORDS, YEARLY_WORDS, ANNUAL_ONLY,
    fold, has_any, metric_kind, mask_trend_cues,
    metric_lexicon,
)

NUMBER_WORDS = {"hai": 2, "ba": 3, "bon": 4, "tu": 4, "nam": 5, "sau": 6, "bay": 7, "tam": 8, "mot": 1, "chin": 9,
                "muoi": 10}
LEXICON = metric_lexicon()
Q = r"(?:quy|q)\s*\.?\s*([1-4]|iv|iii|ii|i)"
YEAR = r"(?<!\d)(20\d{2})(?!\d)"
# "ngành nào ... cao nhất", "top 5 ngành", "các ngành có ...": rank industries, not firms.
INDUSTRY_RANK = re.compile(r"(?<![a-z])(nganh nao|(top|\d+) nganh|(cac|nhung) nganh|xep hang (cac )?nganh"
                           r"|^nganh co)(?![a-z])")
MIN_INDUSTRY_FIRMS = 5


def _quarter_value(token: str) -> int:
    return int(token) if token.isdigit() else ROMAN[token]


def extract_periods(f: str):
    """Return (list of (year, quarter|None) mentions, range tuple|None, residual text)."""
    mentions, text = [], f
    for pattern in (rf"{Q}\s*(?:/|-|nam|,)?\s*(?:nam\s*)?{YEAR}", rf"{YEAR}\s*[-/ ]?\s*q([1-4])\b"):
        for m in list(re.finditer(pattern, text)):
            if pattern.startswith("(20"):
                mentions.append((int(m.group(1)), int(m.group(2)), m.start()))
            else:
                mentions.append((int(m.group(2)), _quarter_value(m.group(1)), m.start()))
        text = re.sub(pattern, " ", text)
    rng = None
    m = re.search(rf"(?:tu|giai doan|trong giai doan|khoang)\s*(?:nam\s*)?{YEAR}\s*(?:den|toi|-|–|đen)\s*(?:nam\s*)?{YEAR}", text)
    if m is None:
        m = re.search(rf"{YEAR}\s*(?:-|–|den)\s*{YEAR}", text)
    if m:
        rng = (int(m.group(1)), int(m.group(2)))
        text = text.replace(m.group(0), " ")
    bare_years = []
    for m in re.finditer(YEAR, text):
        # A threshold such as "tren 2000 ty" is an amount, never a fiscal year.
        before, after = text[:m.start()], text[m.end():]
        is_amount = (re.match(r"\s*(ty|nghin ty|ngan ty|trieu|phan tram|%|lan)(?![a-z])", after)
                     or re.search(r"(tren|duoi|hon|qua|bang|it nhat|toi thieu|toi da|nhieu nhat|[<>=])\s*$", before)
                     or re.search(r"\btu\s*[+-]?\d+(?:[.,]\d+)*\s*(?:ty|nghin ty)?\s*(?:den|toi|-)\s*$", before))
        if not is_amount:
            mentions.append((int(m.group(1)), None, m.start()))
            bare_years.append((m.start(), m.end()))
    for start, end in reversed(bare_years):
        text = text[:start] + " " + text[end:]
    mentions.sort(key=lambda x: x[2])
    return [(y, q) for y, q, _ in mentions], rng, text


def extract_tickers(original: str, f: str, catalog: Catalog):
    found, unknown, lower_unknown = [], [], []
    # Tickers are 3 characters starting with a letter (HPG, VC2, L14); roman quarter numerals are not tickers.
    for token in re.findall(r"(?<![A-Za-z0-9À-ỹ])([A-Za-z][A-Za-z0-9]{2})(?![A-Za-z0-9À-ỹ])", original):
        if not re.search(rf"(?<![a-z0-9]){re.escape(fold(token))}(?![a-z0-9])", f):
            continue
        upper = token.upper()
        if upper in ACRONYMS or (upper not in catalog.tickers and re.fullmatch(r"[IVX]+", upper)):
            continue
        if not token[1:].isalpha() and upper not in catalog.tickers and not token.isupper():
            continue
        if upper in catalog.tickers:
            if token.isupper() or token.lower() not in COMMON_SYLLABLES:
                found.append(upper)
        elif token.isupper():
            unknown.append(upper)
        elif token.isalpha() and token.islower() and not VI_LOWER_TICKER_GUARD(token):
            lower_unknown.append(upper)          # "sbg", "tta": cannot be a Vietnamese word
    for alias, ticker in sorted(catalog.aliases.items(), key=lambda x: -len(x[0])):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", f):
            found.append(ticker)
    ordered = []
    for t in found:
        if t not in ordered:
            ordered.append(t)
    if not ordered and not unknown:
        unknown = lower_unknown                  # only when nothing else names a company
    return ordered, [u for u in dict.fromkeys(unknown) if u not in ordered]


def extract_industry(f: str, catalog: Catalog):
    best = None
    for alias, target in catalog.industries.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", f):
            if best is None or len(alias) > len(best[0]):
                best = (alias, target)
    if best is None:
        return None
    # A bare industry word (e.g. "dien") must be introduced by "nganh"/"linh vuc" to count.
    if len(best[0]) <= 4 and not re.search(rf"(nganh|linh vuc|nhom)\s+{re.escape(best[0])}", f):
        return None
    return best[1]


def extract_metrics(f: str):
    f = mask_trend_cues(f)
    aliases = dict(LEXICON)
    pattern = re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, aliases)) + r")(?![a-z0-9])")
    metrics = list(dict.fromkeys(aliases[match[0]] for match in pattern.finditer(f)))
    return metrics, pattern.sub(" # ", f)


def extract_k(f: str):
    m = re.search(r"top\s*(\d+)", f) or re.search(r"(\d+)\s*(?:doanh nghiep|cong ty|ma|dn)\b", f)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(hai|ba|bon|nam|sau|bay|tam|chin|muoi)\s*(?:doanh nghiep|cong ty|ma)\b", f)
    return NUMBER_WORDS[m.group(1)] if m else None


def extract_consecutive(f: str):
    # "4 quý liên tiếp" and "liên tiếp 4 quý" / "liên tục trong 3 quý".
    m = (re.search(r"(\d+|hai|ba|bon|tu|nam|sau)\s*(?:quy|ky)\s*(?:lien tiep|lien tuc|lien)", f)
         or re.search(r"(?:lien tiep|lien tuc)\s*(?:trong\s*)?(\d+|hai|ba|bon|tu|nam|sau)\s*(?:quy|ky)", f))
    if m:
        token = m.group(1)
        return int(token) if token.isdigit() else NUMBER_WORDS[token]
    if has_any(f, CONSECUTIVE_WORDS):
        return 2
    return None


def parse(question: str, catalog: Catalog) -> QueryFrame:
    frame = QueryFrame(question=question)
    f, abbreviations = expand_abbreviations(fold(question))
    f, typos = correct_folded(f, catalog_vocabulary(catalog))
    f = normalize_comparison_operators(f)
    if abbreviations:
        frame.assumptions.append("Đã hiểu viết tắt: " + ", ".join(abbreviations) + ".")
    if typos:
        frame.assumptions.append("Đã hiểu lỗi gõ: " + ", ".join(f"“{a}” → “{b}”" for a, b in typos) + ".")
    f, frame.excluded_tickers, exclusion_error = extract_exclusions(f, catalog)
    if exclusion_error:
        frame.action, frame.message = "clarify", exclusion_error
        return frame
    if has_any(f, OUT_OF_SCOPE):
        frame.action, frame.message = "out_of_scope", (
            "Trợ lý chỉ phân tích số liệu báo cáo tài chính và cảnh báo rủi ro; "
            "không cung cấp giá cổ phiếu, khuyến nghị đầu tư hay thông tin ngoài phạm vi dữ liệu.")
        return frame
    concept_metrics = explanation_request(f)
    if concept_metrics is not None:
        scoped_tickers, _ = extract_tickers(question, f, catalog)
        if not scoped_tickers and extract_industry(f, catalog) is None:
            frame.action, frame.intent = "explain", "explain_metric"
            frame.metrics, frame.message = concept_metrics, explain(concept_metrics)
            return frame
    missing = list(dict.fromkeys(label for word, label in UNAVAILABLE_METRICS.items() if has_any(f, [word])))
    if missing:
        frame.action, frame.message = "no_data", unavailable_metric_message(missing)
        return frame
    mentions, rng, residual = extract_periods(f)
    tickers, unknown = extract_tickers(question, f, catalog)
    included = list(tickers)
    tickers = [ticker for ticker in tickers if ticker not in frame.excluded_tickers]
    if included and not tickers:
        frame.action, frame.message = "clarify", "Các mã được yêu cầu đều nằm trong danh sách loại trừ. Hãy chọn lại phạm vi doanh nghiệp."
        return frame
    if len(included) >= 2 and len(tickers) < 2 and has_any(f, COMPARE_WORDS):
        frame.action, frame.message = "clarify", "Sau khi loại trừ cần ít nhất hai doanh nghiệp để so sánh."
        return frame
    industry = extract_industry(residual, catalog)
    metrics, _ = extract_metrics(residual)
    frame.tickers, frame.unknown_tickers, frame.industry = tickers, unknown, industry
    # Periods
    years = [y for y, _ in mentions] + (list(rng) if rng else [])
    if rng:
        frame.period = Period("range", year=min(rng), end_year=max(rng))
    elif len(mentions) >= 2 and all(q is not None for _, q in mentions[:2]):
        frame.periods = [Period("quarter", y, q) for y, q in mentions[:2]]
        frame.period = frame.periods[0]
    elif len(mentions) >= 2 and all(q is None for _, q in mentions[:2]):
        frame.periods = [Period("year", y) for y, _ in mentions[:2]]
        frame.period = frame.periods[0]
    elif mentions:
        y, q = mentions[0]
        frame.period = Period("quarter", y, q) if q else Period("year", y)
    elif has_any(f, LATEST_WORDS):
        frame.period = Period("latest")
    is_risk = has_any(f, RISK_WORDS)
    if is_risk:
        frame.k = extract_k(f)
        frame.intent = "risk_explain" if has_any(f, WHY_WORDS) else "risk"
        return frame
    if unknown and not tickers:
        frame.action = "no_data"
        frame.message = f"Không có dữ liệu cho mã {', '.join(unknown)} trong bộ dữ liệu hiện tại."
        return frame
    out_of_range = [y for y in years if y not in catalog.years]
    if out_of_range:
        frame.action = "no_data"
        frame.message = (f"Dữ liệu chỉ có giai đoạn {catalog.years[0]}–{catalog.years[-1]}; "
                         f"không có số liệu năm {', '.join(map(str, sorted(set(out_of_range))))}.")
        return frame
    for p in [frame.period] + frame.periods:
        if p is not None and p.kind == "quarter" and not catalog.has_period(p.year, p.quarter):
            frame.action, frame.message = "no_data", f"Chưa có dữ liệu {p.label}."
            return frame
    expression, condition_error = extract_conditions(residual, LEXICON)
    if condition_error:
        frame.action, frame.message = "clarify", condition_error
        return frame
    frame.k = extract_k(f)
    frame.n_consecutive = extract_consecutive(f)
    if has_any(f, ASC_WORDS):
        frame.order = "asc"
    wants_count = has_any(f, COUNT_WORDS)
    wants_list = has_any(f, LIST_WORDS)
    # "lỗ nặng nhất" ranks by profit (lowest first); it is not the filter "net_income < 0".
    if expression is not None and len(condition_leaves(expression)) == 1 and re.search(r"(?<![a-z])lo\s+(nang|nhieu|lon|manh)\s+nhat", f):
        expression, frame.order = None, "asc"
        metrics = metrics if "net_income" in metrics else ["net_income"] + metrics
    if expression is not None:
        leaves = condition_leaves(expression)
        frame.condition_expression, frame.condition = expression, leaves[0]
        for leaf in leaves:
            for metric in (leaf.metric, leaf.other):
                if metric and metric not in metrics:
                    metrics.append(metric)
    frame.metrics = metrics
    # Intent selection --------------------------------------------------------------------
    if wants_count and not metrics and frame.condition is None and frame.industry is not None:
        frame.intent = "company_count"
    elif wants_count and not metrics and frame.condition is None and not tickers and (frame.excluded_tickers or re.search(r"(bo du lieu|du lieu|tong cong)", f)):
        frame.intent = "company_count"
    elif frame.condition is not None and frame.n_consecutive:
        if frame.period is not None and frame.period.kind not in ("quarter", "latest"):
            frame.action, frame.message = "clarify", "Hãy chọn quý kết thúc để kiểm tra chuỗi quý liên tiếp."
            return frame
        frame.intent = "streak"
    elif frame.condition is not None:
        if frame.periods or (frame.period and frame.period.kind in ("range", "all")):
            frame.action, frame.message = "clarify", "Hãy chọn một quý hoặc một năm để lọc đồng thời các điều kiện."
            return frame
        if has_any(f, AVG_WORDS + MEDIAN_WORDS) or INDUSTRY_RANK.search(f) or has_any(f, BEST_PERIOD_WORDS):
            frame.action, frame.message = "clarify", "Hãy tách câu hỏi tổng hợp hoặc so sánh kỳ khỏi câu hỏi lọc doanh nghiệp theo điều kiện."
            return frame
        ranking_text = re.sub(r"\b(it nhat|nhieu nhat)\s*(?=[+-]?\d)", "", f)
        frame.intent = "count" if wants_count else "rank" if frame.k or has_any(ranking_text, DESC_WORDS + ASC_WORDS) else "filter"
    elif has_any(f, INDUSTRY_AVG_WORDS) and tickers:
        frame.intent = "vs_industry"
    elif has_any(f, BEST_PERIOD_WORDS) and tickers and metrics:
        frame.intent = "best_period"
    elif not tickers and metrics and frame.industry is None and INDUSTRY_RANK.search(f) \
            and (has_any(f, DESC_WORDS + ASC_WORDS) or frame.k):
        frame.intent = "industry_rank"
    elif metrics and (not tickers or frame.excluded_tickers or frame.k is not None) and (has_any(f, DESC_WORDS + ASC_WORDS) or frame.k):
        frame.intent = "rank"
    elif not tickers and metrics and (frame.industry is not None or has_any(f, AVG_WORDS + MEDIAN_WORDS))\
            and (not wants_list or has_any(f, AVG_WORDS + MEDIAN_WORDS)):
        frame.intent = "industry_agg"
    elif tickers and metrics and len(frame.periods) == 2:
        frame.intent = "growth" if has_any(f, ["bao nhieu %", "bao nhieu phan tram", "tang truong", "tang bao nhieu",
                                                "giam bao nhieu", "thay doi bao nhieu"]) else "compare_periods"
    elif tickers and metrics and has_any(f, GROWTH_WORDS) and frame.period and frame.period.kind in ("quarter", "year"):
        frame.intent = "growth"
    elif tickers and metrics and (has_any(f, TREND_WORDS) or (frame.period and frame.period.kind == "range")):
        frame.intent = "trend"
    elif len(tickers) >= 2 and metrics:
        frame.intent = "compare"
    elif tickers and metrics:
        frame.intent = "lookup"
    elif tickers and not metrics and frame.condition is None:
        frame.action = "clarify"
        frame.message = (f"Bạn muốn xem chỉ tiêu nào của {', '.join(tickers)}? Ví dụ: doanh thu, LNST, "
                         "tổng tài sản, nợ phải trả, dòng tiền kinh doanh, biên lợi nhuận, ROE.")
        return frame
    elif metrics and not tickers and has_any(f, COMPARE_WORDS):
        frame.action, frame.message = "clarify", "Bạn muốn so sánh những doanh nghiệp nào?"
        return frame
    elif metrics and not tickers:
        frame.action = "clarify"
        frame.message = ("Câu hỏi chưa nêu doanh nghiệp hoặc ngành. Bạn muốn xem chỉ tiêu này cho mã nào, "
                         "hay xếp hạng/lọc doanh nghiệp theo chỉ tiêu?")
        return frame
    else:
        frame.action = "clarify"
        frame.message = ("Mình chưa hiểu câu hỏi. Hãy nêu mã doanh nghiệp (ví dụ HPG), chỉ tiêu (doanh thu, LNST, "
                         "dòng tiền...) và kỳ (quý 3/2025 hoặc năm 2024).")
        return frame
    if frame.intent in ("compare",) and len(tickers) < 2:
        frame.action, frame.message = "clarify", "Cần ít nhất hai doanh nghiệp để so sánh."
        return frame
    if frame.intent == "growth":
        # "tăng trưởng doanh thu năm X so với năm trước": compute growth of the base metric explicitly.
        frame.metrics = list(dict.fromkeys(m[:-4] if m.endswith("_yoy") else m for m in frame.metrics))
    # Aggregations and defaults -----------------------------------------------------------
    if has_any(f, MEDIAN_WORDS):
        frame.agg = "median"
    elif has_any(f, AVG_WORDS):
        frame.agg = "mean"
    elif has_any(f, SUM_WORDS) and frame.intent == "industry_agg":
        frame.agg = "sum"
    if frame.intent == "industry_agg" and frame.agg is None:
        frame.agg = "mean" if metric_kind(metrics[0]) == "ratio" else "sum"
        frame.assumptions.append("Chỉ tiêu tỷ lệ lấy trung bình cộng các doanh nghiệp; chỉ tiêu tiền lấy tổng.")
    if frame.intent == "rank" and frame.k is None:
        frame.k = 1 if re.search(r"(doanh nghiep|cong ty|ma) nao .*(nhat)", f) and not wants_list else 5
        if frame.k == 5:
            frame.assumptions.append("Không nêu số lượng: hiển thị 5 doanh nghiệp đầu.")
    if frame.intent == "industry_rank":
        if frame.k is None:
            frame.k = 1 if re.search(r"nganh nao .*nhat", f) and not wants_list else 5
        frame.agg = "mean" if has_any(f, AVG_WORDS) and not has_any(f, MEDIAN_WORDS) else "median"
        frame.assumptions.append(industry_rank_assumption(frame.agg, MIN_INDUSTRY_FIRMS))
    if frame.period is None:
        if frame.intent in ("trend", "best_period", "company_count"):
            frame.period = Period("all")
        else:
            frame.period = Period("latest")
            frame.assumptions.append(f"Không nêu kỳ: dùng kỳ gần nhất có dữ liệu ({catalog.latest_period} "
                                     "với câu hỏi nhiều doanh nghiệp).")
    if frame.intent == "trend" and frame.period.kind == "latest":
        frame.period = Period("all")
    annual_only = [m for m in frame.metrics if m in ANNUAL_ONLY]
    if frame.intent == "trend" and (has_any(f, YEARLY_WORDS) or annual_only):
        frame.granularity = "year"
    elif annual_only and frame.period.kind in ("quarter", "latest"):
        # Audit adjustments exist per fiscal year only (dfy).
        year = frame.period.year if frame.period.kind == "quarter" else catalog.years[-1]
        frame.period = Period("year", year)
        frame.assumptions.append(f"{METRICS[annual_only[0]][0]} chỉ có theo năm: dùng năm {year}.")
    return frame
