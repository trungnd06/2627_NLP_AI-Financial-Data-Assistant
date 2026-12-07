"""Resolve Vietnamese follow-ups into explicit questions before the existing parser.

Only a validated financial frame is carried forward. Generated code, result rows
and raw assistant answers are never used as conversation instructions.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import re

from .frame import Period, QueryFrame, Condition, ConditionGroup, condition_leaves
from .semantic_parser import (extract_industry, extract_metrics, extract_periods,
                              extract_tickers, parse)
from .result_context import ResultContext, capture_result, resolve_reference
from .spelling import expand_abbreviations
from .terms import METRICS, fold


@dataclass
class Memory:
    frame: QueryFrame | None = None
    pending: str | None = None
    result_context: ResultContext | None = None


@dataclass
class Resolution:
    question: str
    used: bool = False
    inherited: list = field(default_factory=list)
    message: str | None = None
    social: bool = False
    pending: str | None = None
    clear: bool = False
    result_scope: dict | None = None


def metric_name(metric):
    return METRICS[metric][3][0]


def period_text(period):
    if period is None or period.kind == "all":
        return ""
    if period.kind == "range":
        return f"từ năm {period.year} đến năm {period.end_year}"
    return period.label


def condition_question(expression):
    if isinstance(expression, Condition):
        rhs = metric_name(expression.other) if expression.other else format(expression.value, "g")
        return f"{metric_name(expression.metric)} {expression.op} {rhs}"
    join = " và " if expression.operator == "and" else " hoặc "
    return "(" + join.join(condition_question(child) for child in expression.children) + ")"


def explicit_question(frame):
    """Serialize supported frames in vocabulary understood by the existing parser."""
    low = "thấp nhất" if frame.order == "asc" else "cao nhất"
    prefixes = {
        "lookup": "Tra cứu", "compare": "So sánh", "trend": "Diễn biến",
        "growth": "Tăng bao nhiêu %", "compare_periods": "So sánh",
        "rank": f"Top {frame.k or 5} doanh nghiệp {low}",
        "industry_rank": f"Top {frame.k or 5} ngành {low}",
        "filter": "Liệt kê doanh nghiệp", "count": "Đếm doanh nghiệp",
        "company_count": "Đếm doanh nghiệp", "industry_agg": "",
        "vs_industry": "So với trung bình ngành", "best_period": f"Kỳ {low}",
        "streak": f"Liệt kê doanh nghiệp {frame.n_consecutive or 2} quý liên tiếp",
        "risk": "Rủi ro tài chính", "risk_explain": "Vì sao cảnh báo rủi ro",
        "explain_metric": "Giải thích",
    }
    if frame.intent not in prefixes:
        raise ValueError("Unsupported conversation intent")
    expression = frame.condition_expression or frame.condition
    condition_metrics = {m for leaf in condition_leaves(expression) for m in (leaf.metric, leaf.other) if m}
    parts = [prefixes[frame.intent], " và ".join(metric_name(m) for m in frame.metrics
                                               if m in METRICS and m not in condition_metrics)]
    if frame.intent == "explain_metric":
        return " ".join(parts)
    if frame.tickers:
        parts.append("của " + " và ".join(frame.tickers))
    if frame.industry:
        parts.append("ngành " + frame.industry[1])
    if frame.agg in ("mean", "median", "sum") and frame.intent in ("industry_agg", "industry_rank"):
        parts.append({"mean": "trung bình", "median": "trung vị", "sum": "tổng"}[frame.agg])
    if frame.intent == "trend" and frame.granularity == "year":
        parts.append("theo năm")
    if frame.periods:
        parts.append(" so với ".join(period_text(p) for p in frame.periods))
    else:
        parts.append(period_text(frame.period))
    expression = frame.condition_expression or frame.condition
    if expression:
        parts.append(condition_question(expression))
    if frame.excluded_tickers:
        parts.append("loại trừ " + " và ".join(frame.excluded_tickers))
    return " ".join(part for part in parts if part)


def _anchor(frame):
    p = frame.period
    return deepcopy(p) if p is not None and p.kind in ("year", "quarter") else None


def resolve(question, memory, catalog):
    text, _ = expand_abbreviations(fold(question))
    if re.fullmatch(r"(?:xin chao|chao|hello|hi|cam on|thanks|thank you)[.! ]*", text):
        reply = ("Rất vui được hỗ trợ bạn. Bạn có thể hỏi tiếp về doanh nghiệp hoặc chỉ tiêu đang xem."
                 if re.search(r"cam on|thank", text) else
                 "Xin chào! Tôi có thể tra cứu và so sánh số liệu tài chính. Bạn hãy nêu doanh nghiệp, chỉ tiêu và kỳ cần xem.")
        return Resolution(question, message=reply, social=True)
    reset = re.match(r"^(?:chu de moi|hoi thoai moi|bat dau lai|bo qua cau truoc)\s*[:,.]?\s*", text)
    if reset:
        # Removing accents here is intentional: all downstream parsing supports folded text.
        remaining = text[reset.end():]
        if not remaining:
            return Resolution(question, message="Đã xóa ngữ cảnh. Bạn muốn tìm hiểu doanh nghiệp hoặc chỉ tiêu nào?",
                              social=True, clear=True)
        return Resolution(remaining, clear=True)
    reference = resolve_reference(question, memory.result_context, catalog)
    if reference is not None:
        if reference.message:
            return Resolution(question, message=reference.message)
        return Resolution(reference.question, used=True, inherited=["doanh nghiệp từ kết quả trước"],
                          result_scope={"tickers": list(reference.tickers), "count": len(reference.tickers),
                                        "period": reference.period, "source_turn": reference.turn})
    current = parse(question, catalog)
    # "nó" and "nợ" collapse to the same folded token; remove only explicit pronouns.
    metric_text = fold(re.sub(r"\bnó\b", " ", question, flags=re.IGNORECASE))
    metric_text = re.sub(r"\bcua no\b|\bno thi sao\b", " ", metric_text)
    metric_text, _ = expand_abbreviations(metric_text)
    metrics, _ = extract_metrics(metric_text)
    tickers, unknown = extract_tickers(question, text, catalog)
    industry = extract_industry(text, catalog)
    mentions, interval, _ = extract_periods(text)
    pronoun_hint = bool(re.search(r"\bnó\b", question, re.IGNORECASE) or re.search(r"\bcua no\b|\bno thi sao\b", text))
    cue = pronoun_hint or bool(re.search(r"^(?:con|the|vay|va|them|doi sang|thay bang|sua thanh)\b|\b(?:so sanh them|so voi|"
                         r"nam truoc|quy truoc|cung ky|cong ty do\b|doanh nghiep do\b|chi so do\b|chi tieu do\b)", text))
    relative = bool(re.search(r"\b(?:nam truoc|quy truoc|cung ky)\b", text))
    bare_quarter = re.search(r"\bquy\s+([1-4])\b", text)
    fragment = bool(metrics or tickers or industry or mentions or bare_quarter)
    complete = bool((tickers or industry) and metrics)
    if current.action in ("out_of_scope", "no_data"):
        return Resolution(question)  # Never hide unsupported metrics, years or unknown entities.
    if memory.pending and fragment and not complete and not relative:
        combined = memory.pending + " " + question
        if len(combined) > 2000:
            return Resolution(question, message="Câu hỏi đang chờ đã quá dài. Hãy bắt đầu hội thoại mới và nêu đủ thông tin.")
        return Resolution(combined, used=True, inherited=["câu hỏi đang chờ làm rõ"])
    if current.action in ("execute", "explain") and not cue and not (bare_quarter and not mentions):
        return Resolution(question)
    if complete and len(mentions) >= 2 and not relative and not re.match(r"^(?:con|the|vay|va|them)\b", text):
        return Resolution(question)
    if complete and not cue and not (bare_quarter and not mentions):
        return Resolution(question)  # A new complete question starts its own scope.
    base = memory.frame
    follow_up = cue or (fragment and not complete and base is not None)
    if not follow_up:
        return Resolution(question)
    if base is None and current.action == "execute" and not relative and not (bare_quarter and not mentions):
        return Resolution(question)
    if base is None:
        return Resolution(question, message="Chưa có ngữ cảnh để hiểu câu hỏi nối tiếp. Hãy nêu mã doanh nghiệp, chỉ tiêu và kỳ trước.")
    if unknown:
        return Resolution(question, message=f"Chưa xác định được mã {', '.join(unknown)}. Bạn hãy kiểm tra lại mã doanh nghiệp.")
    if re.search(r"\b(?:cac|nhung) (?:cong ty|doanh nghiep|ma) (?:do|nay)\b|\b(?:ket qua tren|danh sach tren)\b", text):
        return Resolution(question, message="Bạn muốn dùng những mã nào trong kết quả trước? Hãy nêu rõ các mã doanh nghiệp.")
    work = deepcopy(base)
    inherited = []
    pronoun = pronoun_hint or bool(re.search(r"\b(?:cong ty do|doanh nghiep do)\b", text))
    if pronoun and len(base.tickers) != 1 and not tickers:
        pending = " ".join(["Tra cứu", " và ".join(metric_name(m) for m in (metrics or base.metrics)), period_text(base.period)])
        return Resolution(question, message="Bạn đang nói tới doanh nghiệp nào? Hãy nêu một mã cụ thể.", pending=pending)
    if not fragment and not relative and not pronoun and not re.search(r"so sanh|tang|giam|giai thich|y nghia", text):
        return Resolution(question, message="Bạn muốn thay đổi doanh nghiệp, chỉ tiêu hay kỳ nào trong câu hỏi trước?")
    if base.intent == "explain_metric":
        if tickers or industry or mentions or bare_quarter:
            work.intent, work.period = "lookup", None
        elif metrics:
            work.metrics = metrics
            return Resolution(explicit_question(work), used=True, inherited=["yêu cầu giải thích chỉ số"])
        elif re.search(r"chi so do|chi tieu do|no|giai thich|y nghia", text):
            return Resolution(explicit_question(work), used=True, inherited=["chỉ tiêu đã giải thích"])
    elif re.search(r"giai thich|la gi|y nghia|cong thuc", text) and not tickers and not industry:
        work.intent, work.metrics = "explain_metric", metrics or base.metrics
        return Resolution(explicit_question(work), used=True, inherited=["chỉ tiêu"])
    if tickers:
        add = bool(re.search(r"so sanh (?:them|voi)|them .*de so sanh", text))
        work.tickers = list(dict.fromkeys(base.tickers + tickers)) if add else tickers
        work.industry = None if industry is None else industry
        if add and not base.tickers:
            return Resolution(question, message="Hãy nêu mã doanh nghiệp cần so sánh với mã mới.")
        if work.intent in ("rank", "industry_rank", "industry_agg", "compare"):
            work.intent = "compare" if len(work.tickers) > 1 else "lookup"
        if add:
            work.intent, work.periods = "compare", []
    elif industry:
        work.tickers, work.industry = [], industry
        if work.intent in ("lookup", "compare"):
            work.intent, work.agg = "industry_agg", None
    else:
        inherited.append("doanh nghiệp/ngành")
    if metrics:
        if (work.intent == "rank" and work.condition_expression and metrics[0] != base.metrics[0]):
            return Resolution(question, message="Bạn muốn đổi chỉ tiêu xếp hạng hay thay điều kiện lọc? Hãy viết rõ yêu cầu xếp hạng mới.")
        work.metrics = metrics
    else:
        inherited.append("chỉ tiêu")
    if current.excluded_tickers:
        work.excluded_tickers = list(dict.fromkeys(work.excluded_tickers + current.excluded_tickers))
    if current.condition_expression:
        if work.condition_expression and not re.search(r"them dieu kien|dong thoi|va ", text):
            return Resolution(question, message="Bạn muốn thêm điều kiện mới hay thay điều kiện trước? Hãy nói rõ yêu cầu.")
        expression = current.condition_expression
        if work.condition_expression:
            expression = ConditionGroup("and", [work.condition_expression, expression])
        work.condition_expression = expression
        work.condition = current.condition
    elif re.search(r"[<>=]|\b(?:tren|duoi|it nhat|toi da|lon hon|nho hon)\b", text):
        return Resolution(question, message="Chưa hiểu đầy đủ điều kiện mới. Hãy nêu rõ chỉ tiêu, phép so sánh và ngưỡng.")
    compare_period = bool(re.search(r"so voi|so sanh.*(?:nam|quy)", text))
    if relative:
        anchor = _anchor(base)
        if anchor is None:
            return Resolution(question, message="Hãy chọn một năm hoặc quý cụ thể làm mốc trước khi hỏi kỳ trước.")
        previous = deepcopy(anchor)
        if "quy truoc" in text:
            if anchor.kind != "quarter":
                return Resolution(question, message="Bạn muốn so với quý nào? Ngữ cảnh trước đang là số liệu năm.")
            previous.year, remainder = divmod(anchor.year * 4 + anchor.quarter - 2, 4)
            previous.quarter = remainder + 1
        else:
            previous.year -= 1
        work.period = anchor if compare_period else previous
        work.periods = [anchor, previous] if compare_period else []
        if compare_period:
            work.intent = "growth" if re.search(r"tang|giam|%|phan tram|thay doi", text) else "compare_periods"
    elif mentions or interval:
        work.period = deepcopy(current.period)
        work.periods = deepcopy(current.periods)
        if compare_period and len(mentions) == 1:
            anchor = _anchor(base)
            if anchor is None or anchor.kind != work.period.kind:
                return Resolution(question, message="Hãy nêu hai kỳ cùng loại để so sánh, ví dụ hai năm hoặc hai quý.")
            work.periods = [anchor, work.period]
            work.period = anchor
            work.intent = "growth" if re.search(r"tang|giam|%|phan tram", text) else "compare_periods"
    elif re.search(r"\b(?:moi nhat|gan nhat|hien tai)\b", text):
        work.period, work.periods = Period("latest"), []
    elif bare_quarter:
        anchor = _anchor(base)
        if anchor is None:
            return Resolution(question, message="Quý này thuộc năm nào? Hãy nêu thêm năm.")
        work.period, work.periods = Period("quarter", anchor.year, int(bare_quarter.group(1))), []
    else:
        inherited.append("kỳ")
    if re.search(r"xu huong|dien bien", text):
        work.intent, work.periods = "trend", []
    if re.search(r"so sanh them", text) and len(work.tickers) < 2:
        return Resolution(question, message="Cần ít nhất hai mã doanh nghiệp để so sánh.")
    if work.intent == "growth" and (len(work.tickers) != 1 or len(work.metrics) != 1):
        return Resolution(question, message="Hãy chọn một doanh nghiệp và một chỉ tiêu để tính tăng trưởng.")
    if not work.metrics and work.intent not in ("risk", "risk_explain", "company_count"):
        return Resolution(question, message="Bạn muốn xem chỉ tiêu nào?", pending=question)
    try:
        expanded = explicit_question(work)
    except ValueError:
        return Resolution(question, message="Hãy viết đầy đủ câu hỏi mới để tránh hiểu sai ngữ cảnh.")
    if len(expanded) > 2000:
        return Resolution(question, message="Ngữ cảnh đã quá dài. Hãy bắt đầu hội thoại mới và viết đầy đủ câu hỏi.")
    # Re-parse all inherited constraints, including unavailable periods and exclusions.
    return Resolution(expanded, used=True, inherited=inherited or ["yêu cầu trước"])


def remember(memory, resolution, payload, catalog, *, turn=0):
    if resolution.clear:
        memory.frame, memory.pending, memory.result_context = None, None, None
    if resolution.social:
        return
    if resolution.message:
        memory.pending = resolution.pending
        return
    frame = parse(resolution.question, catalog)
    action = payload.get("action")
    if action == "clarify":
        memory.pending = resolution.question if frame.metrics or frame.tickers else None
        return
    memory.pending = None
    if action == "execute":
        memory.result_context = capture_result(payload, catalog, turn=turn)
    elif action not in ("explain",):
        memory.result_context = ResultContext(reason="not_table", turn=turn)
    if action not in ("execute", "explain") or frame.action not in ("execute", "explain"):
        if not resolution.used:
            memory.frame = None
        return
    if frame.action == "explain" and not frame.metrics:
        return
    # Pin 'latest' to the actual returned period rather than the machine's date.
    result = payload.get("result") or {}
    if frame.period and frame.period.kind == "latest" and result.get("kind") == "table":
        columns, rows = result.get("columns", []), result.get("rows", [])
        for column in ("period", "year"):
            if column not in columns or not rows:
                continue
            values = {row[columns.index(column)] for row in rows}
            if len(values) == 1:
                value = str(next(iter(values)))
                match = re.fullmatch(r"(20\d{2})Q([1-4])", value)
                if match:
                    frame.period = Period("quarter", int(match[1]), int(match[2]))
                elif re.fullmatch(r"20\d{2}", value):
                    frame.period = Period("year", int(value))
            break
    memory.frame = deepcopy(frame)
