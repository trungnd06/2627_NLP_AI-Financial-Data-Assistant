"""Grounded Vietnamese narratives, number formatting and chart hints.

Every sentence is produced from the executed result, never invented: the assistant states
what was computed, for which period, with units and the assumptions that were applied.
"""

import math

import pandas as pd

from ..nlp.terms import METRICS, metric_label, metric_unit

# Ratios with revenue in the denominator: a near-zero quarterly revenue makes them explode.
RATIO_OF_REVENUE = {"net_margin"}

ROLE_TEXT = {"pilot": "mẫu thử", "risk_candidate": "ứng viên rủi ro (chọn mẫu)", "matched_control": "đối chứng cùng ngành",
             "market_control": "tổng thể thị trường"}


def vn_number(value, digits=1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "không có số liệu"
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}".replace(",", ".")
    text = f"{value:,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def _low(label: str) -> str:
    """Lower-case a metric label for mid-sentence use, keeping acronyms (ROE, ROA, CFO) intact."""
    return label if label.split()[0].isupper() else label[0].lower() + label[1:]


def with_unit(value, metric: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "không có số liệu"
    unit = metric_unit(metric) if metric in METRICS else ""
    if unit == "%":
        return f"{vn_number(value, 2)}%"
    if unit == "lần":
        return f"{vn_number(value, 2)} lần"
    if unit:
        return f"{vn_number(value, 1)} {unit}"
    return vn_number(value)


def _metric_cols(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c in METRICS]


def narrate(frame: dict | None, value, understood: str = "") -> str:
    """One or two sentences describing the computed answer."""
    intent = (frame or {}).get("intent", "none")
    metrics = (frame or {}).get("metrics") or []
    period = ((frame or {}).get("period") or {}).get("label", "")
    if not isinstance(value, pd.DataFrame):
        if intent in ("count", "company_count"):
            return f"Kết quả: {vn_number(int(value) if value is not None else None)} doanh nghiệp."
        if intent == "growth" and metrics:
            direction = "tăng" if value is not None and value >= 0 else "giảm"
            return f"{metric_label(metrics[0])} {direction} {vn_number(abs(value), 2)}% so với kỳ gốc."
        if intent == "industry_agg" and metrics:
            agg = {"mean": "trung bình", "median": "trung vị", "sum": "tổng"}.get(frame.get("agg"), "")
            industry = (frame.get("industry") or [None, "toàn mẫu"])[1]
            return f"{metric_label(metrics[0]).capitalize()} {agg} của ngành {industry} {period}: {with_unit(value, metrics[0])}."
        if isinstance(value, (int, float)):
            return f"Kết quả: {vn_number(value, 2)}."
        return f"Kết quả: {value}"
    table = value
    cols = _metric_cols(table)
    if table.empty:
        return "Không có doanh nghiệp nào thỏa điều kiện trong kỳ được hỏi."
    name = lambda r: f"{r['ticker']}" + (f" ({r['short_name']})" if "short_name" in r and isinstance(r["short_name"], str) else "")
    if intent in ("lookup", "compare") and cols:
        parts = []
        for _, r in table.head(6).iterrows():
            label = r.get("period", r.get("year", ""))
            vals = ", ".join(f"{metric_label(c)} {with_unit(r[c], c)}" for c in cols)
            parts.append(f"{name(r)}{(' – ' + str(label)) if label != '' else ''}: {vals}")
        lead = ""
        if intent == "compare" and len(table) >= 2 and cols:
            top = table.sort_values(cols[0], ascending=False).iloc[0]
            lead = f" {top['ticker']} cao hơn về {_low(metric_label(cols[0]))}."
        return "; ".join(parts) + "." + lead
    if intent == "rank" and cols:
        items = [f"{i + 1}. {name(r)}: {with_unit(r[cols[-1]], cols[-1])}" for i, (_, r) in enumerate(table.head(5).iterrows())]
        text = f"Xếp hạng {_low(metric_label(cols[-1]))} {period}: " + "; ".join(items) + "."
        if cols[-1] in RATIO_OF_REVENUE and table[cols[-1]].abs().max() > 100:
            text += (" Lưu ý: tỷ lệ trên 100% thường do doanh thu kỳ đó rất nhỏ (hoặc lãi bất thường), "
                     "nên xem kèm doanh thu; muốn so sánh ổn định hơn có thể hỏi theo ngành (trung vị).")
        return text
    if intent == "industry_rank" and cols:
        items = [f"{i + 1}. {r['industry']}: {with_unit(r[cols[0]], cols[0])} ({vn_number(int(r['companies']))} DN)"
                 for i, (_, r) in enumerate(table.head(5).iterrows())]
        how = "trung bình" if (frame or {}).get("agg") == "mean" else "trung vị"
        return f"Xếp hạng ngành theo {how} {_low(metric_label(cols[0]))} {period}: " + "; ".join(items) + "."
    if intent in ("filter", "streak"):
        tickers = ", ".join(table.ticker.astype(str).head(15))
        more = f" và {len(table) - 15} mã khác" if len(table) > 15 else ""
        return f"Có {len(table)} doanh nghiệp thỏa điều kiện: {tickers}{more}."
    if intent == "trend" and cols:
        c = cols[0]
        s = table.dropna(subset=[c])
        if len(s) >= 2:
            first, last = s.iloc[0], s.iloc[-1]
            peak = s.loc[s[c].idxmax()]
            time_col = "period" if "period" in table.columns else "year"
            return (f"{metric_label(c)} của {', '.join(table.ticker.unique())} từ {first[time_col]} "
                    f"({with_unit(first[c], c)}) đến {last[time_col]} ({with_unit(last[c], c)}); "
                    f"cao nhất {peak[time_col]} ({with_unit(peak[c], c)}).")
    if intent == "best_period" and cols:
        r = table.iloc[0]
        return f"{name(r)} đạt {_low(metric_label(cols[0]))} cực trị vào {r['period']}: {with_unit(r[cols[0]], cols[0])}."
    if intent == "vs_industry" and {"company_value", "industry_mean"} <= set(table.columns) and metrics:
        r = table.iloc[0]
        diff = r["company_value"] - r["industry_mean"]
        return (f"{r['ticker']}: {with_unit(r['company_value'], metrics[0])} so với trung bình ngành {r['industry']} "
                f"{with_unit(r['industry_mean'], metrics[0])} ({'cao' if diff >= 0 else 'thấp'} hơn "
                f"{vn_number(abs(diff), 2)} điểm).")
    if intent == "compare_periods" and cols:
        return "; ".join(f"{r['ticker']} {r.get('period', r.get('year'))}: {with_unit(r[cols[0]], cols[0])}"
                         for _, r in table.iterrows()) + "."
    return f"Đã tính xong {len(table)} dòng kết quả." + (f" ({understood})" if understood else "")


def chart_hint(frame: dict | None, value) -> dict | None:
    """Suggest a chart the UI can draw from the result table."""
    if not isinstance(value, pd.DataFrame) or value.empty:
        return None
    intent = (frame or {}).get("intent")
    cols = _metric_cols(value)
    if not cols:
        return None
    if intent == "trend" and ("period" in value.columns or "year" in value.columns):
        time_col = "period" if "period" in value.columns else "year"
        return {"type": "line", "x": time_col, "series": "ticker", "y": cols[:2],
                "unit": metric_unit(cols[0]), "title": metric_label(cols[0])}
    if intent == "industry_rank" and "industry" in value.columns:
        return {"type": "bar", "x": "industry", "series": None, "y": cols[:1], "unit": metric_unit(cols[0]),
                "title": f"{'Trung bình' if (frame or {}).get('agg') == 'mean' else 'Trung vị'} "
                         f"{_low(metric_label(cols[0]))} theo ngành"}
    if intent in ("rank", "compare", "filter", "streak", "compare_periods") and "ticker" in value.columns and len(value) <= 40:
        x = "ticker" if intent != "compare_periods" else ("period" if "period" in value.columns else "year")
        return {"type": "bar", "x": x, "series": "ticker" if intent == "compare_periods" else None,
                "y": cols[-1:], "unit": metric_unit(cols[-1]), "title": metric_label(cols[-1])}
    return None


def risk_level(score: float, threshold: float) -> tuple[str, str]:
    if score >= threshold + 0.5 * (1 - threshold):
        return "rất cao", "critical"
    if score >= threshold:
        return "cao", "high"
    if score >= threshold * 0.6:
        return "theo dõi", "watch"
    return "thấp", "low"


FEATURE_TEXT = {
    "net_margin": "biên LN ròng", "debt_to_assets": "nợ/tổng tài sản", "roa": "ROA", "cfo_to_assets": "CFO/tổng tài sản",
    "accruals_to_assets": "dồn tích/tổng tài sản", "revenue_qoq": "doanh thu so quý trước", "equity_ratio": "vốn CSH/tổng tài sản",
    "is_loss": "lỗ", "negative_cfo": "CFO âm", "negative_equity": "vốn CSH âm",
    "revenue_yoy": "doanh thu so cùng kỳ", "net_income": "LNST", "cfo": "CFO", "revenue": "doanh thu",
    "ttm_net_income": "LNST 4 quý gần nhất (TTM)",
    "pat_n_matched": "số mẫu emerging khớp", "pat_max_log_gr": "độ mạnh (log GR) của mẫu khớp",
}


def _pattern_words(pattern: str, bits) -> str:
    if not bits:
        return pattern
    from ..mining.encode import element_text
    elements = [e.strip() for e in pattern.split("→")]
    if all(len(e) == len(bits) and set(e) <= {"1", "."} for e in elements):
        return " → ".join(element_text(e, bits) for e in elements)
    return pattern


def _group_words(group: str) -> str:
    if group.startswith("industry:"):
        return f"riêng ngành {group[9:]}"
    if group.startswith("sector:"):
        return f"nhóm ngành cấp 1 {group[7:]}"
    return f"riêng ngành {group}"


def factor_text(name: str, bits=None) -> str:
    """Readable Vietnamese name for a model feature such as ``net_margin_lag0`` or ``pat:100>110``.

    ``bits`` (signal names of a v3 itemset encoder) turns pattern elements such as ``1.....`` into words.
    """
    import re

    if name.startswith("missing:"):
        return "thiếu dữ liệu " + factor_text(name[8:], bits)
    m = re.fullmatch(r"(.+)_lag(\d)", name)
    if m:
        when = "quý gần nhất" if m.group(2) == "0" else f"trễ {m.group(2)} quý"
        return f"{FEATURE_TEXT.get(m.group(1), m.group(1))} ({when})"
    if name.startswith("pat[") and ":" in name:
        group, pattern = name[4:].split("]:", 1)
        return f"mẫu {_pattern_words(pattern, bits)} ({_group_words(group)})"
    if name.startswith("pat:"):
        return "mẫu " + _pattern_words(name[4:], bits)
    return FEATURE_TEXT.get(name, name)
