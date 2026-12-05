"""User-facing texts for parser branches added after the frozen evaluations.

Kept outside the modules scanned by ``spelling.lexicon_words`` (terms.py, semantic_parser.py, catalog.py), so
their words do not enter the typo-correction vocabulary: a sentence such as "báo cáo nguồn" must not teach the
corrector to rewrite "ngưỡng" as "nguồn".
"""

# Financial metrics the CafeF snapshot does not carry (no cost-of-goods line): answer no_data instead of
# letting a broader synonym (e.g. "biên lợi nhuận" -> net margin) silently substitute another metric.
UNAVAILABLE_METRICS = {
    "lợi nhuận gộp": "lợi nhuận gộp", "lãi gộp": "lợi nhuận gộp", "biên gộp": "biên lợi nhuận gộp",
    "biên lợi nhuận gộp": "biên lợi nhuận gộp", "biên lãi gộp": "biên lợi nhuận gộp",
    "gross margin": "biên lợi nhuận gộp", "gross profit": "lợi nhuận gộp", "giá vốn": "giá vốn hàng bán",
    "ebitda": "EBITDA", "eps": "EPS", "lợi nhuận trên mỗi cổ phiếu": "EPS",
}


def unavailable_metric_message(labels: list[str]) -> str:
    return (f"Bộ dữ liệu chưa có chỉ tiêu {', '.join(labels)} (báo cáo nguồn không tách giá vốn hàng bán). "
            "Có thể hỏi doanh thu, lợi nhuận sau thuế, biên lợi nhuận ròng, ROA, ROE, đòn bẩy hoặc dòng tiền.")


def industry_rank_assumption(agg: str, min_firms: int) -> str:
    how = "trung bình cộng" if agg == "mean" else "trung vị (không bị kéo lệch bởi vài giá trị ngoại lai)"
    return (f"Xếp hạng ngành theo {how} các doanh nghiệp trong ngành; chỉ xét ngành có ít nhất "
            f"{min_firms} doanh nghiệp có số liệu.")
