"""Vietnamese financial vocabulary: metric synonyms, aggregation cues and text folding.

Matching works on *folded* text (lower case, no diacritics, đ→d) so that users may type
with or without accents ("loi nhuan sau thue" == "lợi nhuận sau thuế"). Synonyms are
matched longest-first so that "biên lợi nhuận" is not mistaken for "lợi nhuận".
"""

import re
import unicodedata

ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", str(text)).replace("đ", "d").replace("Đ", "D")
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").lower()
    text = re.sub(r"[“”\"'`?!;]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# metric id -> (Vietnamese label, kind, unit, synonyms). kind: flow | stock | ratio
METRICS = {
    "revenue": ("Doanh thu thuần", "flow", "tỷ đồng", [
        "doanh thu thuần", "doanh thu thuan", "doanh thu", "doanh số", "dt thuần", "dtt", "revenue", "dt"]),
    "net_income": ("Lợi nhuận sau thuế", "flow", "tỷ đồng", [
        "lợi nhuận sau thuế", "lãi sau thuế", "lnst", "lãi ròng", "lợi nhuận ròng", "lãi thuần",
        "net income", "npat", "lợi nhuận", "lãi", "kết quả kinh doanh"]),
    "net_income_parent": ("LNST cổ đông công ty mẹ", "flow", "tỷ đồng", [
        "lợi nhuận sau thuế của cổ đông công ty mẹ", "lnst cổ đông công ty mẹ", "lnst công ty mẹ",
        "lợi nhuận cổ đông công ty mẹ", "lãi thuộc cổ đông công ty mẹ", "lợi nhuận công ty mẹ",
        "cổ đông công ty mẹ"]),
    "total_assets": ("Tổng tài sản", "stock", "tỷ đồng", [
        "tổng tài sản", "quy mô tài sản", "tổng tai san", "total assets", "tts", "tài sản"]),
    "total_liabilities": ("Nợ phải trả", "stock", "tỷ đồng", [
        "nợ phải trả", "tổng nợ phải trả", "tổng nợ", "total liabilities", "nợ"]),
    "equity": ("Vốn chủ sở hữu", "stock", "tỷ đồng", [
        "vốn chủ sở hữu", "vốn chủ", "vcsh", "equity", "vốn csh"]),
    "cfo": ("Dòng tiền kinh doanh (CFO)", "flow", "tỷ đồng", [
        "lưu chuyển tiền thuần từ hoạt động kinh doanh", "dòng tiền từ hoạt động kinh doanh",
        "dòng tiền hoạt động kinh doanh", "dòng tiền kinh doanh", "dòng tiền hđkd", "dòng tiền hoạt động",
        "lưu chuyển tiền kinh doanh", "cfo", "ocf", "dòng tiền thuần kinh doanh", "dòng tiền"]),
    "cfi": ("Dòng tiền đầu tư (CFI)", "flow", "tỷ đồng", [
        "dòng tiền từ hoạt động đầu tư", "dòng tiền đầu tư", "lưu chuyển tiền đầu tư", "cfi"]),
    "cff": ("Dòng tiền tài chính (CFF)", "flow", "tỷ đồng", [
        "dòng tiền từ hoạt động tài chính", "dòng tiền tài chính", "lưu chuyển tiền tài chính", "cff"]),
    "net_margin": ("Biên lợi nhuận ròng", "ratio", "%", [
        "biên lợi nhuận ròng", "biên lợi nhuận sau thuế", "biên lợi nhuận", "biên lãi ròng", "biên ln",
        "tỷ suất lợi nhuận", "net margin", "biên ròng"]),
    "roa": ("ROA", "ratio", "%", ["tỷ suất sinh lời trên tài sản", "sinh lời trên tổng tài sản", "roa"]),
    "roe": ("ROE", "ratio", "%", ["tỷ suất sinh lời trên vốn chủ", "sinh lời trên vốn chủ sở hữu", "roe"]),
    "debt_to_assets": ("Nợ/Tổng tài sản", "ratio", "%", [
        "tỷ lệ nợ trên tổng tài sản", "nợ trên tổng tài sản", "nợ/tổng tài sản", "nợ trên tài sản",
        "nợ/tài sản", "tỷ lệ nợ", "đòn bẩy tài chính", "đòn bẩy", "debt to assets", "d/a"]),
    "debt_to_equity": ("Nợ/Vốn chủ", "ratio", "lần", [
        "nợ trên vốn chủ sở hữu", "nợ trên vốn chủ", "nợ/vốn chủ", "nợ/vcsh", "d/e", "debt to equity"]),
    "equity_ratio": ("Vốn chủ/Tổng tài sản", "ratio", "%", [
        "tỷ lệ vốn chủ", "vốn chủ trên tổng tài sản", "tỷ lệ tự tài trợ"]),
    "cfo_to_assets": ("CFO/Tổng tài sản", "ratio", "%", ["dòng tiền kinh doanh trên tài sản", "cfo/tài sản"]),
    "accruals_to_assets": ("Dồn tích/Tổng tài sản", "ratio", "%", ["dồn tích", "accruals", "chất lượng lợi nhuận"]),
    "revenue_yoy": ("Tăng trưởng doanh thu cùng kỳ", "ratio", "%", [
        "tăng trưởng doanh thu", "doanh thu tăng trưởng", "tốc độ tăng doanh thu"]),
    "net_income_yoy": ("Tăng trưởng LNST cùng kỳ", "ratio", "%", [
        "tăng trưởng lợi nhuận", "tăng trưởng lnst", "lợi nhuận tăng trưởng", "tốc độ tăng lợi nhuận"]),
    "audit_adjustment_pct": ("Chênh lệch LNST sau kiểm toán so với tổng 4 quý", "ratio", "%", [
        "chênh lệch lợi nhuận sau kiểm toán", "điều chỉnh lợi nhuận sau kiểm toán", "lợi nhuận sau kiểm toán",
        "lnst sau kiểm toán", "lãi sau kiểm toán", "chênh lệch sau kiểm toán", "điều chỉnh sau kiểm toán",
        "chênh lệch kiểm toán", "điều chỉnh kiểm toán", "audit adjustment"]),
}
# Columns that exist only in the annual table dfy.
ANNUAL_ONLY = {"audit_adjustment_pct"}
# Change metrics: "giảm quá 20%" means the value is below −20.
CHANGE_METRICS = {"revenue_yoy", "net_income_yoy", "revenue_qoq", "audit_adjustment_pct"}

DESC_WORDS = ["cao nhất", "lớn nhất", "nhiều nhất", "tốt nhất", "dẫn đầu", "top", "cao nhat", "hàng đầu",
              "mạnh nhất", "tăng mạnh nhất", "tăng nhiều nhất"]
ASC_WORDS = ["thấp nhất", "nhỏ nhất", "ít nhất", "kém nhất", "tệ nhất", "giảm mạnh nhất", "giảm nhiều nhất",
             "bét"]
AVG_WORDS = ["trung bình", "bình quân", "average", "tb"]
MEDIAN_WORDS = ["trung vị", "median"]
SUM_WORDS = ["tổng cộng", "tổng của", "cộng lại", "toàn ngành", "cả ngành", "tổng"]
COUNT_WORDS = ["bao nhiêu doanh nghiệp", "bao nhiêu công ty", "bao nhiêu mã", "số doanh nghiệp",
               "số công ty", "số lượng doanh nghiệp", "số lượng công ty", "đếm", "mấy doanh nghiệp", "mấy công ty"]
LIST_WORDS = ["những doanh nghiệp nào", "doanh nghiệp nào", "công ty nào", "mã nào", "những mã", "liệt kê",
              "danh sách", "những công ty", "các doanh nghiệp", "các công ty", "các mã"]
COMPARE_WORDS = ["so sánh", "so với", "đối chiếu", "khác nhau", "hơn kém", " vs ", "versus"]
TREND_WORDS = ["xu hướng", "diễn biến", "biến động", "qua các quý", "theo quý", "từng quý", "các quý",
               "theo thời gian", "chuỗi", "lịch sử", "qua từng quý", "theo năm", "từng năm", "qua các năm",
               "hằng năm", "hàng năm"]
YEARLY_WORDS = ["theo năm", "từng năm", "qua các năm", "hằng năm", "hàng năm", "mỗi năm"]
GROWTH_WORDS = ["tăng bao nhiêu", "giảm bao nhiêu", "tăng trưởng", "thay đổi bao nhiêu", "tăng hay giảm",
                "so với cùng kỳ", "cùng kỳ"]
LATEST_WORDS = ["gần nhất", "mới nhất", "hiện tại", "hiện nay", "kỳ gần đây", "quý gần nhất", "lần cuối"]
BEST_PERIOD_WORDS = ["quý nào", "kỳ nào", "năm nào", "khi nào"]
CONSECUTIVE_WORDS = ["liên tiếp", "liên tục", "liền", "lien tiep"]
INDUSTRY_AVG_WORDS = ["trung bình ngành", "bình quân ngành", "so với ngành", "mức chung của ngành"]
RISK_WORDS = ["rủi ro", "cảnh báo", "nguy cơ", "suy giảm", "bất lợi", "khó khăn tài chính", "điểm rủi ro",
              "xác suất", "dự báo", "khả năng xấu đi", "early warning", "dấu hiệu xấu", "dấu hiệu suy giảm"]
WHY_WORDS = ["vì sao", "tại sao", "giải thích", "căn cứ", "lý do", "nguyên nhân"]
OUT_OF_SCOPE = ["giá cổ phiếu", "giá cp", "thị giá", "có nên mua", "nên mua", "nên bán", "khuyến nghị mua",
                "mua hay bán", "giá mục tiêu", "chứng khoán phái sinh", "tỷ giá", "giá vàng", "thời tiết",
                "bóng đá", "lãi suất ngân hàng", "p/e", "pe ", "cổ tức", "room ngoại", "khối ngoại",
                "thanh khoản cổ phiếu", "vốn hóa", "dự đoán giá", "tiền lương", "mức lương", "quỹ lương", "tin đồn", "đầu tư vào mã nào"]
# Manual industry aliases in folded form -> (field, value as stored in the data).
INDUSTRY_ALIASES = {
    "thep": ("subindustry", "Thép"), "nganh thep": ("subindustry", "Thép"),
    "cong nghe": ("industry", "Công nghệ"), "cntt": ("industry", "Công nghệ"),
    "cong nghe thong tin": ("industry", "Công nghệ"),
    "bat dong san": ("industry", "Bất động sản"), "bds": ("industry", "Bất động sản"),
    "dia oc": ("industry", "Bất động sản"),
    "xay dung": ("industry", "Xây dựng & Vật liệu"), "vat lieu xay dung": ("industry", "Xây dựng & Vật liệu"),
    "thuc pham": ("industry", "Thực phẩm & Đồ uống"), "do uong": ("industry", "Thực phẩm & Đồ uống"),
    "hoa chat": ("industry", "Hóa chất"), "y te": ("industry", "Y tế"), "duoc": ("industry", "Y tế"),
    "ban le": ("industry", "Dịch vụ bán lẻ"), "tien ich": ("industry", "Dịch vụ tiện ích"),
    "dien": ("industry", "Dịch vụ tiện ích"), "nang luong": ("industry", "Dịch vụ tiện ích"),
    "du lich": ("industry", "Du lịch & Giải trí"), "giai tri": ("industry", "Du lịch & Giải trí"),
    "truyen thong": ("industry", "Phương tiện truyền thông"), "o to": ("industry", "Ôtô & linh kiện phụ tùng"),
    "tai nguyen": ("industry", "Tài nguyên"), "cong nghiep": ("industry", "Hàng hóa và dịch vụ công nghiệp"),
    "van tai": ("industry", "Hàng hóa và dịch vụ công nghiệp"), "logistics": ("industry", "Hàng hóa và dịch vụ công nghiệp"),
    "hang tieu dung": ("industry", "Đồ dùng cá nhân và đồ gia dụng"), "det may": ("industry", "Đồ dùng cá nhân và đồ gia dụng"),
    "vien thong": ("industry", "Viễn thông"),
}

# Common brand names not reconstructible from legal names.
COMPANY_ALIASES = {
    "hoa phat": "HPG", "hoa sen": "HSG", "nam kim": "NKG", "fpt": "FPT", "cmc": "CMG", "elcom": "ELC",
}


def metric_lexicon():
    """Return [(folded synonym, metric_id)] sorted longest-first."""
    items = [(fold(s), mid) for mid, (_, _, _, syns) in METRICS.items() for s in syns]
    return sorted(set(items), key=lambda x: (-len(x[0]), x[0]))


def has_any(text_folded: str, words) -> bool:
    return any(_contains(text_folded, fold(w)) for w in words)


def _contains(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    if re.fullmatch(r"[a-z0-9/ ]+", phrase):
        return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None
    return phrase in text


def metric_label(metric: str) -> str:
    return METRICS[metric][0]


def metric_unit(metric: str) -> str:
    return METRICS[metric][2]


def metric_kind(metric: str) -> str:
    return METRICS[metric][1]


def mask_trend_cues(text: str) -> str:
    """Mask intent phrases only for metric matching, retaining character positions.

    After accent folding, 'diễn biến lợi nhuận' contains 'biên lợi nhuận'.
    Recognize the whole trend cue first so its second word cannot become part
    of a ratio name. Explicit 'diễn biến biên lợi nhuận' still keeps the ratio.
    """
    cues = sorted({fold(word) for word in TREND_WORDS}, key=len, reverse=True)
    pattern = r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, cues)) + r")(?![a-z0-9])"
    return re.sub(pattern, lambda match: " " * len(match[0]), text)
