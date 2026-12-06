"""Financial concepts grounded in the project's metric definitions, without data queries."""

import re

from .terms import METRICS, fold, metric_lexicon

# Descriptions follow features.py: period income / end-of-period balances;
# quarterly profitability is not silently annualized or based on average assets.
DEFINITIONS = {
    "revenue": ("Doanh thu thuần", "Số tiền ghi nhận từ bán hàng và cung cấp dịch vụ sau các khoản giảm trừ. Đơn vị: tỷ đồng; doanh thu không đồng nghĩa tiền đã thu."),
    "net_income": ("Lợi nhuận sau thuế (LNST)", "Phần lợi nhuận còn lại sau chi phí và thuế. Đơn vị: tỷ đồng; LNST âm nghĩa là lỗ trong kỳ, nhưng không đồng nghĩa dòng tiền âm."),
    "net_income_parent": ("LNST cổ đông công ty mẹ", "Phần lợi nhuận sau thuế thuộc cổ đông công ty mẹ, tách khỏi phần thuộc cổ đông không kiểm soát. Đơn vị: tỷ đồng."),
    "total_assets": ("Tổng tài sản", "Tổng giá trị tài sản trên bảng cân đối kế toán tại thời điểm báo cáo. Đơn vị: tỷ đồng; là số dư cuối kỳ, không cộng các quý với nhau."),
    "total_liabilities": ("Nợ phải trả", "Các nghĩa vụ phải thanh toán, gồm cả nợ vay và những khoản phải trả khác. Đơn vị: tỷ đồng; nợ phải trả không chỉ là nợ ngân hàng."),
    "equity": ("Vốn chủ sở hữu", "Phần giá trị còn lại sau khi lấy tài sản trừ nợ phải trả. Đơn vị: tỷ đồng; là số dư cuối kỳ."),
    "cfo": ("Dòng tiền kinh doanh (CFO)", "Tiền thuần tạo ra hoặc sử dụng trong hoạt động kinh doanh. CFO dương là dòng tiền vào thuần; CFO âm là dòng tiền ra thuần. Khác LNST vì có khoản ghi nhận lợi nhuận chưa thu tiền. Đơn vị: tỷ đồng."),
    "cfi": ("Dòng tiền đầu tư (CFI)", "Tiền thuần từ mua, bán tài sản dài hạn và các khoản đầu tư. CFI âm có thể gắn với chi đầu tư; cần xem nội dung giao dịch. Đơn vị: tỷ đồng."),
    "cff": ("Dòng tiền tài chính (CFF)", "Tiền thuần từ huy động, hoàn trả vốn và nợ vay, chi trả cho chủ sở hữu. Đơn vị: tỷ đồng."),
    "net_margin": ("Biên lợi nhuận ròng", "Công thức: LNST / doanh thu thuần × 100 (%). Cho biết mỗi 100 đồng doanh thu tạo ra bao nhiêu đồng lợi nhuận sau thuế; doanh thu rất nhỏ có thể làm tỷ lệ tăng mạnh."),
    "roa": ("ROA — tỷ suất sinh lời trên tài sản", "Trong dự án: LNST trong kỳ / tổng tài sản cuối kỳ × 100 (%). Thể hiện lợi nhuận tương ứng quy mô tài sản. ROA quý chưa được nhân lên thành tỷ lệ năm; cách tính dùng tài sản bình quân ở nguồn khác có thể cho kết quả khác."),
    "roe": ("ROE — tỷ suất sinh lời trên vốn chủ", "Trong dự án: LNST trong kỳ / vốn chủ sở hữu cuối kỳ × 100 (%). Cho biết lợi nhuận tương ứng quy mô vốn chủ. Vốn chủ thấp có thể làm ROE cao; dự án không tính khi vốn chủ ≤ 0. ROE quý chưa được quy đổi thành năm."),
    "debt_to_assets": ("Nợ / tổng tài sản", "Công thức: nợ phải trả / tổng tài sản × 100 (%). Thể hiện tỷ trọng tài sản được tài trợ bằng nợ phải trả; cần so sánh cùng ngành và cùng kỳ."),
    "debt_to_equity": ("Nợ / vốn chủ", "Công thức: nợ phải trả / vốn chủ sở hữu. Đơn vị: lần; 2 lần nghĩa là nợ bằng hai lần vốn chủ. Khác tỷ lệ nợ trên tài sản tính bằng %."),
    "equity_ratio": ("Vốn chủ / tổng tài sản", "Công thức: vốn chủ sở hữu / tổng tài sản × 100 (%). Thể hiện tỷ trọng vốn chủ trong nguồn tài trợ tài sản."),
    "cfo_to_assets": ("CFO / tổng tài sản", "Công thức: dòng tiền kinh doanh trong kỳ / tổng tài sản cuối kỳ × 100 (%). Đo dòng tiền kinh doanh tương ứng quy mô tài sản."),
    "accruals_to_assets": ("Dồn tích / tổng tài sản", "Trong dự án: (LNST − CFO) / tổng tài sản × 100 (%). Cho biết chênh lệch giữa lợi nhuận ghi nhận và dòng tiền kinh doanh; một kỳ chênh lệch lớn chưa đủ kết luận có sai phạm."),
    "revenue_yoy": ("Tăng trưởng doanh thu cùng kỳ", "Công thức: (doanh thu kỳ này / doanh thu cùng kỳ năm trước − 1) × 100 (%). Chỉ tính khi kỳ gốc dương; cùng kỳ theo quý là cùng quý năm trước."),
    "net_income_yoy": ("Tăng trưởng LNST cùng kỳ", "Công thức: (LNST kỳ này / LNST cùng kỳ năm trước − 1) × 100 (%). Chỉ tính khi kỳ gốc dương; khi kỳ gốc lỗ, không diễn giải bằng công thức tăng trưởng này."),
    "audit_adjustment_pct": ("Chênh lệch LNST sau kiểm toán", "So sánh LNST năm đã kiểm toán với tổng LNST bốn báo cáo quý cùng cơ sở: (LNST năm − tổng bốn quý) / |tổng bốn quý| × 100 (%). Dự án chỉ tính khi |tổng bốn quý| lớn hơn 1 tỷ đồng. Có chênh lệch không tự chứng minh gian lận."),
    "eps": ("EPS — lợi nhuận trên mỗi cổ phiếu", "Về khái niệm: lợi nhuận thuộc cổ đông phổ thông / số cổ phiếu phổ thông bình quân gia quyền; thường tính bằng đồng/cổ phiếu. Bộ dữ liệu hiện tại chưa có EPS để tra cứu doanh nghiệp."),
    "ebitda": ("EBITDA", "Lợi nhuận trước lãi vay, thuế, khấu hao tài sản hữu hình và vô hình. Bộ dữ liệu hiện tại chưa có chỉ tiêu này để tra cứu doanh nghiệp."),
    "gross_profit": ("Lợi nhuận gộp", "Về khái niệm: doanh thu thuần trừ giá vốn hàng bán. Khác lợi nhuận sau thuế vì chưa trừ các khoản chi phí còn lại và thuế. Bộ dữ liệu hiện tại chưa có giá vốn để tra cứu chỉ tiêu này."),
    "cost_of_goods": ("Giá vốn hàng bán", "Chi phí của hàng hóa hoặc dịch vụ tương ứng với doanh thu đã ghi nhận. Bộ dữ liệu hiện tại chưa tách chỉ tiêu này; không thể suy ra giá vốn chỉ từ doanh thu và LNST."),
    "gross_margin": ("Biên lợi nhuận gộp", "Công thức khái niệm: (doanh thu thuần − giá vốn hàng bán) / doanh thu thuần × 100 (%). Bộ dữ liệu hiện tại chưa tách giá vốn nên chưa có chỉ tiêu này; khác biên lợi nhuận ròng dùng LNST."),
}
EXTRA_ALIASES = [("biên lợi nhuận gộp", "gross_margin"), ("biên gộp", "gross_margin"),
                 ("gross margin", "gross_margin"), ("eps", "eps"), ("ebitda", "ebitda"),
                 ("lợi nhuận gộp", "gross_profit"), ("lãi gộp", "gross_profit"), ("gross profit", "gross_profit"),
                 ("giá vốn hàng bán", "cost_of_goods"), ("giá vốn", "cost_of_goods"),
                 ("lợi nhuận trên mỗi cổ phiếu", "eps")]
OVERVIEW = ["revenue", "net_income", "net_margin", "roa", "roe", "debt_to_assets", "cfo", "accruals_to_assets"]


def explanation_metrics(text: str):
    aliases = dict(sorted(metric_lexicon() + [(fold(a), m) for a, m in EXTRA_ALIASES], key=lambda p: -len(p[0])))
    pattern = r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, aliases)) + r")(?![a-z0-9])"
    return list(dict.fromkeys(aliases[m[0]] for m in re.finditer(pattern, text)))


def explanation_request(text: str):
    """None means not a concept request; [] means a broad overview."""
    metrics = explanation_metrics(text)
    explicit = re.search(r"\b(giai thich|la gi|y nghia|cong thuc|cach tinh|dinh nghia|khai niem|phan biet|tong quan)\b", text)
    compare = len(metrics) >= 2 and re.search(r"\b(so sanh|khac nhau)\b", text)
    if not (explicit or compare):
        return None
    if re.search(r"\b(bao nhieu|top|xep hang|cao nhat|thap nhat)\b|[<>]|\d", text):
        return None
    if metrics:
        return metrics
    general = re.search(r"\b(cac|nhung|tat ca|tong quan)\s+(?:nhom\s+)?(chi so|chi tieu)\b", text)
    if general or re.fullmatch(r"(?:hay |cho toi |giup toi )?(?:giai thich|y nghia)(?: ve)? (?:chi so|chi tieu)(?: tai chinh)?", text):
        return []
    return None


def label(metric):
    return DEFINITIONS.get(metric, (METRICS.get(metric, (metric,))[0], ""))[0]


def explain(metrics: list) -> str:
    selected = metrics or OVERVIEW
    intro = "Các chỉ số tài chính chính trong hệ thống:\n\n" if not metrics else ""
    sections = [f"{i}. {label(metric)}\n{DEFINITIONS[metric][1]}" for i, metric in enumerate(selected, 1)]
    note = "\n\nTrong bộ dữ liệu của dự án, chỉ tiêu tiền tệ dùng tỷ đồng; tỷ lệ dùng %, riêng nợ/vốn chủ dùng lần. Đây là phần giải thích khái niệm và quy ước tính của dự án."
    follow = "\n\nBạn có thể hỏi tiếp: ‘ROA và ROE khác nhau thế nào?’ hoặc ‘CFO âm có ý nghĩa gì?’." if not metrics else ""
    return intro + "\n\n".join(sections) + note + follow


def explanation_prompt(metrics: list) -> str:
    return ("Bạn giải thích kiến thức tài chính bằng tiếng Việt dễ hiểu. Chỉ trả JSON theo schema. "
            "Dùng action='explain', code='', message là câu trả lời đầy đủ. "
            "Với yêu cầu tổng quát, hãy giới thiệu các nhóm chỉ số và ví dụ rồi mới mời hỏi sâu hơn; "
            "không hỏi người dùng chọn chỉ số trước khi cung cấp phần giải thích. "
            "Nêu ý nghĩa, công thức và ví dụ số giả định nếu cần; ghi rõ ví dụ giả định. "
            "Không khẳng định số liệu của doanh nghiệp, không khuyến nghị mua bán hay tự bịa ngưỡng tốt/xấu chung. "
            "Bám các định nghĩa sau; không biến công thức cuối kỳ thành bình quân hoặc tự quy đổi quý thành năm:\n\n"
            + explain(metrics))
