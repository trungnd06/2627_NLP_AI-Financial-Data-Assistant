"""Prompt construction for LLM Text-to-Pandas (schema, dictionary, retrieved few-shot).

Design follows DAIL-SQL / DIN-SQL practice: a stable system prompt that carries the schema
and rules (cache-friendly prefix), an optional domain dictionary, and question-specific
few-shot examples chosen by similarity *only* from the ``examples`` split.
"""

import json

import pandas as pd

from .terms import METRICS

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["execute", "explain", "clarify", "no_data", "out_of_scope"]},
        "understood": {"type": "string", "description": "Câu hỏi đã hiểu, diễn đạt lại ngắn gọn bằng tiếng Việt"},
        "code": {"type": "string", "description": "Mã Pandas gán kết quả vào biến result; rỗng nếu không thực thi"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "message": {"type": "string", "description": "Câu trả lời kiến thức khi explain; câu hỏi lại/thông báo cho các hành động khác execute"},
    },
    "required": ["action", "understood", "code", "assumptions", "message"],
    "additionalProperties": False,
}

RULES = """Quy tắc bắt buộc:
1. Chỉ dùng các biến có sẵn: df (theo quý), dfy (theo năm), pd, np. KHÔNG import, KHÔNG đọc/ghi file, KHÔNG dùng eval/query, KHÔNG truy cập thuộc tính bắt đầu bằng '_'.
   KHÔNG vẽ hay ghi file (plot, to_csv, savefig...), KHÔNG dùng str.format (dùng f-string), KHÔNG gán vào pd/np.
2. Gán kết quả cuối cùng vào biến `result` (DataFrame, Series hoặc một số). Không thay đổi df/dfy.
3. Tiền tệ đơn vị tỷ đồng; tỷ lệ tính bằng % (12.5 nghĩa là 12,5%); debt_to_equity tính bằng lần.
4. Câu hỏi theo NĂM dùng dfy (số liệu BCTC năm, ưu tiên bản kiểm toán; thiếu thì cộng đủ 4 quý, số dư lấy cuối năm). Câu hỏi theo QUÝ dùng df với cột period dạng 'YYYYQn'.
5. Không nêu kỳ: với một doanh nghiệp lấy kỳ gần nhất có dữ liệu của doanh nghiệp đó; với câu hỏi nhiều doanh nghiệp (xếp hạng/lọc/tổng hợp) dùng kỳ chung gần nhất {latest}.
6. Xếp hạng: sắp theo chỉ tiêu, hòa thì theo ticker tăng dần; mặc định 5 doanh nghiệp nếu không nêu số lượng. Danh sách lọc sắp theo ticker.
7. Kết quả bảng nên có cột ticker (và period hoặc year khi liên quan) cùng các cột chỉ tiêu được hỏi; giữ nguyên tên cột gốc.
8. "Lỗ" nghĩa là net_income < 0; "dòng tiền kinh doanh âm" nghĩa là cfo < 0. "Ngành thép" là subindustry == 'Thép'.
9. Tăng trưởng (%) = (kỳ hiện tại / kỳ gốc − 1) × 100, chỉ tính khi kỳ gốc > 0; cùng kỳ = cùng quý năm trước.
10. N quý liên tiếp: xét đúng N quý liền nhau theo period_index kết thúc tại kỳ được hỏi (hoặc {latest}), đủ dữ liệu cả N quý.
11. Trung bình ngành của tỷ lệ = trung bình cộng giá trị của các doanh nghiệp trong ngành.
12. Giữ TẤT CẢ điều kiện trong câu hỏi, gắn đúng chỉ tiêu cho từng ngưỡng. VÀ/đồng thời dùng &, HOẶC dùng |; đặt ngoặc từng phép so sánh và tôn trọng nhóm ngoặc.
    Ví dụ doanh thu > 1000 tỷ VÀ lợi nhuận âm: (df['revenue'] > 1000) & (df['net_income'] < 0). Giữ nguyên >=, <= và đơn vị.
    Thiếu dữ liệu của một chỉ tiêu không được coi là thỏa điều kiện đó. Lọc đủ điều kiện trước khi đếm/xếp hạng.
    Nếu chưa hiểu một điều kiện thì hỏi lại; không thực thi phần điều kiện còn lại.
13. "Loại trừ/ngoại trừ/không tính HPG" là bỏ HPG khỏi phạm vi, KHÔNG phải tra cứu riêng HPG. Lọc ~df['ticker'].isin([...]) trước khi tổng hợp/đếm/xếp hạng/head, giữ đủ k doanh nghiệp nếu còn đủ ứng viên. Tách mã cần xem với mã bị loại trừ.
14. "Diễn biến lợi nhuận" là xu hướng số lợi nhuận net_income (tỷ đồng). Chỉ dùng net_margin (%) khi câu hỏi nêu rõ biên/tỷ suất lợi nhuận; "diễn biến biên lợi nhuận" vẫn là net_margin.
15. Câu hỏi khái niệm, ý nghĩa, công thức hoặc phân biệt chỉ số dùng action='explain', code='', message chứa câu trả lời đầy đủ.
    Ví dụ 'giải thích các chỉ số' cần giới thiệu các nhóm chỉ số, không hỏi chọn chỉ số trước. Khái niệm không cần mã/kỳ; phân biệt ví dụ giả định với số liệu thật.
    Không khẳng định giá trị doanh nghiệp nếu chưa truy vấn. Câu hỏi cần tính số liệu vẫn dùng execute và sandbox.
16. action='no_data' nếu mã/kỳ không có trong dữ liệu ({years}); action='clarify' nếu thiếu thông tin để trả lời (không rõ chỉ tiêu hoặc đối tượng);
    action='out_of_scope' với giá cổ phiếu, khuyến nghị mua/bán, thông tin ngoài báo cáo tài chính. Khi đó code để rỗng.
"""


def schema_text(df: pd.DataFrame, dfy: pd.DataFrame, dictionary: dict) -> str:
    def describe(frame, name):
        lines = [f"Bảng `{name}` – {len(frame):,} dòng. Cột:"]
        for col in frame.columns:
            if col in ("financial_record_id", "source_observation_ids", "quality_flags", "provider_report_type",
                       "exploration_eligible", "available_at", "period_end"):
                continue
            meta = dictionary.get(col, {})
            unit = f" [{meta.get('unit')}]" if meta.get("unit") else ""
            lines.append(f"- {col} ({frame[col].dtype}){unit}: {meta.get('description', '')}")
        return "\n".join(lines)

    industries = sorted(df.industry.dropna().unique())
    subs = sorted(df.subindustry.dropna().unique())
    parts = [describe(df, "df"), describe(dfy, "dfy"),
             "Giá trị cột industry (ICB cấp 2): " + "; ".join(industries),
             "Một số giá trị subindustry (ICB cấp 4): " + "; ".join(subs[:60]),
             f"Kỳ có dữ liệu: {df.period.min()} → {df.period.max()}.",
             "Ví dụ 3 dòng df:\n" + df[["ticker", "short_name", "industry", "subindustry", "period", "revenue",
                                        "net_income", "cfo", "net_margin", "debt_to_assets"]].head(3).to_string(index=False)]
    return "\n\n".join(parts)


def dictionary_text() -> str:
    lines = ["Từ điển thuật ngữ tài chính (từ đồng nghĩa → cột):"]
    for metric, (label, kind, unit, synonyms) in METRICS.items():
        lines.append(f"- {metric} ({label}; {unit}; {'luồng' if kind == 'flow' else 'số dư' if kind == 'stock' else 'tỷ lệ'}): "
                     + ", ".join(synonyms[:8]))
    lines.append("Công thức: net_margin = net_income/revenue×100; roa = net_income/total_assets×100; "
                 "roe = net_income/equity×100; debt_to_assets = total_liabilities/total_assets×100; "
                 "debt_to_equity = total_liabilities/equity; accruals_to_assets = (net_income − cfo)/total_assets×100.")
    return "\n".join(lines)


def build_system_prompt(df, dfy, dictionary: dict, latest: str, years: list, *, with_dictionary: bool) -> str:
    header = ("Bạn là trợ lý phân tích báo cáo tài chính doanh nghiệp niêm yết Việt Nam. Nhiệm vụ: chuyển câu hỏi "
              "tiếng Việt thành mã Pandas chính xác trên dữ liệu đã cho, giải thích kiến thức tài chính, hoặc chọn hành động hỏi lại/không có dữ liệu/"
              "ngoài phạm vi. Trả lời đúng định dạng JSON được yêu cầu.")
    parts = [header, schema_text(df, dfy, dictionary),
             RULES.format(latest=latest, years=f"{years[0]}–{years[-1]}")]
    if with_dictionary:
        parts.append(dictionary_text())
    return "\n\n".join(parts)


def format_example(example: dict) -> str:
    answer = {"action": example.get("expected_action", "execute"), "understood": example.get("understood", ""),
              "code": example.get("gold_code") or "", "assumptions": [], "message": example.get("expected_message", "")}
    return f"Câu hỏi: {example['question']}\nJSON: {json.dumps(answer, ensure_ascii=False)}"


class ExampleRetriever:
    """Character n-gram TF-IDF retrieval over the few-shot pool (examples split only)."""

    def __init__(self, examples: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from .terms import fold

        self.examples = examples
        self._fold = fold
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([fold(e["question"]) for e in examples]) if examples else None

    def top(self, question: str, k: int = 6) -> list[dict]:
        if not self.examples:
            return []
        scores = (self.matrix @ self.vectorizer.transform([self._fold(question)]).T).toarray().ravel()
        order = scores.argsort()[::-1]
        chosen, families = [], set()
        for idx in order:  # diversify: at most one example per template family
            ex = self.examples[idx]
            family = ex.get("template_family_id", f"example_{idx}")
            if family in families:
                continue
            chosen.append(ex)
            families.add(family)
            if len(chosen) == k:
                break
        return chosen
