import pandas as pd
import pytest

from financial_assistant.execution import run_inline
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import parse
from financial_assistant.nlp.terms import fold


class InlineRunner:
    def __init__(self, frames):
        self.frames = frames

    def run(self, code):
        return run_inline(code, self.frames)


@pytest.fixture(scope="module")
def setup(synthetic):
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    catalog = Catalog.from_frames(synthetic["df"], synthetic["companies"])
    return frames, catalog, TextToPandas(frames, catalog, InlineRunner(frames), llm=None)


def test_fold_removes_vietnamese_diacritics():
    assert fold("Lợi nhuận Đột biến") == "loi nhuan dot bien"


def test_catalog_latest_period_requires_coverage(setup):
    _, catalog, _ = setup
    assert catalog.latest_period == "2025Q4"          # 5/6 companies reported (>= 60%)
    assert catalog.has_period(2024, 3) and not catalog.has_period(2030, 1)


@pytest.mark.parametrize("question,intent,tickers,metric", [
    ("Doanh thu của HPG quý 3 năm 2024 là bao nhiêu?", "lookup", ["HPG"], "revenue"),
    ("ROE của Hòa Phát năm 2024", "lookup", ["HPG"], "roe"),
    ("So sánh lợi nhuận sau thuế của HPG và HSG quý 2/2024", "compare", ["HPG", "HSG"], "net_income"),
    ("Top 3 công ty có doanh thu cao nhất quý 4 năm 2024", "rank", [], "revenue"),
    ("Xu hướng biên lợi nhuận ròng của VNM từ 2021 đến 2025", "trend", ["VNM"], "net_margin"),
])
def test_parser_understands_core_intents(setup, question, intent, tickers, metric):
    _, catalog, _ = setup
    frame = parse(question, catalog)
    assert frame.action == "execute"
    assert frame.intent == intent
    assert frame.tickers == tickers
    assert metric in frame.metrics


def test_parser_actions_for_unanswerable_questions(setup):
    _, catalog, _ = setup
    assert parse("Giá cổ phiếu HPG hôm nay bao nhiêu?", catalog).action == "out_of_scope"
    assert parse("Doanh thu của ZZZ quý 1 năm 2024", catalog).action == "no_data"
    assert parse("Doanh thu của HPG năm 2030", catalog).action == "no_data"
    assert parse("Cho tôi xem số liệu", catalog).action == "clarify"


def test_lookup_matches_direct_pandas(setup, synthetic):
    _, _, t2p = setup
    answer = t2p.answer("Doanh thu của HPG quý 3 năm 2024 là bao nhiêu?", "rule_based")
    assert answer.action == "execute", answer.error
    df = synthetic["df"]
    expected = df.loc[(df.ticker == "HPG") & (df.period == "2024Q3"), "revenue"].iloc[0]
    value = answer.value
    got = value if not isinstance(value, pd.DataFrame) else value["revenue"].iloc[0]
    assert got == pytest.approx(expected)


def test_rank_returns_sorted_top_k(setup, synthetic):
    _, _, t2p = setup
    answer = t2p.answer("Top 3 công ty có doanh thu cao nhất quý 4 năm 2024", "rule_based")
    assert answer.action == "execute", answer.error
    df = synthetic["df"]
    expected = df.loc[df.period == "2024Q4"].nlargest(3, "revenue").ticker.tolist()
    assert answer.value.ticker.tolist() == expected


def test_industry_aggregate_uses_industry_filter(setup, synthetic):
    _, _, t2p = setup
    answer = t2p.answer("Biên lợi nhuận ròng trung bình ngành thép quý 4/2024", "rule_based")
    assert answer.action == "execute", answer.error
    df = synthetic["df"]
    expected = df.loc[(df.subindustry == "Thép") & (df.period == "2024Q4"), "net_margin"].mean()
    value = answer.value if not isinstance(answer.value, pd.DataFrame) else answer.value.select_dtypes("number").iloc[0, -1]
    assert value == pytest.approx(expected)


def test_llm_methods_degrade_gracefully_without_credentials(setup):
    _, _, t2p = setup
    answer = t2p.answer("Doanh thu của HPG quý 3 năm 2024", "llm_full")
    assert answer.action in ("not_configured", "error")
    hybrid = t2p.answer("Doanh thu của HPG quý 3 năm 2024", "hybrid")
    assert hybrid.action == "execute"


def test_generated_code_passes_the_validator(setup):
    from financial_assistant.execution import validate_code
    _, _, t2p = setup
    for q in ["Những công ty có dòng tiền hoạt động kinh doanh âm quý 2/2025",
              "Công ty nào lỗ 2 quý liên tiếp?", "Tăng trưởng doanh thu của FPT năm 2024 so với 2023",
              "ROE của HPG so với trung bình ngành"]:
        answer = t2p.answer(q, "rule_based")
        if answer.code:
            validate_code(answer.code)
