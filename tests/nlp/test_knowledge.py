"""Concept answers are useful without company/period and never execute generated code."""

import pytest

from financial_assistant.assistant.service import FinancialAssistant
from financial_assistant.execution import run_inline
from financial_assistant.nlp.frame import ACTIONS
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.knowledge import DEFINITIONS
from financial_assistant.nlp.llm import LLMReply
from financial_assistant.nlp.prompts import OUTPUT_SCHEMA
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import parse
from financial_assistant.nlp.terms import METRICS


class NeverRun:
    def run(self, code):
        raise AssertionError("A concept answer must not execute code")


class FakeLLM:
    def __init__(self, data=None, ok=True):
        self.data, self.ok, self.calls = data, ok, []

    def complete_json(self, system, messages):
        self.calls.append((system, messages))
        return LLMReply(self.ok, data=self.data, input_tokens=10, output_tokens=20)


@pytest.fixture(scope="module")
def env(synthetic):
    return {"df": synthetic["df"], "dfy": synthetic["dfy"]}, Catalog.from_frames(synthetic["df"], synthetic["companies"])


@pytest.mark.parametrize("question", ["giải thích các chỉ số", "Giải thích các chỉ số tài chính",
    "giải thích chỉ số", "Các chỉ tiêu tài chính có ý nghĩa gì?", "cho tôi tổng quan các chỉ số"])
@pytest.mark.parametrize("method", ["rule_based", "hybrid", "llm_full"])
def test_broad_question_gets_an_overview_without_key(question, method, env):
    answer = TextToPandas(env[0], env[1], NeverRun()).answer(question, method)
    assert answer.action == "explain" and answer.source == "knowledge"
    assert all(word in answer.explanation for word in ("ROA", "ROE", "CFO", "Biên lợi nhuận", "tỷ đồng"))
    assert not answer.code and answer.value is None and not answer.message
    assert answer.frame["period"] is None and answer.frame["tickers"] == []
    assert answer.llm_input_tokens == 0


@pytest.mark.parametrize("question,metrics", [
    ("ROA là gì?", ["roa"]), ("CFO âm có ý nghĩa gì?", ["cfo"]),
    ("ROA và ROE khác nhau thế nào?", ["roa", "roe"]),
    ("Phân biệt lợi nhuận và dòng tiền kinh doanh", ["net_income", "cfo"]),
    ("Công thức biên lợi nhuận ròng", ["net_margin"]),
    ("EPS là gì?", ["eps"]), ("Biên lợi nhuận gộp là gì?", ["gross_margin"]),
    ("EBITDA là gì?", ["ebitda"]), ("giai thich ROE", ["roe"]),
    ("Lợi nhuận gộp là gì?", ["gross_profit"]),
    ("Lợi nhuận trên mỗi cổ phiếu là gì?", ["eps"]),
    ("Giá vốn hàng bán là gì?", ["cost_of_goods"]),
])
def test_specific_definitions_are_available_without_financial_data(question, metrics, env):
    answer = TextToPandas(env[0], env[1], NeverRun()).answer(question, "rule_based")
    assert answer.action == "explain" and answer.frame["metrics"] == metrics
    assert all(DEFINITIONS[m][0] in answer.explanation for m in metrics)


def test_all_supported_analytics_metrics_have_definitions():
    assert set(METRICS) <= set(DEFINITIONS)
    assert "explain" in ACTIONS and "explain" in OUTPUT_SCHEMA["properties"]["action"]["enum"]


@pytest.mark.parametrize("question", ["ROE của HPG năm 2024 là bao nhiêu?",
    "Doanh thu HPG quý 4/2024", "Top 3 công ty ROA cao nhất năm 2024",
    "Giải thích ROE của HPG năm 2024", "Giá cổ phiếu HPG hôm nay", "EPS của FPT năm 2024"])
def test_company_data_questions_are_not_replaced_with_generic_definitions(question, env):
    assert parse(question, env[1]).action != "explain"


@pytest.mark.parametrize("method", ["hybrid", "llm_schema", "llm_dict", "llm_full"])
def test_gemini_receives_a_concept_prompt_and_returns_text(method, env):
    llm = FakeLLM({"action": "explain", "message": "ROA xét tài sản; ROE xét vốn chủ.", "code": "result = 1"})
    answer = TextToPandas(env[0], env[1], NeverRun(), llm=llm).answer("ROA và ROE khác nhau thế nào?", method)
    assert answer.action == "explain" and answer.source == "llm" and not answer.code
    assert "ROA xét tài sản" in answer.explanation and len(llm.calls) == 1
    system, _ = llm.calls[0]
    assert "action='explain'" in system and "cuối kỳ" in system
    assert "Cột:" not in system and "Ví dụ 3 dòng df" not in system
    assert answer.llm_input_tokens == 10 and answer.llm_output_tokens == 20


@pytest.mark.parametrize("data,ok", [
    ({"action": "execute", "code": "import os"}, True),
    ({"action": "clarify", "message": "Chọn chỉ số?"}, True),
    ({"action": "explain", "message": ""}, True),
    ({}, False), ([], True),
])
def test_unusable_llm_reply_falls_back_to_meaningful_glossary(data, ok, env):
    answer = TextToPandas(env[0], env[1], NeverRun(), llm=FakeLLM(data, ok)).answer("giải thích các chỉ số", "hybrid")
    assert answer.action == "explain" and answer.source == "knowledge"
    assert "ROA" in answer.explanation and "CFO" in answer.explanation and not answer.code


def test_generic_llm_can_return_explanation_without_execution(env):
    llm = FakeLLM({"action": "explain", "message": "Đọc báo cáo cần xem lợi nhuận cùng dòng tiền.", "code": "result = 1"})
    answer = TextToPandas(env[0], env[1], NeverRun(), llm=llm).answer("Hướng dẫn đọc báo cáo", "llm_full")
    assert answer.action == "explain" and answer.explanation and not answer.code
    assert answer.frame["intent"] == "explain_metric"


def test_service_returns_knowledge_text_without_table_or_fake_data_provenance(env):
    service = FinancialAssistant.__new__(FinancialAssistant)
    service.config = {"nlp": {"default_method": "hybrid"}}
    service.catalog, service.llm_available = env[1], False
    service.nlp = TextToPandas(env[0], env[1], NeverRun())
    payload = service.ask("giải thích các chỉ số")
    assert payload["action"] == "explain" and payload["type"] == "knowledge"
    assert payload["explanation"] and not payload["message"]
    assert payload["result"] is None and payload["chart"] is None and payload["code"] == ""
    assert "Từ điển" in payload["provenance"]["data"]


def test_data_lookup_still_executes_with_a_runner(env):
    class Runner:
        def run(self, code):
            return run_inline(code, env[0])

    answer = TextToPandas(env[0], env[1], Runner()).answer("ROE HPG năm 2024", "rule_based")
    assert answer.action == "execute" and answer.value.ticker.tolist() == ["HPG"]
