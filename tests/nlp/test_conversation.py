"""Conversational numerical QA: inherited scope, exact values and session isolation."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path

import pytest

from financial_assistant.assistant.conversation import (ConversationalAssistant, ConversationStore,
                                                        ConversationCapacityError)
from financial_assistant.execution import run_inline
from financial_assistant.execution.runner import encode_value
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.schema_linking.catalog import Catalog


class LocalAssistant:
    def __init__(self, synthetic):
        self.catalog = Catalog.from_frames(synthetic["df"], synthetic["companies"])
        self.frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
        self.engine = TextToPandas(self.frames, self.catalog, self)

    def run(self, code):
        return run_inline(code, self.frames)

    def ask(self, question, method=None):
        answer = self.engine.answer(question, method or "rule_based")
        return {"question": question, "action": answer.action, "frame": answer.frame,
                "message": answer.message, "explanation": answer.explanation,
                "assumptions": list(answer.assumptions), "code": answer.code,
                "result": encode_value(answer.value) if answer.value is not None else None,
                "error": answer.error}


@pytest.fixture
def chat(synthetic):
    return ConversationalAssistant(LocalAssistant(synthetic))


def turn(chat, question, previous=None):
    return chat.ask(question, "rule_based", conversation_id=previous["conversation"]["id"] if previous else None)


def test_metric_growth_and_added_company_with_exact_result(chat, synthetic):
    first = turn(chat, "Doanh thu HPG năm 2024")
    second = turn(chat, "Còn lợi nhuận thì sao?", first)
    assert second["action"] == "execute", second
    assert second["frame"]["tickers"] == ["HPG"] and second["frame"]["metrics"] == ["net_income"]
    assert second["frame"]["period"]["year"] == 2024
    growth = turn(chat, "So với năm trước tăng bao nhiêu?", second)
    assert growth["action"] == "execute" and growth["frame"]["intent"] == "growth", growth
    annual = synthetic["dfy"].loc[lambda d: d.ticker.eq("HPG")].set_index("year").net_income
    assert growth["result"]["value"] == pytest.approx((annual[2024] / annual[2023] - 1) * 100)
    compare = turn(chat, "So sánh thêm HSG", growth)
    assert compare["action"] == "execute" and compare["frame"]["intent"] == "compare", compare
    assert set(compare["frame"]["tickers"]) == {"HPG", "HSG"}
    assert compare["frame"]["period"]["year"] == 2024


@pytest.mark.parametrize("question,field,value", [
    ("Còn ROE?", "metrics", ["roe"]), ("Còn HSG thì sao?", "tickers", ["HSG"]),
    ("Còn năm 2023?", "period", 2023), ("con loi nhuan thi sao", "metrics", ["net_income"]),
    ("Lợi nhuận?", "metrics", ["net_income"]),
])
def test_slot_followups(chat, question, field, value):
    first = turn(chat, "Doanh thu HPG năm 2024")
    result = turn(chat, question, first)
    assert result["action"] == "execute", result
    actual = result["frame"][field]
    assert (actual["year"] if field == "period" else actual) == value
    assert result["conversation"]["used_context"]
    assert result["question"] == question


def test_quarter_rollover_and_year_inheritance(chat):
    first = turn(chat, "Doanh thu HPG quý 1/2024")
    previous = turn(chat, "Còn quý trước?", first)
    assert previous["frame"]["period"]["year"] == 2023
    assert previous["frame"]["period"]["quarter"] == 4
    next_question = turn(chat, "Còn quý 2?", previous)
    assert next_question["frame"]["period"]["year"] == 2023
    assert next_question["frame"]["period"]["quarter"] == 2


def test_compare_previous_quarter_is_not_same_quarter_last_year(chat):
    first = turn(chat, "Doanh thu HPG quý 1/2024")
    result = turn(chat, "So với quý trước tăng bao nhiêu?", first)
    assert result["frame"]["intent"] == "growth"
    assert [(p["year"], p["quarter"]) for p in result["frame"]["periods"]] == [(2024, 1), (2023, 4)]


def test_pending_missing_company_can_be_completed(chat):
    first = turn(chat, "Doanh thu năm 2024")
    assert first["action"] == "clarify"
    result = turn(chat, "HPG", first)
    assert result["action"] == "execute", result
    assert result["frame"]["tickers"] == ["HPG"] and result["frame"]["period"]["year"] == 2024


def test_ambiguous_pronoun_is_not_guessed_and_can_be_clarified(chat):
    first = turn(chat, "So sánh doanh thu HPG và HSG năm 2024")
    ambiguous = turn(chat, "Lợi nhuận của nó thì sao?", first)
    assert ambiguous["action"] == "clarify" and not ambiguous["code"]
    assert "doanh nghiệp nào" in ambiguous["message"]
    result = turn(chat, "HSG", ambiguous)
    assert result["action"] == "execute", result
    assert result["frame"]["tickers"] == ["HSG"] and result["frame"]["metrics"] == ["net_income"]


def test_new_complete_question_does_not_inherit_old_filters_or_year(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024, loại trừ HPG")
    result = turn(chat, "ROE của FPT", first)
    assert result["action"] == "execute"
    assert result["frame"]["period"]["kind"] == "latest"
    assert not result["frame"]["excluded_tickers"] and not result["conversation"]["used_context"]


def test_ranking_keeps_all_conditions_and_exclusions_when_changing_year(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu trên 1000 tỷ và lợi nhuận âm năm 2024, loại trừ HPG")
    result = turn(chat, "Còn năm 2023?", first)
    assert result["action"] == "execute", result
    frame = result["frame"]
    assert frame["intent"] == "rank" and frame["k"] == 3 and frame["excluded_tickers"] == ["HPG"]
    assert frame["condition_expression"]["operator"] == "and"
    assert {leaf["metric"] for leaf in frame["condition_expression"]["children"]} == {"revenue", "net_income"}
    assert frame["period"]["year"] == 2023


def test_explain_followup_does_not_run_company_query(chat):
    first = turn(chat, "ROA của HPG năm 2024")
    result = turn(chat, "Chỉ số đó có ý nghĩa gì?", first)
    assert result["action"] == "explain" and not result["code"]
    assert result["frame"]["metrics"] == ["roa"]
    roe = turn(chat, "Còn ROE?", result)
    assert roe["action"] == "explain" and roe["frame"]["metrics"] == ["roe"]


def test_greeting_and_thanks_preserve_financial_context(chat):
    first = turn(chat, "Doanh thu HPG năm 2024")
    greeting = turn(chat, "xin chào", first)
    thanks = turn(chat, "cảm ơn", greeting)
    assert greeting["source"] == "conversation" and thanks["action"] == "explain"
    result = turn(chat, "Còn lợi nhuận?", thanks)
    assert result["action"] == "execute" and result["frame"]["tickers"] == ["HPG"]


@pytest.mark.parametrize("question", ["Còn nó thì sao?", "So với năm trước tăng bao nhiêu?"])
def test_followup_without_context_asks_instead_of_inventing(chat, question):
    result = turn(chat, question)
    assert result["action"] == "clarify" and not result["code"]


def test_reset_and_standalone_new_topic(chat):
    first = turn(chat, "Doanh thu HPG năm 2024")
    reset = turn(chat, "hội thoại mới", first)
    result = turn(chat, "Còn lợi nhuận?", reset)
    assert reset["conversation"]["cleared"] and result["action"] == "clarify"
    full = turn(chat, "Chủ đề mới: ROE FPT năm 2023", first)
    assert full["action"] == "execute" and full["frame"]["tickers"] == ["FPT"]


def test_result_set_reference_is_not_treated_as_whole_market(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "CFO của những công ty đó?", first)
    assert result["action"] == "execute", result
    assert set(result["frame"]["tickers"]) == set(row[0] for row in first["result"]["rows"])
    assert result["conversation"]["result_scope"]["count"] == 3


def test_latest_context_pins_returned_company_quarter(chat):
    first = turn(chat, "Doanh thu FPT mới nhất")
    result = turn(chat, "Còn quý trước?", first)
    assert result["action"] == "execute", result
    assert result["frame"]["period"]["year"] == 2025 and result["frame"]["period"]["quarter"] == 2


def test_two_users_and_parallel_queries_never_share_context(chat):
    a, b = turn(chat, "Doanh thu HPG năm 2024"), turn(chat, "ROA FPT năm 2023")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [(a, "Còn lợi nhuận?"), (b, "Còn ROE?")] * 3
        results = list(pool.map(lambda pair: turn(chat, pair[1], pair[0]), jobs))
    for result, (previous, _) in zip(results, jobs):
        assert result["action"] == "execute"
        assert result["frame"]["tickers"] == previous["frame"]["tickers"]
        assert result["frame"]["period"]["year"] == previous["frame"]["period"]["year"]


def test_ttl_eviction_and_unknown_ids_are_reported(synthetic):
    now = [0.0]
    store = ConversationStore(max_sessions=1, ttl_seconds=10, clock=lambda: now[0])
    chat = ConversationalAssistant(LocalAssistant(synthetic), store=store)
    first = turn(chat, "Doanh thu HPG năm 2024")
    now[0] = 11
    result = turn(chat, "Còn lợi nhuận?", first)
    assert result["conversation"]["reset"] and result["action"] == "clarify"
    assert result["conversation"]["id"] != first["conversation"]["id"]
    assert len(store._sessions) == 1


def test_busy_sessions_cannot_be_evicted():
    store = ConversationStore(max_sessions=1)
    with store.open() as (identifier, session, _):
        with pytest.raises(ConversationCapacityError):
            with store.open():
                pytest.fail("Busy context was evicted")
        assert identifier in store._sessions and session.users == 1


def test_deleted_session_does_not_recover_context(chat):
    first = turn(chat, "Doanh thu HPG năm 2024")
    chat.store.delete(first["conversation"]["id"])
    result = turn(chat, "Còn lợi nhuận?", first)
    assert result["conversation"]["reset"] and result["action"] == "clarify"


def test_http_api_lifecycle_and_validation(chat, monkeypatch):
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("conversation_api_test", Path(__file__).resolve().parents[2] / "app/server.py")
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    monkeypatch.setitem(web.STATE, "conversation", chat)
    client = TestClient(web.app)  # No lifespan: use the synthetic assistant above, not local data/keys.
    first = client.post("/api/ask", json={"question": "Doanh thu HPG năm 2024", "method": "rule_based"}).json()
    identifier = first["conversation"]["id"]
    second = client.post("/api/ask", json={"question": "Còn lợi nhuận?", "conversation_id": identifier}).json()
    assert second["frame"]["metrics"] == ["net_income"]
    assert client.delete(f"/api/conversations/{identifier}").status_code == 204
    assert client.post("/api/ask", json={"question": " "}).status_code == 422
    assert client.post("/api/ask", json={"question": "test", "conversation_id": "../bad"}).status_code == 422


def test_new_ranking_question_does_not_inherit_previous_company(chat):
    first = turn(chat, "Doanh thu HPG năm 2024")
    result = turn(chat, "Top 3 doanh nghiệp ROE cao nhất năm 2023", first)
    assert result["action"] == "execute" and result["frame"]["tickers"] == []
    assert result["frame"]["intent"] == "rank" and not result["conversation"]["used_context"]


def test_explicit_latest_overrides_inherited_year(chat):
    first = turn(chat, "Doanh thu HPG năm 2023")
    result = turn(chat, "Còn lợi nhuận mới nhất?", first)
    assert result["action"] == "execute" and result["frame"]["period"]["kind"] == "latest"


def test_unsupported_metric_does_not_silently_reuse_previous_one(chat):
    first = turn(chat, "Doanh thu HPG năm 2024")
    result = turn(chat, "Còn EPS?", first)
    assert result["action"] == "no_data" and not result["code"]


def test_new_condition_preserves_existing_conditions(chat):
    first = turn(chat, "Doanh nghiệp doanh thu trên 1000 tỷ năm 2024")
    result = turn(chat, "Thêm điều kiện lợi nhuận âm", first)
    assert result["action"] == "execute", result
    expression = result["frame"]["condition_expression"]
    assert expression["operator"] == "and" and len(expression["children"]) == 2


def test_comparison_signs_and_exclusions_survive_context(chat):
    first = turn(chat, "Doanh nghiệp doanh thu >= 1000 tỷ và LNST <= 0 năm 2024, loại trừ HPG")
    result = turn(chat, "Còn năm 2023?", first)
    assert result["action"] == "execute", result
    assert [child["op"] for child in result["frame"]["condition_expression"]["children"]] == [">=", "<="]
    assert result["frame"]["excluded_tickers"] == ["HPG"]


def test_changing_ranking_metric_with_filters_asks_for_clarity(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu trên 1000 tỷ và lợi nhuận âm năm 2024")
    result = turn(chat, "Còn lợi nhuận?", first)
    assert result["action"] == "clarify" and not result["code"]


def test_frozen_single_turn_benchmark_is_unchanged(chat):
    import json
    question_file = Path(__file__).resolve().parents[2] / "evaluation/questions/nlp_bench_v2/test.jsonl"
    for line in question_file.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)["question"]
        direct = chat.assistant.ask(question, "rule_based")
        result = turn(chat, question)
        assert result["action"] == direct["action"], question
        assert result.get("code") == direct.get("code"), question
        assert result.get("result") == direct.get("result"), question


def test_debt_is_not_mistaken_for_pronoun_after_multi_company_question(chat):
    first = turn(chat, "So sánh doanh thu HPG và HSG năm 2024")
    result = turn(chat, "Còn nợ?", first)
    assert result["action"] == "execute", result
    assert result["frame"]["metrics"] == ["total_liabilities"]
    assert set(result["frame"]["tickers"]) == {"HPG", "HSG"}


def test_complete_period_comparison_does_not_carry_old_filter(chat):
    first = turn(chat, "Doanh nghiệp doanh thu trên 1000 tỷ năm 2024, loại trừ FPT")
    result = turn(chat, "Doanh thu HPG năm 2024 so với năm 2023", first)
    assert result["action"] == "execute" and not result["conversation"]["used_context"]
    assert not result["frame"]["condition_expression"] and not result["frame"]["excluded_tickers"]


def test_pending_context_is_bounded(chat):
    from financial_assistant.nlp.conversation import Memory, resolve
    memory = Memory(pending="Doanh thu " + " " * 2000)
    result = resolve("HPG", memory, chat.assistant.catalog)
    assert result.message and result.pending is None and not result.used


def test_http_capacity_reports_retryable_429(chat, monkeypatch):
    from fastapi.testclient import TestClient
    spec = importlib.util.spec_from_file_location("conversation_capacity_api", Path(__file__).resolve().parents[2] / "app/server.py")
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    store = ConversationStore(max_sessions=1)
    monkeypatch.setitem(web.STATE, "conversation", ConversationalAssistant(chat.assistant, store=store))
    client = TestClient(web.app)
    with store.open():
        response = client.post("/api/ask", json={"question": "Doanh thu HPG năm 2024"})
    assert response.status_code == 429
