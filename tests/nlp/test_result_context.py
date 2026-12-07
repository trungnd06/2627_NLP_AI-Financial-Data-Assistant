"""Result references must stay within the actual prior result, not the market."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from test_conversation import LocalAssistant, turn
from financial_assistant.assistant.conversation import ConversationalAssistant
from financial_assistant.nlp.result_context import capture_result, ResultContext, resolve_reference


@pytest.fixture
def chat(synthetic):
    return ConversationalAssistant(LocalAssistant(synthetic))


def tickers(result):
    table = result.get("result") or {}
    if table.get("kind") != "table" or "ticker" not in table.get("columns", []):
        return []
    index = table["columns"].index("ticker")
    return [row[index] for row in table["rows"]]


@pytest.mark.parametrize("question", [
    "Trong số đó, công ty nào có lợi nhuận âm?", "Những công ty trên có lợi nhuận âm không?",
    "Lọc những doanh nghiệp đó có lợi nhuận âm", "trong so do cong ty nao lo",
])
def test_filter_is_exact_intersection_with_original_result(chat, synthetic, question):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    original = tickers(first)
    result = turn(chat, question, first)
    assert result["action"] == "execute", result
    expected = synthetic["dfy"].loc[lambda d: d.year.eq(2024) & d.ticker.isin(original) & d.net_income.lt(0)]
    assert set(tickers(result)) == set(expected.ticker)
    assert set(result["frame"]["tickers"]) == set(original)
    assert result["conversation"]["result_scope"]["source_turn"] == 1


def test_followup_does_not_repeat_old_top_k_or_filter(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu trên 1000 tỷ năm 2024, loại trừ HPG")
    result = turn(chat, "So sánh dòng tiền kinh doanh của những công ty này năm 2023", first)
    assert result["action"] == "execute", result
    assert set(result["frame"]["tickers"]) == set(tickers(first))
    assert result["frame"]["intent"] == "compare" and result["frame"]["k"] is None
    assert result["frame"]["condition_expression"] is None
    assert result["frame"]["metrics"] == ["cfo"] and result["frame"]["period"]["year"] == 2023


@pytest.mark.parametrize("phrase,positions", [
    ("công ty đầu tiên", [0]), ("doanh nghiệp thứ hai", [1]), ("mã thứ 3", [2]),
    ("công ty cuối cùng", [-1]), ("hai công ty đầu tiên", [0, 1]), ("2 doanh nghiệp cuối cùng", [-2, -1]),
    ("công ty đầu tiên và công ty thứ 3", [0, 2]),
])
def test_original_result_order_is_used_for_positions(chat, phrase, positions):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    expected = [tickers(first)[position] for position in positions]
    result = turn(chat, f"ROE của {phrase} là bao nhiêu?", first)
    assert result["action"] == "execute", result
    assert set(tickers(result)) == set(expected)
    assert result["conversation"]["result_scope"]["tickers"] == expected


def test_new_ranking_is_within_previous_result(chat, synthetic):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong số đó, công ty nào có ROE cao nhất?", first)
    assert result["action"] == "execute" and result["frame"]["intent"] == "rank", result
    expected = synthetic["dfy"].loc[lambda d: d.year.eq(2024) & d.ticker.isin(tickers(first))]
    assert tickers(result) == expected.sort_values(["roe", "ticker"], ascending=[False, True]).head(1).ticker.tolist()


def test_new_condition_count_uses_only_selected_companies(chat, synthetic):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong số đó có bao nhiêu công ty lợi nhuận âm?", first)
    assert result["action"] == "execute" and result["frame"]["intent"] == "count", result
    expected = synthetic["dfy"].loc[lambda d: d.year.eq(2024) & d.ticker.isin(tickers(first)) & d.net_income.lt(0)]
    assert result["result"]["value"] == expected.ticker.nunique()
    next_result = turn(chat, "CFO của những công ty đó", result)
    assert next_result["action"] == "clarify" and not next_result["code"]


def test_empty_table_is_not_replaced_by_whole_market(chat):
    first = turn(chat, "Doanh nghiệp doanh thu trên 999999999 tỷ năm 2024")
    result = turn(chat, "CFO của những công ty đó", first)
    assert result["action"] == "clarify" and "rỗng" in result["message"] and not result["code"]


def test_empty_followup_replaces_old_scope(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    empty = turn(chat, "Trong số đó, công ty nào doanh thu trên 999999999 tỷ?", first)
    assert empty["action"] == "execute" and not tickers(empty)
    result = turn(chat, "ROE của những công ty trên", empty)
    assert result["action"] == "clarify" and "rỗng" in result["message"]


@pytest.mark.parametrize("phrase", ["công ty thứ 0", "công ty thứ 4", "hai công ty này"])
def test_out_of_bounds_or_unspecified_subset_is_clarified(chat, phrase):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "ROE của " + phrase, first)
    assert result["action"] == "clarify" and not result["code"]


def test_explicit_company_outside_group_cannot_expand_scope(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    assert "HPG" not in tickers(first)
    result = turn(chat, "Trong số đó so sánh ROE của HPG và FPT", first)
    assert result["action"] == "clarify" and "ngoài" in result["message"]


def test_exclusions_remove_companies_without_becoming_the_scope(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    removed = tickers(first)[0]
    result = turn(chat, f"So sánh ROE của những công ty đó, loại trừ {removed}", first)
    assert result["action"] == "execute", result
    assert set(tickers(result)) == set(tickers(first)) - {removed}


def test_social_turn_preserves_table_and_source_turn(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    thanks = turn(chat, "cảm ơn", first)
    result = turn(chat, "ROE của công ty đầu tiên", thanks)
    assert tickers(result) == [tickers(first)[0]]
    assert result["conversation"]["result_scope"]["source_turn"] == 1


def test_result_references_do_not_call_llm(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")

    class FailLLM:
        def complete_json(self, *_):
            pytest.fail("A validated result reference must not let an LLM expand scope")

    chat.assistant.engine.llm = FailLLM()
    result = chat.ask("ROE của công ty đầu tiên", "llm_full", conversation_id=first["conversation"]["id"])
    assert result["action"] == "execute" and tickers(result) == [tickers(first)[0]]


def test_reset_and_other_session_have_no_access_to_result(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    stranger = turn(chat, "ROE của công ty đầu tiên")
    assert stranger["action"] == "clarify"
    chat.store.delete(first["conversation"]["id"])
    result = turn(chat, "ROE của công ty đầu tiên", first)
    assert result["action"] == "clarify" and result["conversation"]["reset"]


def test_payload_capture_keeps_only_identities_and_periods(chat):
    payload = {"result": {"kind": "table", "columns": ["ticker", "year", "revenue", "secret"],
                           "rows": [["HPG", 2024, 123456, "not retained"], ["HSG", 2024, 55, "not retained"]]}}
    context = capture_result(payload, chat.assistant.catalog, turn=4)
    assert context.tickers == ("HPG", "HSG") and context.company_periods == (("HPG", "2024"), ("HSG", "2024"))
    assert "rows" not in asdict(context) and "123456" not in repr(context) and "not retained" not in repr(context)


@pytest.mark.parametrize("truncated,reason", [(True, "truncated"), (False, "too_large")])
def test_incomplete_or_large_groups_are_not_silently_cut(truncated, reason):
    codes = [f"T{n:02d}" for n in range(101)]
    catalog = SimpleNamespace(tickers=set(codes))
    payload = {"result": {"kind": "table", "columns": ["ticker", "year"],
                           "rows": [[code, 2024] for code in codes], "truncated": truncated}}
    context = capture_result(payload, catalog)
    assert context.reason == reason and not context.tickers and not context.company_periods


def test_mixed_periods_require_time_but_single_company_can_pin_actual_period(chat):
    context = capture_result({"result": {"kind": "table", "columns": ["ticker", "period", "revenue"],
        "rows": [["HPG", "2025Q4", 1], ["FPT", "2025Q3", 2]]}}, chat.assistant.catalog)
    group = resolve_reference("So sánh ROE của những công ty đó", context, chat.assistant.catalog)
    assert group.message and "kỳ" in group.message
    first = resolve_reference("ROE của công ty đầu tiên", context, chat.assistant.catalog)
    assert not first.message and "quý 4/2025" in first.question
    explicit = resolve_reference("So sánh ROE những công ty đó năm 2024", context, chat.assistant.catalog)
    assert not explicit.message


def test_explicit_new_question_replaces_previous_result_group(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    unrelated = turn(chat, "ROE HPG năm 2023", first)
    result = turn(chat, "CFO của những công ty đó", unrelated)
    assert tickers(result) == ["HPG"] and result["frame"]["period"]["year"] == 2023


@pytest.mark.parametrize("question", [
    "Tổng doanh thu của những công ty đó", "Trung bình ROE trong số đó", "Trong số đó có bao nhiêu công ty?",
])
def test_unsupported_group_aggregates_do_not_return_an_unrelated_table(chat, question):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, question, first)
    assert result["action"] == "clarify" and not result["code"]


def test_total_assets_metric_is_not_mistaken_for_group_sum(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "So sánh tổng tài sản của những công ty đó", first)
    assert result["action"] == "execute" and result["frame"]["metrics"] == ["total_assets"], result


def test_negation_is_not_removed_as_a_question_tag(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong số đó công ty nào lợi nhuận không âm?", first)
    # Parser may clarify unsupported phrasing, but must never silently filter losses.
    if result["action"] == "execute":
        assert result["frame"]["condition"]["op"] in (">=", ">")
    else:
        assert result["action"] == "clarify"


def test_word_number_top_k_is_preserved_inside_group(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong số đó hai công ty ROE cao nhất", first)
    assert result["action"] == "execute" and result["frame"]["k"] == 2, result
    assert len(tickers(result)) == 2


def test_short_in_those_reference(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong đó công ty nào lợi nhuận âm?", first)
    assert result["action"] == "execute", result
    assert set(result["frame"]["tickers"]) == set(tickers(first))


def test_inclusive_threshold_is_not_mistaken_for_top_one(chat, synthetic):
    first = turn(chat, "Top 5 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Trong số đó công ty nào lợi nhuận ít nhất 0?", first)
    assert result["action"] == "execute" and result["frame"]["intent"] == "filter", result
    expected = synthetic["dfy"].loc[lambda d: d.year.eq(2024) & d.ticker.isin(tickers(first)) & d.net_income.ge(0)]
    assert set(tickers(result)) == set(expected.ticker)


def test_risk_period_cannot_be_silently_ignored(chat):
    first = turn(chat, "Top 3 doanh nghiệp doanh thu cao nhất năm 2024")
    result = turn(chat, "Rủi ro công ty đầu tiên năm 2023", first)
    assert result["action"] == "clarify" and not result["code"]


def test_exactly_one_hundred_companies_can_be_captured():
    codes = [f"T{n:02d}" for n in range(100)]
    context = capture_result({"result": {"kind": "table", "columns": ["ticker", "year"],
        "rows": [[code, 2024] for code in codes]}}, SimpleNamespace(tickers=set(codes)))
    assert context.reason is None and len(context.tickers) == 100 and len(context.company_periods) == 100
