"""Regression tests: execute every predicate, including missing data and boundary cases."""

import numpy as np
import pandas as pd
import pytest

from financial_assistant.execution import run_inline
from financial_assistant.nlp.codegen import generate
from financial_assistant.nlp.frame import condition_leaves
from financial_assistant.nlp.generator import TextToPandas, describe_frame
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import parse


@pytest.fixture(scope="module")
def env(synthetic):
    frames = {key: synthetic[key].copy() for key in ("df", "dfy")}
    values = dict(zip(["HPG", "HSG", "NKG", "VNM", "MSN", "FPT"], [
        (1500, -10, -5, 200, 100), (1600, 10, -6, 300, 100),
        (1000, -20, 7, 50, 100), (2400, np.nan, 8, 70, 100),
        (1200, 0, 9, 90, 100), (np.nan, -5, 10, 500, 100),
    ]))
    columns = ["revenue", "net_income", "cfo", "total_liabilities", "equity"]
    for key, table in frames.items():
        for ticker, row in values.items():
            selection = (table.ticker == ticker) & (table.year == 2024)
            table.loc[selection, columns] = row
    # HPG meets both predicates only in Q4; HSG never has negative net income.
    frames["df"].loc[(frames["df"].ticker == "HPG") & (frames["df"].period == "2024Q3"), "net_income"] = 10
    return frames, Catalog.from_frames(frames["df"], synthetic["companies"])


def answer(question, env):
    frames, catalog = env
    frame = parse(question, catalog)
    assert frame.action == "execute", frame.message
    result = run_inline(generate(frame, catalog), frames)
    assert result.ok, result.error
    return frame, result.value


@pytest.mark.parametrize("clause", [
    "doanh thu trên 1000 tỷ và lợi nhuận âm",
    "lợi nhuận âm và doanh thu trên 1000 tỷ",
    "doanh thu > 1000 và lợi nhuận < 0",
    "doanh thu trên 1.000 tỷ đồng đồng thời LNST dưới 0",
    "doanh thu trên 1 nghìn tỷ nhưng lợi nhuận âm",
    "doanh thu trên 1000 tỷ, lợi nhuận âm",
    "doanh thu trên 1000 tỷ và lỗ",
    "doanh thu trên 1000 tỷ và âm lợi nhuận",
    "doanh thu trên 1000 tỷ và lợi nhuận bị lỗ",
])
def test_reported_query_retains_both_predicates(clause, env):
    frame, result = answer("Liệt kê công ty có " + clause + " quý 4/2024", env)
    assert frame.intent == "filter"
    assert {c.metric for c in condition_leaves(frame.condition_expression)} == {"revenue", "net_income"}
    assert result.ticker.tolist() == ["HPG"]
    assert ((result.revenue > 1000) & (result.net_income < 0)).all()
    assert {"revenue", "net_income"}.issubset(result.columns)


def test_three_predicates_are_applied_and_explained(env):
    frame, result = answer("Doanh thu trên 1000 tỷ và lợi nhuận âm và dòng tiền kinh doanh dương quý 4/2024", env)
    assert result.empty  # HPG passes the first two predicates but fails CFO > 0.
    assert len(condition_leaves(frame.condition_expression)) == 3
    description = describe_frame(frame)
    assert "VÀ" in description and "< 0" in description and "> 1000" in description
    data = frame.to_dict()["condition_expression"]
    assert data["operator"] == "and" and len(data["children"]) == 3


@pytest.mark.parametrize("question", [
    "Có bao nhiêu công ty doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024",
    "Đếm doanh nghiệp doanh thu trên 1000 tỷ và lợi nhuận âm năm 2024",
])
def test_count_obeys_every_predicate_in_quarter_and_year(question, env):
    frame, count = answer(question, env)
    assert frame.intent == "count" and count == 1


def test_annual_filter_uses_annual_frame(env):
    frame, result = answer("Doanh thu trên 1000 tỷ và lợi nhuận âm năm 2024", env)
    assert result.ticker.tolist() == ["HPG"]
    assert "dfy[" in generate(frame, env[1]) and "year" in result.columns


@pytest.mark.parametrize("clause,expected", [
    ("doanh thu >= 1000 và lợi nhuận <= 0", ["HPG", "MSN", "NKG"]),
    ("doanh thu ít nhất 1000 tỷ và lợi nhuận không quá 0", ["HPG", "MSN", "NKG"]),
    ("doanh thu không dưới 1000 tỷ và lợi nhuận nhỏ hơn hoặc bằng 0", ["HPG", "MSN", "NKG"]),
    ("doanh thu trên 1000 tỷ và lợi nhuận bằng 0", ["MSN"]),
    ("doanh thu trên 1,2 nghìn tỷ và lợi nhuận âm", ["HPG"]),
    ("doanh thu > 1000 và < 1600", ["HPG", "MSN"]),
    ("doanh thu > 1000 và doanh thu < 1600", ["HPG", "MSN"]),
])
def test_boundaries_units_and_repeated_metric(clause, expected, env):
    frame, result = answer(clause + " quý 4/2024", env)
    assert frame.intent == "filter"
    assert result.ticker.tolist() == expected


@pytest.mark.parametrize("clause,expected", [
    ("doanh thu trên 2000 tỷ hoặc lợi nhuận âm", ["FPT", "HPG", "NKG", "VNM"]),
    ("doanh thu trên 2000 tỷ hoặc lợi nhuận âm và dòng tiền kinh doanh dương", ["FPT", "NKG", "VNM"]),
    ("(doanh thu trên 2000 tỷ hoặc lợi nhuận âm) và dòng tiền kinh doanh dương", ["FPT", "NKG", "VNM"]),
    ("doanh thu trên 1000 tỷ và (lợi nhuận âm hoặc dòng tiền kinh doanh dương)", ["HPG", "MSN", "VNM"]),
    ("(doanh thu trên 1000 tỷ và lợi nhuận âm) hoặc (doanh thu dưới 1500 tỷ và lợi nhuận bằng 0)", ["HPG", "MSN"]),
    ("doanh thu trên 2000 tỷ hoặc lợi nhuận âm và dòng tiền kinh doanh âm", ["HPG", "VNM"]),
    ("(doanh thu trên 2000 tỷ hoặc lợi nhuận âm) và dòng tiền kinh doanh âm", ["HPG"]),
])
def test_boolean_semantics_and_parentheses(clause, expected, env):
    frame, result = answer(clause + " quý 4/2024", env)
    assert result.ticker.tolist() == expected


def test_missing_numbers_never_satisfy_their_predicate(env):
    # Nullable pandas columns must behave the same as float columns with NaN.
    frames, catalog = env
    frames = {key: table.copy() for key, table in frames.items()}
    for table in frames.values():
        for column in ("revenue", "net_income"):
            table[column] = table[column].astype("Float64")
    _, result = answer("Doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024", (frames, catalog))
    assert result.ticker.tolist() == ["HPG"]


def test_industry_and_ticker_scope_are_kept(env):
    _, result = answer("Ngành thép có doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024", env)
    assert result.ticker.tolist() == ["HPG"]
    _, result = answer("HPG và HSG có doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024", env)
    assert result.ticker.tolist() == ["HPG"]
    _, result = answer("HSG có doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024", env)
    assert result.empty


def test_rank_filters_before_taking_top_k(env):
    frame, result = answer("Top 2 công ty doanh thu cao nhất và lợi nhuận âm quý 4/2024", env)
    assert frame.intent == "rank"
    # VNM has the highest revenue but unknown profit; HSG is profitable.
    assert result.ticker.tolist() == ["HPG", "NKG"]


def test_metric_against_metric_and_another_condition(env):
    frame, result = answer("Nợ phải trả lớn hơn vốn chủ sở hữu và lợi nhuận âm quý 4/2024", env)
    assert result.ticker.tolist() == ["FPT", "HPG"]
    assert frame.condition.other == "equity"


def test_compound_streak_requires_all_conditions_in_every_quarter(env):
    frame, result = answer("Doanh thu trên 1000 tỷ và lợi nhuận âm 2 quý liên tiếp đến quý 4/2024", env)
    assert frame.intent == "streak" and result.empty


def test_positive_profit_idiom_with_another_condition(env):
    _, result = answer("Doanh thu trên 1000 tỷ và có lãi quý 4/2024", env)
    assert result.ticker.tolist() == ["HSG"]


@pytest.mark.parametrize("clause", [
    "doanh thu trên 1000 tỷ và lợi nhuận ổn định",
    "lợi nhuận ổn định và doanh thu trên 1000 tỷ",
    "doanh thu trên 1000 tỷ và tăng trưởng ổn định",
    "doanh thu trên 1000 tỷ và lợi nhuận",
    "doanh thu trên 1000 tỷ và không có lợi nhuận âm",
    "doanh thu trên 1000 tỷ và",
    "doanh thu trên 1000 tỷ và (lợi nhuận âm",
    "doanh thu trên 1000 tỷ hoặc và lợi nhuận âm",
    "doanh thu của công ty trên 1000 tỷ và lợi nhuận của công ty âm",
    "lợi nhuận không âm và doanh thu ổn định",
    "HPG doanh thu từ 1000 đến 2000 và lợi nhuận từ -10 đến 0",
    "Doanh thu của HPG trên 1000 tỷ",
])
def test_partial_or_ambiguous_conditions_are_never_executed(clause, env):
    class NoExecution:
        def run(self, code):
            raise AssertionError("An incomplete filter must not execute")

    nlp = TextToPandas(env[0], env[1], NoExecution())
    result = nlp.answer(clause + " quý 4/2024", "rule_based")
    assert result.action == "clarify", result.frame
    assert result.code == "" and result.message


@pytest.mark.parametrize("question", [
    "Doanh thu trên 1000 tỷ và lợi nhuận âm từ 2021 đến 2025",
    "Trung bình doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024",
])
def test_unsupported_scope_is_clarified_instead_of_silently_changed(question, env):
    assert parse(question, env[1]).action == "clarify"


def test_multiple_requested_columns_are_not_conditions(env):
    frame, result = answer("Doanh thu và lợi nhuận HPG quý 4/2024", env)
    assert frame.intent == "lookup" and frame.condition_expression is None
    assert result.ticker.tolist() == ["HPG"]


def test_predicates_respect_the_ablation_lexicon(env):
    from financial_assistant.nlp.ablation import lexicon_variant

    assert parse("LNST âm quý 4/2024", env[1]).condition.metric == "net_income"
    with lexicon_variant("no_synonyms"):
        assert parse("LNST âm quý 4/2024", env[1]).condition_expression is None


@pytest.mark.parametrize("threshold", ["2000", "2024", "20240"])
def test_amounts_are_not_interpreted_as_years(threshold, env):
    frame, result = answer(f"Doanh thu > {threshold} và lợi nhuận âm quý 4/2024", env)
    assert frame.period.code == "2024Q4" and result.empty
    assert condition_leaves(frame.condition_expression)[0].value == float(threshold)
