"""Company exclusions and trend/metric disambiguation must survive execution."""

from types import SimpleNamespace

import pandas as pd
import pytest

from financial_assistant.assistant.service import FinancialAssistant
from financial_assistant.execution import run_inline
from financial_assistant.nlp.codegen import generate
from financial_assistant.nlp.generator import TextToPandas, describe_frame
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import extract_metrics, parse
from financial_assistant.nlp.terms import fold


@pytest.fixture(scope="module")
def env(synthetic):
    frames = {key: synthetic[key].copy() for key in ("df", "dfy")}
    return frames, Catalog.from_frames(frames["df"], synthetic["companies"])


def answer(question, env):
    frames, catalog = env
    frame = parse(question, catalog)
    assert frame.action == "execute", frame.message
    executed = run_inline(generate(frame, catalog), frames)
    assert executed.ok, executed.error
    return frame, executed.value


@pytest.mark.parametrize("cue", [
    "loại trừ", "ngoại trừ", "trừ", "không tính", "không tính đến",
    "không bao gồm", "không gồm", "không lấy", "bỏ qua", "loại bỏ", "exclude", "except",
])
def test_excluded_ticker_is_not_a_lookup(cue, env):
    frame, result = answer(f"Top 3 doanh nghiệp doanh thu cao nhất năm 2024, {cue} HPG", env)
    assert frame.intent == "rank" and frame.k == 3
    assert frame.tickers == [] and frame.excluded_tickers == ["HPG"]
    annual = env[0]["dfy"]
    expected = annual[(annual.year == 2024) & (annual.ticker != "HPG")].sort_values(
        ["revenue", "ticker"], ascending=[False, True]).head(3)
    assert result.ticker.tolist() == expected.ticker.tolist()
    assert "loại trừ HPG" in describe_frame(frame)
    assert frame.to_dict()["excluded_tickers"] == ["HPG"]


@pytest.mark.parametrize("question", [
    "Loại trừ FPT, top 3 doanh nghiệp có doanh thu cao nhất quý 4/2024",
    "Top 3 công ty, loại trừ FPT, có doanh thu cao nhất quý 4/2024",
    "Top 3 công ty có doanh thu cao nhất quý 4/2024 (trừ FPT)",
    "Top 3 công ty có doanh thu cao nhất quý 4/2024 và loại trừ FPT",
    "top 3 cong ty doanh thu cao nhat quy 4/2024 loai tru fpt",
])
def test_exclusion_precedes_top_k_and_preserves_period(question, env):
    frame, result = answer(question, env)
    assert frame.intent == "rank" and frame.period.code == "2024Q4"
    df = env[0]["df"]
    q = df[(df.period == "2024Q4") & (df.ticker != "FPT")]
    expected = q.sort_values(["revenue", "ticker"], ascending=[False, True]).head(3)
    assert result.ticker.tolist() == expected.ticker.tolist() and len(result) == 3


@pytest.mark.parametrize("names,excluded", [
    ("HPG và FPT", ["HPG", "FPT"]),
    ("HPG, FPT", ["HPG", "FPT"]),
    ("HPG/FPT", ["HPG", "FPT"]),
    ("mã HPG và mã FPT", ["HPG", "FPT"]),
    ("Hòa Phát và Vinamilk", ["HPG", "VNM"]),
    ("CTCP Tập đoàn Hòa Phát và CTCP FPT", ["HPG", "FPT"]),
    ("HPG và HPG", ["HPG"]),
    ("HPG và loại trừ FPT", ["HPG", "FPT"]),
])
def test_lists_names_and_repeated_clauses(names, excluded, env):
    frame, result = answer(f"Top 3 doanh nghiệp doanh thu cao nhất năm 2024, loại trừ {names}", env)
    assert frame.tickers == [] and frame.excluded_tickers == excluded
    y = env[0]["dfy"]
    expected = y[(y.year == 2024) & ~y.ticker.isin(excluded)].sort_values(
        ["revenue", "ticker"], ascending=[False, True]).head(3)
    assert result.ticker.tolist() == expected.ticker.tolist()


def test_positive_and_negative_company_scopes_are_separate(env):
    frame, result = answer("Top 2 doanh thu cao nhất của HPG, HSG và NKG năm 2024, loại trừ HPG", env)
    assert frame.intent == "rank" and frame.tickers == ["HSG", "NKG"]
    assert set(result.ticker) == {"HSG", "NKG"}
    frame, result = answer("So sánh doanh thu HPG, HSG và NKG năm 2024, trừ HPG", env)
    assert frame.intent == "compare" and set(result.ticker) == {"HSG", "NKG"}


@pytest.mark.parametrize("question", [
    "Top 3 doanh nghiệp doanh thu cao nhất 2024, loại trừ ZZZ",
    "Top 3 doanh nghiệp doanh thu cao nhất 2024, loại trừ HPG và ZZZ",
    "Top 3 doanh nghiệp doanh thu cao nhất 2024, loại trừ",
    "Top 3 doanh nghiệp doanh thu cao nhất 2024, loại trừ HPG và",
    "Top 3 doanh nghiệp doanh thu cao nhất 2024, loại trừ ngành thép",
    "Doanh thu HPG năm 2024, loại trừ HPG",
    "So sánh doanh thu HPG và HSG năm 2024, loại trừ HPG",
])
def test_unresolved_or_conflicting_exclusions_never_execute(question, env):
    class NeverRun:
        def run(self, code):
            raise AssertionError("Unresolved exclusions must not execute")

    result = TextToPandas(env[0], env[1], NeverRun()).answer(question, "rule_based")
    assert result.action == "clarify" and result.message and not result.code


def test_exclusion_applies_before_count_and_industry_aggregation(env):
    frame, count = answer("Có bao nhiêu công ty trong bộ dữ liệu, loại trừ HPG", env)
    assert frame.intent == "company_count" and count == 5
    frame, count = answer("Có bao nhiêu công ty có doanh thu trên 1000 tỷ quý 4/2024, loại trừ FPT", env)
    df = env[0]["df"]
    q = df[(df.period == "2024Q4") & (df.ticker != "FPT")]
    assert count == q.loc[q.revenue > 1000, "ticker"].nunique()
    frame, value = answer("Doanh thu trung bình ngành thép năm 2024, không tính HPG", env)
    y = env[0]["dfy"]
    expected = y[(y.year == 2024) & (y.subindustry == "Thép") & (y.ticker != "HPG")].revenue.mean()
    assert value == pytest.approx(expected)


def test_compound_filter_keeps_exclusion_and_both_conditions(env):
    frame, result = answer("Doanh thu trên 1000 tỷ và lợi nhuận âm quý 4/2024 và loại trừ FPT", env)
    df = env[0]["df"]
    expected = df[(df.period == "2024Q4") & (df.revenue > 1000) & (df.net_income < 0) & (df.ticker != "FPT")]
    assert result.ticker.tolist() == expected.sort_values("ticker").ticker.tolist()
    assert frame.condition_expression.operator == "and" and frame.excluded_tickers == ["FPT"]


def test_exclusions_do_not_mutate_or_leak_between_queries(env):
    before = {key: value.copy(deep=True) for key, value in env[0].items()}
    answer("Top 3 doanh thu năm 2024, loại trừ FPT", env)
    _, result = answer("Doanh thu FPT năm 2024", env)
    assert result.ticker.tolist() == ["FPT"]
    for key in before:
        pd.testing.assert_frame_equal(env[0][key], before[key])


@pytest.mark.parametrize("phrase", [
    "Diễn biến lợi nhuận", "diễn biến lợi nhuận sau thuế", "Dien bien loi nhuan",
    "dien bien loi nhaun", "Xu hướng lợi nhuận", "Biến động lợi nhuận",
])
def test_profit_trend_returns_currency_values(phrase, env):
    frame, result = answer(f"{phrase} của HPG từ 2021 đến 2025", env)
    assert frame.intent == "trend" and frame.metrics == ["net_income"]
    expected = env[0]["df"].loc[lambda d: d.ticker == "HPG"].sort_values("period_index")
    pd.testing.assert_series_equal(result.net_income.reset_index(drop=True), expected.net_income.reset_index(drop=True))
    assert len(result) == 20 and "net_margin" not in result.columns


@pytest.mark.parametrize("phrase,metric", [
    ("Diễn biến biên lợi nhuận", "net_margin"),
    ("Diễn biến biên lợi nhuận ròng", "net_margin"),
    ("Diễn biến tỷ suất lợi nhuận", "net_margin"),
    ("Diễn biến LNST công ty mẹ", "net_income_parent"),
    ("Diễn biến ROE", "roe"),
    ("Biên lợi nhuận", "net_margin"),
])
def test_explicit_ratios_and_other_metrics_are_preserved(phrase, metric, env):
    frame, result = answer(f"{phrase} HPG từ 2021 đến 2025", env)
    assert frame.metrics == [metric] and metric in result.columns


def test_profit_and_margin_can_both_be_requested(env):
    frame, result = answer("Diễn biến lợi nhuận và biên lợi nhuận HPG từ 2021 đến 2025", env)
    assert frame.metrics == ["net_income", "net_margin"]
    assert {"net_income", "net_margin"}.issubset(result.columns)
    assert extract_metrics(fold("diễn biến lợi nhuận"))[0] == ["net_income"]


def test_yearly_profit_trend_and_trend_exclusion(env):
    frame, result = answer("Diễn biến lợi nhuận HPG từ 2021 đến 2025 theo năm", env)
    assert frame.granularity == "year" and result.year.tolist() == list(range(2021, 2026))
    assert "net_income" in result.columns and "net_margin" not in result.columns
    frame, result = answer("Diễn biến lợi nhuận HPG và HSG từ 2021 đến 2025, loại trừ HPG", env)
    assert frame.tickers == ["HSG"] and result.ticker.unique().tolist() == ["HSG"]
    assert frame.metrics == ["net_income"]


def test_risk_ranking_excludes_before_head(env, synthetic):
    fa = FinancialAssistant.__new__(FinancialAssistant)
    fa.df, fa.companies = env[0]["df"], synthetic["companies"]
    fa.risk = SimpleNamespace(ready=True, scores=pd.DataFrame({
        "ticker": ["HPG", "HSG", "NKG", "FPT"], "score": [0.9, 0.8, 0.7, 0.6],
        "split": ["inference"] * 4, "industry": ["test"] * 4,
    }))
    result = fa.risk_ranking(top=3, excluded_tickers=["HPG"])
    assert result.ticker.tolist() == ["HSG", "NKG", "FPT"]
    frame = parse("Top 3 công ty có rủi ro cao nhất, loại trừ HPG", env[1])
    assert frame.intent == "risk" and frame.k == 3 and frame.tickers == []


def test_exclusion_word_inside_a_company_name_is_not_an_operator(env):
    from dataclasses import replace

    frames, catalog = env
    catalog = replace(catalog, aliases={**catalog.aliases, "kim loai viet": "HPG"})
    frame, result = answer("Doanh thu Kim Loại Việt năm 2024", (frames, catalog))
    assert frame.tickers == ["HPG"] and frame.excluded_tickers == []
    assert result.ticker.tolist() == ["HPG"]


@pytest.mark.parametrize("ticker", ["VC2", "L14"])
def test_excluding_tickers_with_digits(ticker, synthetic):
    frames = {key: synthetic[key].copy() for key in ("df", "dfy")}
    for table in frames.values():
        table.loc[table.ticker == "FPT", "ticker"] = ticker
    companies = synthetic["companies"].copy()
    companies.loc[companies.ticker == "FPT", "ticker"] = ticker
    catalog = Catalog.from_frames(frames["df"], companies)
    frame, result = answer(f"Top 3 doanh thu năm 2024, loại trừ {ticker}", (frames, catalog))
    assert frame.excluded_tickers == [ticker] and frame.tickers == []
    assert ticker not in result.ticker.tolist() and len(result) == 3


@pytest.mark.parametrize("metric_phrase,metric,unit", [
    ("lợi nhuận", "net_income", "tỷ đồng"),
    ("biên lợi nhuận", "net_margin", "%"),
])
def test_annual_trend_service_includes_narrative_and_chart(metric_phrase, metric, unit, env):
    class InlineRunner:
        def run(self, code):
            return run_inline(code, env[0])

    fa = FinancialAssistant.__new__(FinancialAssistant)
    fa.config = {"nlp": {"default_method": "rule_based"}, "feature_version": "synthetic"}
    fa.catalog = env[1]
    fa.df, fa.dfy = env[0]["df"], env[0]["dfy"]
    fa.nlp = TextToPandas(env[0], env[1], InlineRunner())
    payload = fa.ask(f"Diễn biến {metric_phrase} HPG từ 2021 đến 2025 theo năm", "rule_based")
    assert payload["action"] == "execute"
    assert len(payload["result"]["rows"]) == 5
    assert "2021" in payload["explanation"] and "2025" in payload["explanation"]
    assert unit in payload["explanation"]
    assert payload["chart"]["type"] == "line" and payload["chart"]["x"] == "year"
    assert payload["chart"]["y"] == [metric] and payload["chart"]["unit"] == unit
