"""Parser behaviours added after the hand-written stress sets (brand aliases, word order, annual metrics)."""

import pytest

from financial_assistant.assistant.service import FinancialAssistant
from financial_assistant.execution import run_inline
from financial_assistant.nlp.codegen import generate
from financial_assistant.nlp.schema_linking.catalog import VI_SYLLABLE, Catalog, brand_tokens
from financial_assistant.nlp.semantic_parser import parse


@pytest.fixture(scope="module")
def env(synthetic):
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    return frames, Catalog.from_frames(synthetic["df"], synthetic["companies"])


def run(question, env):
    frames, catalog = env
    frame = parse(question, catalog)
    assert frame.action == "execute", frame.message
    res = run_inline(generate(frame, catalog), frames)
    assert res.ok, res.error
    return frame, res.value


def test_brand_words_are_not_vietnamese_syllables():
    assert VI_SYLLABLE.match("nguyen") and VI_SYLLABLE.match("truong") and VI_SYLLABLE.match("phuong")
    assert not VI_SYLLABLE.match("vinamilk") and not VI_SYLLABLE.match("coteccons")
    assert brand_tokens("Xây dựng Coteccons") == {"coteccons"}
    assert brand_tokens("Công ty Cổ phần Phát triển") == set()


def test_one_word_brand_alias(env):
    frame, value = run("cho mình xin tổng tài sản của Vinamilk cuối năm 2024", env)
    assert frame.tickers == ["VNM"] and frame.intent == "lookup" and frame.period.kind == "year"
    assert value.ticker.tolist() == ["VNM"]


def test_negative_word_before_metric(env):
    frame = parse("Những mã nào âm vốn chủ sở hữu quý 4/2025?", env[1])
    assert frame.intent == "filter"
    assert (frame.condition.metric, frame.condition.op, frame.condition.value) == ("equity", "<", 0.0)


@pytest.mark.parametrize("question,n", [
    ("Doanh nghiệp nào lỗ liên tiếp 4 quý tính đến quý 4/2025?", 4),
    ("công ty nào lỗ 3 quý liên tiếp", 3),
    ("dòng tiền kinh doanh âm liên tục trong hai quý", 2),
])
def test_consecutive_count_in_either_order(env, question, n):
    frame = parse(question, env[1])
    assert frame.intent == "streak" and frame.n_consecutive == n


def test_number_word_ten_and_heaviest_loss(env):
    frame, value = run("Mười công ty có tổng tài sản lớn nhất quý 4/2024", env)
    assert frame.k == 10 and len(value) == 6                  # only 6 firms in the synthetic set
    frame, value = run("3 công ty lỗ nặng nhất quý 4/2024", env)
    assert frame.intent == "rank" and frame.order == "asc" and frame.condition is None
    assert value.net_income.is_monotonic_increasing and len(value) == 3


def test_metric_against_metric_condition(env, synthetic):
    frame, value = run("Có bao nhiêu công ty có nợ phải trả lớn hơn vốn chủ sở hữu quý 4/2024?", env)
    assert frame.condition.other == "equity" and frame.intent == "count"
    df = synthetic["df"]
    q = df[df.period == "2024Q4"]
    assert value == q.loc[q.total_liabilities > q.equity, "ticker"].nunique()


def test_average_wins_over_list_words(env):
    frame = parse("Doanh thu bình quân của các doanh nghiệp ngành công nghệ quý 4/2024", env[1])
    assert frame.intent == "industry_agg" and frame.agg == "mean"


def test_yearly_trend_uses_annual_table(env):
    frame, value = run("lợi nhuận hpg từ 2021 tới 2025 theo năm", env)
    assert frame.granularity == "year"
    assert value.year.tolist() == [2021, 2022, 2023, 2024, 2025]


def test_audit_adjustment_is_annual_and_signed(env, synthetic):
    frame, value = run("5 doanh nghiệp có lợi nhuận sau kiểm toán giảm nhiều nhất năm 2024", env)
    assert frame.metrics == ["audit_adjustment_pct"] and frame.order == "asc"
    assert value.audit_adjustment_pct.is_monotonic_increasing
    frame = parse("Năm 2024 có bao nhiêu doanh nghiệp bị điều chỉnh giảm lợi nhuận sau kiểm toán quá 20%?", env[1])
    assert (frame.condition.metric, frame.condition.op, frame.condition.value) == ("audit_adjustment_pct", "<", -20.0)
    frame = parse("chênh lệch lợi nhuận sau kiểm toán của HPG quý 3/2024", env[1])
    assert frame.period.kind == "year" and frame.period.year == 2024 and frame.assumptions


def coverage_assistant(synthetic):
    fa = FinancialAssistant.__new__(FinancialAssistant)      # only the frames are needed
    dfy = synthetic["dfy"].copy()
    dfy.loc[dfy.quarters_reported < 4, ["revenue", "net_income"]] = float("nan")   # step-03 rule: no partial sums
    fa.df, fa.dfy = synthetic["df"], dfy
    return fa


def test_annual_coverage_note(synthetic):
    fa = coverage_assistant(synthetic)
    frame = {"tickers": [], "metrics": ["revenue"], "period": {"kind": "year", "year": 2025}}
    note = fa._annual_coverage_note(frame)
    assert note and "5/6" in note                            # FPT lacks 2025Q4 in the synthetic data
    assert fa._annual_coverage_note({**frame, "period": {"kind": "year", "year": 2024}}) is None
    audit = fa._annual_coverage_note({**frame, "metrics": ["audit_adjustment_pct"]})
    assert "kiểm toán" in audit and "đủ 4 báo cáo quý" in audit
    assert fa._annual_coverage_note({**frame, "tickers": ["HPG"]}) is None


@pytest.mark.parametrize("question", ["Top 5 doanh nghiệp có biên lợi nhuận gộp cao nhất 2024",
                                      "lãi gộp của HPG năm 2024", "EPS của FPT năm 2024", "EBITDA VNM 2023"])
def test_unavailable_metric_is_no_data_not_a_substitute(question, env):
    frame = parse(question, env[1])
    assert frame.action == "no_data" and "chưa có chỉ tiêu" in frame.message


def test_capital_contribution_is_not_gross_profit(env):
    frame = parse("Vốn góp của chủ sở hữu HPG năm 2024", env[1])
    assert "chưa có chỉ tiêu" not in (frame.message or "")


@pytest.mark.parametrize("question,agg,k", [("Top 3 ngành có ROE cao nhất năm 2024", "median", 3),
                                            ("Ngành nào có biên lợi nhuận ròng trung bình cao nhất năm 2024", "mean", 1)])
def test_industry_ranking_ranks_industries_not_firms(question, agg, k, env):
    frames, catalog = env
    frame = parse(question, catalog)
    assert frame.action == "execute" and frame.intent == "industry_rank" and frame.agg == agg and frame.k == k
    res = run_inline(generate(frame, catalog), frames)
    assert res.ok, res.error
    assert list(res.value.columns) == ["industry", frame.metrics[0], "companies"]
    assert (res.value["companies"] >= 5).all() and len(res.value) <= k


def test_firm_ranking_inside_one_industry_stays_a_firm_ranking(env):
    frame = parse("Top 5 doanh nghiệp ngành thép có ROE cao nhất năm 2024", env[1])
    assert frame.intent == "rank"
