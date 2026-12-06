"""Boundary regressions: equality must survive parsing and real Pandas execution."""

import pandas as pd
import pytest

from financial_assistant.execution import run_inline
from financial_assistant.nlp.codegen import generate
from financial_assistant.nlp.frame import condition_leaves
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.nlp.semantic_parser import parse


@pytest.fixture(scope="module")
def env(synthetic):
    frames = {key: synthetic[key].copy() for key in ("df", "dfy")}
    income = {"HPG": -1, "HSG": 0, "NKG": 1, "VNM": float("nan"), "MSN": 0, "FPT": -2}
    liabilities = {"HPG": 99, "HSG": 100, "NKG": 101, "VNM": float("nan"), "MSN": 100, "FPT": 90}
    for table in frames.values():
        selection = table.year.eq(2024)
        table.loc[selection, "net_income"] = table.loc[selection, "ticker"].map(income)
        table.loc[selection, "total_liabilities"] = table.loc[selection, "ticker"].map(liabilities)
        table.loc[selection, "equity"] = 100.0
    return frames, Catalog.from_frames(frames["df"], synthetic["companies"])


def execute(question, env, method="rule_based"):
    class InlineRunner:
        def run(self, code):
            return run_inline(code, env[0])

    answer = TextToPandas(env[0], env[1], InlineRunner()).answer(question, method)
    assert answer.action == "execute", (answer.message, answer.error)
    return answer


@pytest.mark.parametrize("question_op,expected_op,expected", [
    (">=", ">=", ["HSG", "MSN", "NKG"]),
    ("<=", "<=", ["FPT", "HPG", "HSG", "MSN"]),
    (">", ">", ["NKG"]),
    ("<", "<", ["FPT", "HPG"]),
    ("=", "==", ["HSG", "MSN"]),
    ("≥", ">=", ["HSG", "MSN", "NKG"]),
    ("≤", "<=", ["FPT", "HPG", "HSG", "MSN"]),
    ("> =", ">=", ["HSG", "MSN", "NKG"]),
    ("< =", "<=", ["FPT", "HPG", "HSG", "MSN"]),
    ("lớn hơn hoặc bằng", ">=", ["HSG", "MSN", "NKG"]),
    ("nhỏ hơn hoặc bằng", "<=", ["FPT", "HPG", "HSG", "MSN"]),
    ("cao hơn hoặc bằng", ">=", ["HSG", "MSN", "NKG"]),
    ("thấp hơn hoặc bằng", "<=", ["FPT", "HPG", "HSG", "MSN"]),
    ("không nhỏ hơn", ">=", ["HSG", "MSN", "NKG"]),
    ("không lớn hơn", "<=", ["FPT", "HPG", "HSG", "MSN"]),
])
def test_zero_boundary_is_preserved(question_op, expected_op, expected, env):
    answer = execute(f"LNST {question_op} 0 quý 4/2024", env)
    assert answer.frame["condition_expression"]["op"] == expected_op
    assert answer.frame["condition"]["op"] == expected_op
    assert answer.value.ticker.tolist() == expected
    assert "VNM" not in answer.value.ticker.tolist()  # missing income is never zero
    if "=" in expected_op:
        assert {"HSG", "MSN"}.issubset(answer.value.ticker)
    assert f" {expected_op} 0" in answer.code and f" {expected_op} 0" in answer.understood


@pytest.mark.parametrize("operator,expected", [(">=", 3), ("<=", 4)])
@pytest.mark.parametrize("period", ["quý 4/2024", "năm 2024"])
def test_count_includes_exactly_zero_in_quarter_and_year(operator, expected, period, env):
    answer = execute(f"Có bao nhiêu doanh nghiệp có LNST {operator} 0 {period}", env)
    assert answer.value == expected


def test_hybrid_uses_the_same_inclusive_rule(env):
    answer = execute("LNST >= 0 quý 4/2024", env, "hybrid")
    assert answer.source == "rule" and set(answer.value.ticker) == {"HSG", "MSN", "NKG"}


@pytest.mark.parametrize("operator,expected", [(">=", ["HSG", "MSN", "NKG"]),
                                             ("<=", ["FPT", "HPG", "HSG", "MSN"])])
def test_metric_to_metric_equality_is_included(operator, expected, env):
    answer = execute(f"Nợ phải trả {operator} vốn chủ sở hữu quý 4/2024", env)
    assert answer.frame["condition_expression"]["other"] == "equity"
    assert answer.value.ticker.tolist() == expected


@pytest.mark.parametrize("operator", ["≥", "> ="])
def test_math_symbol_is_normalized_before_year_detection(operator, env):
    frame = parse(f"Doanh thu {operator} 2024 tỷ và LNST <= 0 quý 4/2024", env[1])
    assert frame.action == "execute", frame.message
    assert frame.period.code == "2024Q4"
    leaves = condition_leaves(frame.condition_expression)
    assert [(c.metric, c.op, c.value) for c in leaves] == [("revenue", ">=", 2024), ("net_income", "<=", 0)]


def test_nullable_numbers_keep_equality_and_exclude_missing(env):
    frames = {key: table.copy() for key, table in env[0].items()}
    for table in frames.values():
        table["net_income"] = table.net_income.astype("Float64")
    answer = execute("LNST <= 0 quý 4/2024", (frames, env[1]))
    assert answer.value.ticker.tolist() == ["FPT", "HPG", "HSG", "MSN"]


def test_signed_change_preserves_equality_when_comparator_is_reversed(env):
    frames = {key: table.copy() for key, table in env[0].items()}
    y = frames["dfy"]
    changes = {"HPG": -20, "HSG": -21, "NKG": -19, "VNM": float("nan"), "MSN": 0, "FPT": 20}
    selected = y.year.eq(2024)
    y.loc[selected, "audit_adjustment_pct"] = y.loc[selected, "ticker"].map(changes)
    answer = execute("Lợi nhuận sau kiểm toán giảm ít nhất 20% năm 2024", (frames, env[1]))
    condition = answer.frame["condition_expression"]
    assert condition["op"] == "<=" and condition["value"] == -20
    assert answer.value.ticker.tolist() == ["HPG", "HSG"]
