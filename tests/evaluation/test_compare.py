"""Paired method comparison: McNemar, Holm, Wilson, error taxonomy, oracle."""

import math

import pandas as pd
import pytest

from financial_assistant.evaluation.compare import (accuracy_table, classify_error, cost_table, holm,
                                                    mcnemar_exact, oracle_table, pairwise_table, wilson)


def test_wilson_matches_reference():
    lo, hi = wilson(27, 38)                     # reference values (Wilson score interval)
    assert lo == pytest.approx(0.5529, abs=1e-3) and hi == pytest.approx(0.8302, abs=1e-3)
    assert wilson(10, 10)[1] == pytest.approx(1.0) and math.isnan(wilson(0, 0)[0])


def test_mcnemar_uses_only_discordant_pairs():
    a = pd.Series([True] * 10 + [False] * 2 + [True] * 8)
    b = pd.Series([False] * 10 + [True] * 2 + [True] * 8)
    res = mcnemar_exact(a, b)
    assert (res["only_a"], res["only_b"], res["n"]) == (10, 2, 20)
    assert res["p_value"] == pytest.approx(0.0386, abs=1e-3)     # 2 * P(X <= 2 | n=12, p=.5)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_holm_is_monotone_and_capped():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.7]) == [1.0, 1.0]


def row(**kw):
    base = dict(correct=False, expected_action="execute", predicted_action="execute", error=None, reason="")
    return pd.Series({**base, **kw})


@pytest.mark.parametrize("kw,label", [
    (dict(correct=True), "correct"),
    (dict(predicted_action="clarify"), "over_refusal"),
    (dict(expected_action="no_data"), "unsupported_answer"),
    (dict(expected_action="no_data", predicted_action="clarify"), "wrong_refusal_type"),
    (dict(predicted_action="error", error="KeyError: 'roe2'"), "runtime_error"),
    (dict(predicted_action="error", error="Gemini đã hết hạn mức"), "llm_unavailable"),
    (dict(reason="row count 3 != 5"), "wrong_rows"),
    (dict(reason="values of roe mismatch"), "wrong_values"),
    (dict(reason="scalar 1.0 != 2.0"), "wrong_scalar"),
])
def test_error_taxonomy(kw, label):
    assert classify_error(row(**kw)) == label


def scored():
    rows = []
    for i in range(6):
        for method, ok in (("rule_based", i < 4), ("llm_full", i >= 2)):
            rows.append(dict(split="dev", method=method, question_id=f"q{i}", correct=ok, action_correct=True,
                             expected_action="execute", source="rule" if method == "rule_based" else "llm",
                             latency_ms=10.0 * (i + 1), attempts=2 if (method == "llm_full" and i == 5) else 1,
                             llm_input_tokens=0 if method == "rule_based" else 1000, llm_output_tokens=0))
    return pd.DataFrame(rows)


def test_tables_on_paired_runs():
    frame = scored()
    acc = accuracy_table(frame).set_index("method")
    assert acc.loc["rule_based", "accuracy"] == pytest.approx(4 / 6)
    pair = pairwise_table(frame).iloc[0]
    assert (pair.only_a, pair.only_b) == (2, 2) and pair.p_value == 1.0
    oracle = oracle_table(frame).iloc[0]
    assert (oracle.both, oracle.rule_only, oracle.llm_only, oracle.neither) == (2, 2, 2, 0)
    assert oracle.oracle_accuracy == 1.0
    cost = cost_table(frame).set_index("method")
    assert cost.loc["llm_full", "llm_share"] == 1.0 and cost.loc["rule_based", "llm_share"] == 0.0
    assert cost.loc["llm_full", "repair_rate"] == pytest.approx(1 / 6) and cost.loc["llm_full", "repair_success"] == 1.0
