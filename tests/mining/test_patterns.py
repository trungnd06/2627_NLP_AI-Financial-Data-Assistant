import pandas as pd
import pytest

from financial_assistant.mining.encode import StateEncoder, token_meaning
from financial_assistant.mining.miner import candidates, emerging_patterns, matches_pattern, pattern_table


def test_matcher_examples_from_pipeline():
    # pipeline §9: ["100","110"] must occur in consecutive quarters, not with a gap.
    assert matches_pattern(["000", "100", "110", "111"], ("100", "110"))
    assert not matches_pattern(["100", "000", "110", "111"], ("100", "110"))
    assert matches_pattern(["100", "110", "111", "111"], ("110", "111", "111"))
    assert not matches_pattern(["100"], ("100", "110"))


def test_candidates_enumerates_contiguous_subsequences():
    got = candidates(["a", "b", "c", "d"], 2, 3)
    assert got == {("a", "b"), ("b", "c"), ("c", "d"), ("a", "b", "c"), ("b", "c", "d")}


def test_support_counts_each_window_once_and_growth_rate():
    seqs = [["100", "100", "100", "100"],  # pattern occurs 3 times in one window: counted once
            ["100", "100", "000", "000"],
            ["000", "000", "000", "000"],
            ["000", "100", "100", "000"]]
    labels = [1, 1, 0, 0]
    stats = pattern_table(seqs, ["A", "B", "C", "D"], labels)
    s = stats[("100", "100")]
    assert s.count == 3 and s.count_risk == 2 and s.count_normal == 1
    assert s.support_risk == pytest.approx(1.0) and s.support_normal == pytest.approx(0.5)
    assert s.growth_rate == pytest.approx(2.0)
    zero = stats[("100", "100", "100")]
    assert zero.count_normal == 0 and zero.zero_normal_support
    emerging = emerging_patterns(stats, 1, 1, 2.0, 10)
    assert ("100", "100") in [p.pattern for p in emerging]


def test_token_meaning():
    assert token_meaning("000") == "bình thường"
    assert token_meaning("111") == "CFO âm, nợ cao, biên LN thấp"


def _windows():
    rows = []
    for i in range(40):
        industry = "A" if i < 20 else "B"
        row = {"ticker": f"T{i:02d}", "industry": industry, "y": int(i % 5 == 0), "window_end_period": "2022Q4", "window_end_index": 2022 * 4 + 3}
        for lag in range(4):
            row[f"cfo_lag{lag}"] = -1.0 if i % 5 == 0 else 1.0
            row[f"debt_to_assets_lag{lag}"] = (80 if industry == "A" else 30) + i % 7 + lag
            row[f"net_margin_lag{lag}"] = (i % 9) - 2.0
        rows.append(row)
    return pd.DataFrame(rows)


def test_industry_encoder_uses_industry_quantiles_and_fallback():
    train = _windows()
    glob = StateEncoder("global", 0.75, 0.25, 12).fit(train)
    ind = StateEncoder("industry", 0.75, 0.25, 12).fit(train)
    assert ind.thresholds_for("A") != glob.thresholds_for("A")
    small = StateEncoder("industry", 0.75, 0.25, 25).fit(train)   # both industries < 25 companies
    assert small.thresholds_for("A") == small.thresholds_for("B") == glob.thresholds_for("A")
    seqs = ind.transform(train)
    assert all(len(s) == 4 and all(len(t) == 3 for t in s) for s in seqs)
    restored = StateEncoder.from_dict(ind.to_dict())
    assert restored.transform(train).tolist() == seqs.tolist()
