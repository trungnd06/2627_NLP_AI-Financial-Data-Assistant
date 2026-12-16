"""Risk v3: missing-aware windows, distress-onset label, itemset patterns, back-off and pruning."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from financial_assistant.explanation.formatter import factor_text
from financial_assistant.mining.encode import ItemsetEncoder, element_text, encoder_from_dict, token_meaning
from financial_assistant.mining.miner import (emerging_patterns, itemset_candidates, matches_itemset_pattern,
                                              pattern_table, prune_redundant)
from financial_assistant.risk.dataset import assign_splits, build_samples, protocol_checks
from financial_assistant.risk.models import PatternBlock, RiskMethod, candidate_params
from financial_assistant.utils.paths import get_project_root, project_path

SIGNALS = [{"id": "L", "name": "lỗ quý", "column": "net_income", "rule": "< 0"},
           {"id": "C", "name": "CFO âm", "column": "cfo", "rule": "< 0"},
           {"id": "N", "name": "nợ/TS cao", "column": "debt_to_assets", "rule": "> q_high"}]


@pytest.fixture(scope="module")
def config():
    root = get_project_root()
    return yaml.safe_load(project_path(root, "configs/risk_v3.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- matcher and candidates
def test_itemset_matcher_requires_signals_and_respects_gap():
    seq = ["100", "000", "110", "x1x"]
    assert matches_itemset_pattern(seq, ("1..", "11."), max_gap=2)          # quarter 0 -> quarter 2, gap 2
    assert not matches_itemset_pattern(seq, ("1..", "11."), max_gap=1)      # gap too large
    assert matches_itemset_pattern(seq, ("11.", ".1."), max_gap=1)          # 'x' does not block an unrequired bit
    assert not matches_itemset_pattern(seq, ("11.", "1.."), max_gap=1)      # 'x' never satisfies a required bit
    assert not matches_itemset_pattern(seq, (), max_gap=1)


def test_itemset_candidates_are_exactly_the_matching_patterns():
    seq = ["100", "x10", "110"]
    got = itemset_candidates(seq, 2, 2, max_gap=2, max_element_size=2)
    assert ("1..", "1..") in got and ("1..", "11.") in got and (".1.", ".1.") in got
    assert ("1..", ".1.") in got
    assert all(matches_itemset_pattern(seq, p, max_gap=2) for p in got)
    assert ("11.", "1..") not in got                                          # no quarter with both L and C before t


def test_smoothed_growth_rate_fisher_screen_and_pruning():
    seqs = [["100", "100"]] * 6 + [["000", "100"]] * 2 + [["000", "000"]] * 12 + [["100", "100"]]
    labels = [1] * 6 + [1] * 2 + [0] * 12 + [0]
    tickers = [f"T{i}" for i in range(len(seqs))]
    fn = lambda s: itemset_candidates(s, 2, 2, 1, 1)
    stats = pattern_table(seqs, tickers, labels, candidate_fn=fn, smoothing_alpha=1.0)
    s = stats[("1..", "1..")]
    assert s.count_risk == 6 and s.count_normal == 1
    assert s.smoothed_gr == pytest.approx(((6 + 1) / (8 + 2)) / ((1 + 1) / (13 + 2)))
    strict = emerging_patterns(stats, 3, 3, 2.0, 10, max_p_value=1e-9)
    assert strict == []                                                       # Fisher screen removes it
    loose = emerging_patterns(stats, 3, 3, 2.0, 10, max_p_value=0.05, rank_by="p_value")
    assert [p.pattern for p in loose] == [("1..", "1..")] and loose[0].p_value < 0.05
    # Two patterns that match the same windows: the lower-ranked one is a near-duplicate.
    a, b = copy.copy(s), copy.copy(s)
    b.pattern = ("1..", "1..", "1..")
    kept = prune_redundant([a, b], lambda p: frozenset(range(7)), 0.8, 10)
    assert kept == [a]


# ---------------------------------------------------------------- encoder
def _windows(n=40, seq=4):
    rows = []
    for i in range(n):
        industry = "A" if i < 20 else ("B" if i < 30 else "C")
        sector = "S1" if industry in ("A", "B") else "S2"
        row = {"ticker": f"T{i:02d}", "industry": industry, "sector_l1": sector, "y": int(i % 5 == 0),
               "window_end_index": 2023 * 4}
        for lag in range(seq):
            row[f"net_income_lag{lag}"] = -1.0 if i % 5 == 0 else 1.0
            row[f"cfo_lag{lag}"] = np.nan if lag == 1 else (-1.0 if i % 2 else 1.0)
            row[f"debt_to_assets_lag{lag}"] = (80 if industry == "A" else 30) + i % 7 + lag
        rows.append(row)
    return pd.DataFrame(rows)


def test_itemset_encoder_missing_values_and_hierarchical_backoff():
    train = _windows()
    enc = ItemsetEncoder("industry", SIGNALS, 4, 0.75, 0.25, min_group_companies=12).fit(train)
    assert enc.threshold_group("A", "S1") == "industry:A"                     # 20 companies
    assert enc.threshold_group("B", "S1") == "sector:S1"                      # 10 companies -> sector (30)
    assert enc.threshold_group("C", "S2") == "global"                         # 10 companies, sector also 10
    seqs = enc.transform(train)
    assert all(len(s) == 4 and all(len(t) == 3 for t in s) for s in seqs)
    assert all(s[2][1] == "x" for s in seqs)                                  # lag 1 = third token, CFO missing
    restored = encoder_from_dict(enc.to_dict())
    assert restored.transform(train).tolist() == seqs.tolist()
    glob = ItemsetEncoder("global", SIGNALS, 4).fit(train)
    assert glob.threshold_group("A", "S1") == "global"


def test_token_and_pattern_words():
    bits = [{"id": s["id"], "name": s["name"]} for s in SIGNALS]
    assert token_meaning("000", bits) == "bình thường"
    assert token_meaning("1x0", bits) == "lỗ quý (thiếu: CFO âm)"
    assert token_meaning("xxx", bits) == "thiếu dữ liệu quý"
    assert element_text("11.", bits) == "lỗ quý + CFO âm"
    assert factor_text("pat:1.. → 11.", bits) == "mẫu lỗ quý → lỗ quý + CFO âm"
    assert factor_text("pat[sector:S1]:1.. → .1.", bits) == "mẫu lỗ quý → CFO âm (nhóm ngành cấp 1 S1)"
    assert factor_text("missing:cfo_lag2") == "thiếu dữ liệu CFO (trễ 2 quý)"
    assert token_meaning("111") == "CFO âm, nợ cao, biên LN thấp"            # legacy 3-bit tokens unchanged


def test_industry_mining_backs_off_to_sector_then_market():
    train = _windows(60)
    train["industry"] = ["A"] * 30 + ["B"] * 15 + ["C"] * 15
    train["sector_l1"] = ["S1"] * 45 + ["S2"] * 15
    train["y"] = [1 if i % 3 == 0 else 0 for i in range(30)] + [1 if i % 5 == 0 else 0 for i in range(30)]
    enc = ItemsetEncoder("industry", SIGNALS, 4).fit(train)
    params = {"min_windows": 1, "min_companies": 1, "min_growth_rate": 0.0, "smoothing_alpha": 1.0,
              "max_gap": 1, "max_element_size": 1, "min_group_positives": 10}
    block = PatternBlock("emerging_industry", enc, params).fit(train, enc.transform(train), 5)
    assert block.group_map == {"A": "industry:A", "B": "sector:S1", "C": "all"}
    names = block.feature_names()
    assert any(n.startswith("pat[industry:A]:") for n in names)
    X = block.transform(train, enc.transform(train))
    assert X.shape == (60, len(names))


# ---------------------------------------------------------------- dataset
def _panel():
    """Two firms, 2021Q1–2025Q4. GOOD stays profitable; BAD turns to a TTM loss in 2023Q3."""
    rows = []
    for ticker in ("GOOD", "BAD"):
        for idx in range(2021 * 4, 2026 * 4):
            year, q = divmod(idx, 4)
            ni = 10.0
            if ticker == "BAD" and idx >= 2023 * 4 + 2:
                ni = -40.0
            end = pd.Timestamp(year=year + (q == 3), month=(3 * (q + 1)) % 12 + 1, day=1, tz="Asia/Ho_Chi_Minh")
            rows.append({"ticker": ticker, "period_index": idx, "period": f"{year}Q{q + 1}", "year": year,
                         "quarter": q + 1, "industry": "X", "industry_code": "1", "sector_l1": "S",
                         "sample_role": "market_control", "available_at": end + pd.Timedelta(days=45),
                         "financial_record_id": f"{ticker}:{idx}", "net_income": ni, "revenue": 100.0,
                         "equity": 50.0, "cfo": np.nan if q == 2 else 5.0, "debt_to_assets": 40.0,
                         "net_margin": ni, "roa": 1.0, "cfo_to_assets": 1.0, "accruals_to_assets": 1.0,
                         "revenue_qoq": 0.0, "revenue_yoy": 0.0, "equity_ratio": 50.0, "is_loss": float(ni < 0),
                         "negative_cfo": 0.0, "negative_equity": 0.0})
    df = pd.DataFrame(rows)
    # GOOD misses 2024Q2 entirely (as for many firms in the source).
    return df.loc[~((df.ticker == "GOOD") & (df.period == "2024Q2"))].reset_index(drop=True)


def test_v3_windows_keep_missing_cfo_and_label_distress_onset(config):
    s = assign_splits(build_samples(_panel(), config), config)
    bad = s.loc[s.ticker.eq("BAD")].set_index("window_end_period")
    # Onset: TTM at 2023Q3 = 10+10+(-40)+... < 0 for the first time -> window ending 2023Q2 is positive.
    assert bad.loc["2023Q2", "y"] == 1.0 and bad.loc["2023Q2", "distressed_now"] == 0.0
    assert bad.loc["2023Q1", "y"] == 0.0
    # Already distressed firms are not in the cohort (no persistence shortcut).
    assert bad.loc["2023Q4", "exclusion_reason"] == "already_distressed"
    good = s.loc[s.ticker.eq("GOOD")].set_index("window_end_period")
    # Missing CFO (every Q3) no longer removes the window.
    assert good.loc["2023Q3", "eligible_for_comparison"] and np.isnan(good.loc["2023Q3", "cfo_lag0"])
    # A missing quarter inside the trailing four makes the population unknown, not "healthy".
    assert good.loc["2024Q3", "exclusion_reason"] == "population_unknown"
    # 3 of 4 history quarters is enough when TTM is known otherwise; sequence lags reach 8 quarters back.
    assert "net_income_lag7" in s.columns
    inference = s.loc[s.split.eq("inference")]
    assert set(inference.ticker) == {"GOOD"} and (inference.window_end_period == "2025Q4").all()
    checks = protocol_checks(s, config)
    assert checks["history_present_in_cohort"] and checks["cohort_not_distressed_at_decision"]


def test_v3_candidate_params_and_b1x_design(config):
    params = candidate_params("B4", config)
    assert {p["mining"]["max_patterns"] for p in params} == set(config["mining"]["grid"]["max_patterns"])
    assert all(p["mining"]["min_group_positives"] == config["mining"]["min_group_positives"] for p in params)
    assert all(p["model"]["missing_indicators"] for p in params)
    assert candidate_params("P0", config) == [{"persistence": ["is_loss_lag0"]}]
    s = build_samples(_panel(), config)
    method = RiskMethod("B1X", config["history_features"], candidate_params("B1X", config)[0],
                        sequence_quarters=8, signal_columns=[x["column"] for x in config["encoder"]["signals"]])
    cols = method._columns()
    assert "net_margin_lag7" in cols and "revenue_yoy_lag7" in cols and "net_income_lag0" in cols
    assert method.design(s).shape[1] == len(cols)
