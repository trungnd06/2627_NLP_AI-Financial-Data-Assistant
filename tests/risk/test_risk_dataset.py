import numpy as np
import pandas as pd
import pytest
import yaml

from financial_assistant.evaluation.risk import bootstrap_ci, paired_delta, point_metrics
from financial_assistant.risk.dataset import assign_splits, build_samples
from financial_assistant.utils.paths import get_project_root, project_path


@pytest.fixture(scope="module")
def config():
    root = get_project_root()
    return yaml.safe_load(project_path(root, "configs/risk.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frame(synthetic):
    df = synthetic["df"].copy()
    df["financial_record_id"] = df.ticker + ":" + df.period
    end = pd.to_datetime([f"{y}-{3 * q:02d}-01" for y, q in zip(df.year, df.quarter)]).to_period("M").to_timestamp(how="end").normalize()
    df["available_at"] = (end + pd.DateOffset(days=46)).tz_localize("Asia/Ho_Chi_Minh")
    # Make VNM loss-making with negative CFO in 2023Q2 so labels contain a positive.
    mask = (df.ticker == "VNM") & (df.period == "2023Q2")
    df.loc[mask, ["net_income", "cfo"]] = [-50.0, -20.0]
    # Remove one quarter to create a non-consecutive window.
    return df.loc[~((df.ticker == "MSN") & (df.period == "2022Q2"))].reset_index(drop=True)


def test_windows_labels_and_timing(frame, config):
    s = build_samples(frame, config)
    row = s.loc[(s.ticker == "VNM") & (s.window_end_period == "2023Q1")].iloc[0]
    assert row.target_period == "2023Q2" and row.y == 1.0
    assert row.decision_at < row.target_period_end          # decided before target quarter ends
    assert row.decision_at < row.label_available_at
    assert row.lead_days_to_target_end > 0
    # lag 0 is quarter t, lag 3 is t-3
    t = frame.loc[(frame.ticker == "VNM") & (frame.period == "2023Q1")].iloc[0]
    t3 = frame.loc[(frame.ticker == "VNM") & (frame.period == "2022Q2")].iloc[0]
    assert row.net_margin_lag0 == pytest.approx(t.net_margin)
    assert row.net_margin_lag3 == pytest.approx(t3.net_margin)
    gap = s.loc[(s.ticker == "MSN") & (s.window_end_period == "2022Q3")].iloc[0]
    assert gap.exclusion_reason == "non_consecutive_or_missing_quarter"


def test_time_splits_respect_cutoffs_and_embargo(frame, config):
    s = assign_splits(build_samples(frame, config), config)
    F = pd.Timestamp(config["splits"]["train_fit_cutoff"])
    S = pd.Timestamp(config["splits"]["selection_cutoff"])
    train, val, test = (s.loc[s.split.eq(x)] for x in ("train", "validation", "test"))
    assert (train.label_available_at < F).all() and (train.decision_at < F).all()
    assert (val.label_available_at < S).all() and (val.decision_at >= F).all()
    assert (test.decision_at > S).all()
    assert set(train.sample_id).isdisjoint(val.sample_id) and set(val.sample_id).isdisjoint(test.sample_id)
    embargo = s.loc[s.exclusion_reason.fillna("").str.contains("embargo")]
    assert len(embargo) > 0                                  # windows whose label matures after a cutoff
    inference = s.loc[s.split.eq("inference")]
    assert inference.y.isna().all() and (inference.window_end_period == "2025Q4").all()


def test_point_metrics_and_company_bootstrap():
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({"ticker": [f"T{i % 80}" for i in range(n)], "y": (rng.random(n) < 0.15).astype(int)})
    frame["good"] = frame.y * 0.6 + rng.random(n) * 0.5
    frame["noise"] = rng.random(n)
    pm = point_metrics(frame.y, frame.good, 0.5)
    assert pm["pr_auc"] > point_metrics(frame.y, frame.noise, 0.5)["pr_auc"]
    ci = bootstrap_ci(frame, "good", 0.5, resamples=200, seed=1)
    assert ci["pr_auc"][0] <= pm["pr_auc"] <= ci["pr_auc"][1]
    delta = paired_delta(frame, "good", "noise", resamples=200, seed=1)
    assert delta["ci_low"] > 0 and delta["p_delta_le_0"] == 0.0
