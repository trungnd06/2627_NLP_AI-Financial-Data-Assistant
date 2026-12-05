"""Step 06: windows, labels, protocol checks and time splits (one sample per company × quarter t).

A sample uses the 4 consecutive quarters ending at t, is decided at ``decision_at`` (the time
the quarter-t statement is assumed available) and predicts the adverse state of quarter t+1.
"""

import hashlib
import json

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = ["cfo", "debt_to_assets", "net_margin"]


def sample_id(ticker: str, decision_at, target_period: str, version: str) -> str:
    return hashlib.sha256(json.dumps([ticker, str(decision_at), target_period, version]).encode()).hexdigest()[:20]


def build_samples(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return all candidate samples with labels, eligibility and exclusion reasons."""
    w = int(config["window_quarters"])
    hist_cols = list(dict.fromkeys(config["history_features"] + SIGNAL_COLUMNS + ["net_income", "revenue"]))
    by_key = df.set_index(["ticker", "period_index"])
    rows = []
    for ticker, group in df.groupby("ticker", sort=True):
        g = group.set_index("period_index").sort_index()
        industry = g.industry.iloc[0]
        for t in g.index:
            idx = list(range(t - w + 1, t + 1))
            target = t + 1
            window = g.reindex(idx)
            last = g.loc[t]
            year, quarter = divmod(target, 4)
            target_period = f"{year}Q{quarter + 1}"
            # End of the target quarter's last day = 00:00 of the first day of the next quarter.
            target_end = pd.Timestamp(year=year + (quarter == 3), month=(3 * (quarter + 1)) % 12 + 1, day=1,
                                      tz="Asia/Ho_Chi_Minh")
            decision_at = last.available_at
            reasons = []
            if window.period.isna().any():
                reasons.append("non_consecutive_or_missing_quarter")
            elif window[SIGNAL_COLUMNS].isna().any().any():
                reasons.append("incomplete_signals")
            tgt = g.loc[target] if target in g.index else None
            label, label_available = np.nan, pd.NaT
            if tgt is not None:
                label_available = tgt.available_at
                if pd.notna(tgt.net_income) and pd.notna(tgt.cfo):
                    label = float(tgt.net_income < 0 and tgt.cfo < 0)
            row = {
                "sample_id": sample_id(ticker, decision_at, target_period, config["label"]["version"]),
                "ticker": ticker, "industry": industry, "industry_code": g.industry_code.iloc[0],
                "sector_l1": g.sector_l1.iloc[0], "sample_role": g.sample_role.iloc[0],
                "window_end_period": last.period, "window_end_index": int(t),
                "window_period_ids": json.dumps([f"provider:{p}" for p in window.period.fillna("missing")]),
                "decision_at": decision_at, "target_period": target_period,
                "target_period_end": target_end, "label_available_at": label_available, "y": label,
                "protocol": config["protocol"],
                "lead_days_to_target_end": (target_end - decision_at).days,
                "input_feature_record_ids": json.dumps(window.financial_record_id.dropna().tolist()),
            }
            # Numeric history, lag 0 = quarter t, lag 3 = t-3.
            for lag in range(w):
                src = window.iloc[w - 1 - lag]
                for col in hist_cols:
                    value = src[col] if col in src.index else np.nan
                    row[f"{col}_lag{lag}"] = float(value) if pd.notna(value) else np.nan
            if not reasons and decision_at >= target_end:
                reasons.append("decision_not_before_target_end")
            if not reasons and pd.notna(label_available) and decision_at >= label_available:
                reasons.append("decision_not_before_label")
            row["eligible_for_comparison"] = not reasons
            row["exclusion_reason"] = "|".join(reasons) or None
            rows.append(row)
    samples = pd.DataFrame(rows)
    for col in ("is_loss", "negative_cfo", "negative_equity"):
        for lag in range(w):
            name = f"{col}_lag{lag}"
            if name in samples:
                samples[name] = samples[name].astype(float)
    return samples


def assign_splits(samples: pd.DataFrame, config: dict) -> pd.DataFrame:
    F = pd.Timestamp(config["splits"]["train_fit_cutoff"])
    S = pd.Timestamp(config["splits"]["selection_cutoff"])
    E = pd.Timestamp(config["splits"]["evaluation_as_of"])
    s = samples.copy()
    labelled = s.y.notna()
    known_at = lambda cutoff: labelled & s.label_available_at.notna() & (s.label_available_at < cutoff)
    split = np.full(len(s), "excluded", dtype=object)
    reason = s.exclusion_reason.fillna("").to_numpy(dtype=object)
    ok = s.eligible_for_comparison.to_numpy()
    train = ok & (s.decision_at < F).to_numpy() & known_at(F).to_numpy()
    val = ok & (s.decision_at >= F).to_numpy() & (s.decision_at < S).to_numpy() & known_at(S).to_numpy()
    test = ok & (s.decision_at > S).to_numpy() & known_at(E).to_numpy()
    # Inference = the forward-looking set: windows ending at the latest quarter in the data, label unknown.
    latest = s.window_end_index.max()
    inference = ok & ~labelled.to_numpy() & (s.decision_at > S).to_numpy() & s.window_end_index.eq(latest).to_numpy()
    split[train], split[val], split[test], split[inference] = "train", "validation", "test", "inference"
    embargo = ok & (split == "excluded") & labelled.to_numpy()
    reason = np.where(embargo, "label_not_mature_at_cutoff (embargo)", reason)
    reason = np.where(ok & (split == "excluded") & ~labelled.to_numpy(), "target_quarter_missing", reason)
    s["split"] = split
    s["exclusion_reason"] = [r or None for r in reason]
    return s


def protocol_checks(s: pd.DataFrame, config: dict) -> dict:
    F = pd.Timestamp(config["splits"]["train_fit_cutoff"])
    S = pd.Timestamp(config["splits"]["selection_cutoff"])
    tr, va, te = (s.loc[s.split.eq(x)] for x in ("train", "validation", "test"))
    checks = {
        "train_labels_before_F": bool((tr.label_available_at < F).all()),
        "validation_labels_before_S": bool((va.label_available_at < S).all()),
        "test_decisions_after_S": bool((te.decision_at > S).all()),
        "decision_before_target_end": bool((s.loc[s.split.ne("excluded")].decision_at
                                            < s.loc[s.split.ne("excluded")].target_period_end).all()),
        "no_missing_signals_in_cohort": bool(not s.loc[s.split.isin(["train", "validation", "test"]),
                                             [f"{c}_lag{l}" for c in SIGNAL_COLUMNS for l in range(4)]].isna().any().any()),
        "both_classes_train": bool(tr.y.nunique() == 2), "both_classes_validation": bool(va.y.nunique() == 2),
    }
    checks["all_passed"] = all(checks.values())
    return checks


def split_summary(s: pd.DataFrame) -> pd.DataFrame:
    return (s.groupby("split").agg(samples=("sample_id", "size"), companies=("ticker", "nunique"),
                                   positives=("y", lambda v: int(np.nansum(v))), positive_rate=("y", "mean"),
                                   first_decision=("decision_at", "min"), last_decision=("decision_at", "max"),
                                   median_lead_days=("lead_days_to_target_end", "median"))
            .reset_index())
