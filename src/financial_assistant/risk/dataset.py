"""Step 06: windows, labels, protocol checks and time splits (one sample per company × quarter t).

A sample uses the 4 consecutive quarters ending at t, is decided at ``decision_at`` (the time
the quarter-t statement is assumed available) and predicts the adverse state of quarter t+1.

Options used by risk v3 (absent in v2 configs, which keep the original behaviour exactly):

* ``eligibility.missing_policy: allow`` – keep windows with missing signals (they are imputed
  with missing indicators and encoded as ``x``); a window needs quarter t and at least
  ``min_present_quarters`` of the ``window_quarters`` history quarters.
* ``sequence_quarters`` – lags kept for the pattern sequence (and the extended baseline), e.g. 8.
* ``label.kind: ttm_loss_onset`` – y = 1 if within ``horizon_quarters`` the trailing-four-quarter
  net income turns negative or equity becomes ≤ 0; ``label.population: not_distressed`` keeps
  only firms that are not already in that state at t (no persistence shortcut, no CFO needed).
"""

import hashlib
import json

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = ["cfo", "debt_to_assets", "net_margin"]


def sample_id(ticker: str, decision_at, target_period: str, version: str) -> str:
    return hashlib.sha256(json.dumps([ticker, str(decision_at), target_period, version]).encode()).hexdigest()[:20]


def dataset_options(config: dict) -> dict:
    w = int(config["window_quarters"])
    eligibility = config.get("eligibility") or {}
    label = config["label"]
    signals = (config.get("encoder") or {}).get("signals")
    return {
        "window": w,
        "policy": eligibility.get("missing_policy", "complete_case"),
        "min_present": int(eligibility.get("min_present_quarters", w)),
        "sequence": max(w, int(config.get("sequence_quarters", w))),
        "kind": label.get("kind", "adverse_state"),
        "horizon": int(label.get("horizon_quarters", 1)),
        "population": label.get("population"),
        "signal_columns": [s["column"] for s in signals] if signals else list(SIGNAL_COLUMNS),
    }


def _period_code(index: int) -> str:
    year, quarter = divmod(index, 4)
    return f"{year}Q{quarter + 1}"


def _period_end(index: int) -> pd.Timestamp:
    """End of the quarter's last day = 00:00 of the first day of the next quarter."""
    year, quarter = divmod(index, 4)
    return pd.Timestamp(year=year + (quarter == 3), month=(3 * (quarter + 1)) % 12 + 1, day=1, tz="Asia/Ho_Chi_Minh")


def distress_states(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per quarter: (state, TTM net income); state 1 if TTM net income < 0 or equity ≤ 0, 0 if
    neither, NaN if unknown (a missing quarter inside the trailing four)."""
    full = range(int(g.index.min()) - 3, int(g.index.max()) + 1)
    ni = g.net_income.reindex(full)
    ttm = ni.rolling(4, min_periods=4).sum().reindex(g.index)
    equity = g.equity
    bad = (ttm < 0) | (equity <= 0)
    known = ttm.notna() & equity.notna()
    out = pd.Series(np.where(bad, 1.0, np.where(known, 0.0, np.nan)), index=g.index)
    return out, ttm


def build_samples(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return all candidate samples with labels, eligibility and exclusion reasons."""
    opt = dataset_options(config)
    w, L, h = opt["window"], opt["sequence"], opt["horizon"]
    legacy = opt["kind"] == "adverse_state"
    hist_cols = list(dict.fromkeys(config["history_features"] + opt["signal_columns"] + SIGNAL_COLUMNS
                                   + ["net_income", "revenue"]))
    rows = []
    for ticker, group in df.groupby("ticker", sort=True):
        g = group.set_index("period_index").sort_index()
        industry = g.industry.iloc[0]
        distress, ttm = (None, None) if legacy else distress_states(g)
        for t in g.index:
            idx = list(range(t - w + 1, t + 1))
            target = t + h
            window = g.reindex(idx)
            seq_window = g.reindex(range(t - L + 1, t + 1)) if L > w else window
            last = g.loc[t]
            target_period = _period_code(target)
            target_end = _period_end(target)
            decision_at = last.available_at
            reasons = []
            if opt["policy"] == "complete_case":
                if window.period.isna().any():
                    reasons.append("non_consecutive_or_missing_quarter")
                elif window[SIGNAL_COLUMNS].isna().any().any():
                    reasons.append("incomplete_signals")
            elif int(window.period.notna().sum()) < opt["min_present"]:
                reasons.append("insufficient_history")
            label, label_available = np.nan, pd.NaT
            if legacy:
                tgt = g.loc[target] if target in g.index else None
                if tgt is not None:
                    label_available = tgt.available_at
                    if pd.notna(tgt.net_income) and pd.notna(tgt.cfo):
                        label = float(tgt.net_income < 0 and tgt.cfo < 0)
            else:
                outcomes = [(k, distress.get(k, np.nan)) for k in range(t + 1, t + h + 1)]
                hit = next((k for k, v in outcomes if v == 1), None)
                if hit is not None:
                    label, label_available = 1.0, g.loc[hit].available_at
                elif all(v == 0 for _, v in outcomes):
                    label, label_available = 0.0, g.loc[target].available_at
                elif target in g.index:
                    label_available = g.loc[target].available_at
                now = distress.get(t, np.nan)
                if opt["population"] == "not_distressed" and not reasons:
                    if pd.isna(now):
                        reasons.append("population_unknown")
                    elif now == 1:
                        reasons.append("already_distressed")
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
                "input_feature_record_ids": json.dumps(seq_window.financial_record_id.dropna().tolist()),
            }
            if not legacy:
                row["distressed_now"] = distress.get(t, np.nan)
                row["ttm_net_income_lag0"] = float(ttm.get(t)) if pd.notna(ttm.get(t)) else np.nan
            if not (legacy and opt["policy"] == "complete_case"):
                row["present_quarters"] = int(window.period.notna().sum())
            # Numeric history, lag 0 = quarter t, lag L-1 = t-(L-1).
            for lag in range(L):
                src = seq_window.iloc[L - 1 - lag]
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
        for lag in range(L):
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
        "both_classes_train": bool(tr.y.nunique() == 2), "both_classes_validation": bool(va.y.nunique() == 2),
    }
    opt = dataset_options(config)
    cohort = s.loc[s.split.isin(["train", "validation", "test"])]
    if opt["policy"] == "complete_case":
        checks["no_missing_signals_in_cohort"] = bool(not cohort[[f"{c}_lag{l}" for c in SIGNAL_COLUMNS
                                                                  for l in range(4)]].isna().any().any())
    else:
        checks["history_present_in_cohort"] = bool((cohort.present_quarters >= opt["min_present"]).all())
    if opt["population"] == "not_distressed":
        scored = s.loc[s.split.ne("excluded")]
        checks["cohort_not_distressed_at_decision"] = bool((scored.distressed_now == 0).all())
    checks["all_passed"] = all(checks.values())
    return checks


def split_summary(s: pd.DataFrame) -> pd.DataFrame:
    return (s.groupby("split").agg(samples=("sample_id", "size"), companies=("ticker", "nunique"),
                                   positives=("y", lambda v: int(np.nansum(v))), positive_rate=("y", "mean"),
                                   first_decision=("decision_at", "min"), last_decision=("decision_at", "max"),
                                   median_lead_days=("lead_days_to_target_end", "median"))
            .reset_index())
