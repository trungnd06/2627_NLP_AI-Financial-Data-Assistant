"""Risk metrics with company-level bootstrap intervals (windows of one company are dependent)."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)


def point_metrics(y, scores, threshold) -> dict:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()) if len(y) else math.nan,
        "pr_auc": float(average_precision_score(y, scores)) if both else math.nan,
        "roc_auc": float(roc_auc_score(y, scores)) if both else math.nan,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(scores, 0, 1))),
        "alerts": int(pred.sum()),
    }


def _company_index(frame: pd.DataFrame):
    """Row positions per company, for fast resampling of whole companies."""
    codes, companies = pd.factorize(frame["ticker"])
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(companies) + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(companies))]


def _resample(index, rng):
    pick = rng.integers(0, len(index), size=len(index))
    return np.concatenate([index[i] for i in pick])


def bootstrap_ci(frame: pd.DataFrame, score_col: str, threshold: float, resamples=1000, seed=0,
                 metrics=("pr_auc", "roc_auc", "f1")) -> dict:
    """Resample companies with replacement; returns 95% percentile intervals."""
    rng = np.random.default_rng(seed)
    index = _company_index(frame)
    y_all = frame["y"].to_numpy(dtype=int)
    s_all = frame[score_col].to_numpy(dtype=float)
    values = {m: [] for m in metrics}
    for _ in range(resamples):
        rows = _resample(index, rng)
        y, s = y_all[rows], s_all[rows]
        if y.min() == y.max():
            continue
        if "pr_auc" in values:
            values["pr_auc"].append(average_precision_score(y, s))
        if "roc_auc" in values:
            values["roc_auc"].append(roc_auc_score(y, s))
        if "f1" in values:
            values["f1"].append(f1_score(y, s >= threshold, zero_division=0))
    return {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if v else (math.nan, math.nan)
            for m, v in values.items()}


def paired_delta(frame: pd.DataFrame, a: str, b: str, resamples=1000, seed=0) -> dict:
    """Company-bootstrap distribution of PR-AUC(a) − PR-AUC(b) on the same samples."""
    rng = np.random.default_rng(seed)
    index = _company_index(frame)
    y_all = frame["y"].to_numpy(dtype=int)
    a_all, b_all = frame[a].to_numpy(dtype=float), frame[b].to_numpy(dtype=float)
    deltas = []
    for _ in range(resamples):
        rows = _resample(index, rng)
        y = y_all[rows]
        if y.min() == y.max():
            continue
        deltas.append(average_precision_score(y, a_all[rows]) - average_precision_score(y, b_all[rows]))
    deltas = np.asarray(deltas)
    point = average_precision_score(y_all, a_all) - average_precision_score(y_all, b_all)
    return {"delta_pr_auc": float(point), "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)), "p_delta_le_0": float((deltas <= 0).mean())}


def by_group(frame: pd.DataFrame, score_col: str, threshold: float, group: str, min_n=20) -> pd.DataFrame:
    rows = []
    for key, g in frame.groupby(group):
        if len(g) < min_n:
            continue
        rows.append({group: key, **point_metrics(g.y, g[score_col], threshold)})
    return pd.DataFrame(rows)
