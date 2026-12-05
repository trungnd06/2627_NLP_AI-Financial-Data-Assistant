"""Paired comparison of Text-to-Pandas methods scored on the same questions.

Every method answers the same questions, so differences are tested with the exact McNemar test on the
discordant pairs (Holm-adjusted across all pairs of a split) rather than by comparing two independent
proportions. Accuracies carry Wilson 95% intervals. Errors are mapped to a small taxonomy so the paper
can say *how* methods fail (refusing an answerable question vs. answering with wrong rows/values vs.
code that does not run), and the cost table reports what each method spends per question.
"""

from itertools import combinations
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ERROR_ORDER = ["correct", "over_refusal", "unsupported_answer", "wrong_refusal_type", "runtime_error",
               "llm_unavailable", "wrong_rows", "wrong_values", "wrong_scalar", "other"]
ERROR_LABELS = {
    "correct": "Đúng",
    "over_refusal": "Từ chối/hỏi lại câu trả lời được",
    "unsupported_answer": "Trả lời câu lẽ ra phải từ chối/hỏi lại",
    "wrong_refusal_type": "Từ chối sai loại (no_data ↔ clarify ↔ out_of_scope)",
    "runtime_error": "Mã không chạy được",
    "llm_unavailable": "LLM lỗi/hết hạn mức",
    "wrong_rows": "Sai tập dòng/khóa",
    "wrong_values": "Đúng dòng, sai giá trị",
    "wrong_scalar": "Sai giá trị đơn",
    "other": "Khác",
}
REFUSALS = {"clarify", "no_data", "out_of_scope"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a: pd.Series, b: pd.Series) -> dict:
    """Exact two-sided McNemar on paired booleans (aligned on the index)."""
    a, b = a.astype(bool).align(b.astype(bool), join="inner")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)
    return {"n": int(len(a)), "only_a": only_a, "only_b": only_b, "p_value": p}


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def classify_error(row) -> str:
    if row.correct:
        return "correct"
    expected, predicted = row.expected_action, row.predicted_action
    error = str(row.error or "")
    if predicted == "error":
        if any(k in error for k in ("Gemini", "Claude", "LLM", "xác thực", "hạn mức")):
            return "llm_unavailable"
        return "runtime_error"
    if expected == "execute" and predicted in REFUSALS:
        return "over_refusal"
    if expected in REFUSALS and predicted == "execute":
        return "unsupported_answer"
    if expected in REFUSALS and predicted in REFUSALS:
        return "wrong_refusal_type"
    reason = str(row.reason or "")
    if reason.startswith(("row count", "row keys", "row order", "missing key", "prediction is not")):
        return "wrong_rows"
    if reason.startswith(("values of", "value ")):
        return "wrong_values"
    if reason.startswith("scalar"):
        return "wrong_scalar"
    return "other"


def load_split(path: Path, split: str) -> pd.DataFrame:
    """All scored rows of one result directory (per-method CSVs or a single results.csv)."""
    files = [path / "results.csv"] if (path / "results.csv").is_file() else sorted(
        f for f in path.glob("*.csv") if f.stem not in ("accuracy_by_query_type", "accuracy"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    if "method" not in frame.columns:
        raise ValueError(f"{path}: rows carry no method column")
    frame["split"] = split
    frame["correct"] = frame["correct"].astype(bool)
    frame["error_class"] = [classify_error(r) for r in frame.itertuples()]
    return frame


def accuracy_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, method), g in frame.groupby(["split", "method"], sort=False):
        k, n = int(g.correct.sum()), len(g)
        lo, hi = wilson(k, n)
        ex = g.loc[g.expected_action.eq("execute")]
        rows.append({"split": split, "method": method, "n": n, "correct": k, "accuracy": k / n,
                     "ci_low": lo, "ci_high": hi,
                     "execution_accuracy": float(ex.correct.mean()) if len(ex) else math.nan,
                     "action_accuracy": float(g.action_correct.mean())})
    return pd.DataFrame(rows)


def pairwise_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, g in frame.groupby("split", sort=False):
        wide = g.pivot_table(index="question_id", columns="method", values="correct", aggfunc="first")
        methods = [m for m in g.method.drop_duplicates() if m in wide.columns]
        block = []
        for a, b in combinations(methods, 2):
            pair = wide[[a, b]].dropna()
            test = mcnemar_exact(pair[a], pair[b])
            block.append({"split": split, "method_a": a, "method_b": b, **test,
                          "accuracy_a": float(pair[a].astype(bool).mean()),
                          "accuracy_b": float(pair[b].astype(bool).mean())})
        for row, adj in zip(block, holm([r["p_value"] for r in block])):
            row["diff"] = row["accuracy_a"] - row["accuracy_b"]
            row["p_holm"] = adj
        rows += block
    return pd.DataFrame(rows)


def error_table(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.groupby(["split", "method", "error_class"], sort=False).size().unstack(fill_value=0)
    return counts.reindex(columns=[c for c in ERROR_ORDER if c in counts.columns]).reset_index()


def cost_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, method), g in frame.groupby(["split", "method"], sort=False):
        llm = g.loc[g.source.eq("llm")] if "source" in g else g.iloc[0:0]
        repaired = llm.loc[llm.attempts.fillna(0) > 1]
        rows.append({
            "split": split, "method": method, "n": len(g),
            "llm_share": len(llm) / len(g),
            **_latency(g),
            "input_tokens_per_q": float(g.llm_input_tokens.fillna(0).mean()),
            "output_tokens_per_q": float(g.llm_output_tokens.fillna(0).mean()),
            "repair_rate": len(repaired) / len(llm) if len(llm) else math.nan,
            "repair_success": float(repaired.correct.mean()) if len(repaired) else math.nan,
        })
    return pd.DataFrame(rows)


def _latency(g: pd.DataFrame) -> dict:
    total = g.latency_ms.fillna(0)          # end-to-end, real API time included even for cached replays
    return {"latency_p50_ms": float(total.median()), "latency_p95_ms": float(total.quantile(0.95)),
            "latency_mean_ms": float(total.mean())}


def oracle_table(frame: pd.DataFrame, rule: str = "rule_based") -> pd.DataFrame:
    """Complementarity: questions only the rules / only an LLM method solve, and the oracle of both."""
    rows = []
    for split, g in frame.groupby("split", sort=False):
        wide = g.pivot_table(index="question_id", columns="method", values="correct", aggfunc="first")
        if rule not in wide.columns:
            continue
        for method in [m for m in wide.columns if m.startswith("llm")]:
            pair = wide[[rule, method]].dropna().astype(bool)
            rows.append({"split": split, "llm_method": method, "n": len(pair),
                         "both": int((pair[rule] & pair[method]).sum()),
                         "rule_only": int((pair[rule] & ~pair[method]).sum()),
                         "llm_only": int((~pair[rule] & pair[method]).sum()),
                         "neither": int((~pair[rule] & ~pair[method]).sum()),
                         "oracle_accuracy": float((pair[rule] | pair[method]).mean())})
    return pd.DataFrame(rows)


def by_type_table(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame.groupby(["split", "query_type", "method"], sort=False).correct.mean()
            .unstack("method").round(3).reset_index())
