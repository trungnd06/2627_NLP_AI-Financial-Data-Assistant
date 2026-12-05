"""Execution-based scoring of Text-to-Pandas answers (Spider/BIRD-style, result not code)."""

import math

import numpy as np
import pandas as pd

from ..execution.runner import decode_value

KEY_CANDIDATES = ("ticker", "period", "year")


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA


def close(a, b, rtol=1e-4, atol=1e-6) -> bool:
    if _is_missing(a) and _is_missing(b):
        return True
    if _is_missing(a) or _is_missing(b):
        return False
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a).strip().upper() == str(b).strip().upper()
    return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def to_scalar(value):
    """Reduce a prediction to one number when that is unambiguous."""
    if isinstance(value, pd.DataFrame):
        numeric = [c for c in value.columns if c not in KEY_CANDIDATES and pd.api.types.is_numeric_dtype(value[c])]
        if value.shape == (1, 1):
            return value.iloc[0, 0]
        if len(value) == 1 and len(numeric) == 1:
            return value[numeric[0]].iloc[0]
        return None
    if isinstance(value, pd.Series):
        return value.iloc[0] if len(value) == 1 else None
    return value


def _normalize_keys(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    if "ticker" in frame.columns:
        frame["ticker"] = frame["ticker"].astype(str).str.upper()
    if "year" in frame.columns:
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    if "period" in frame.columns:
        frame["period"] = frame["period"].astype(str)
    return frame


def score_table(pred, gold: pd.DataFrame, spec: dict, rtol, atol) -> tuple[bool, str]:
    if not isinstance(pred, pd.DataFrame):
        if isinstance(pred, pd.Series):
            pred = pred.reset_index()
        else:
            return False, "prediction is not a table"
    keys = [k for k in spec.get("keys", []) if k in gold.columns]
    gold = _normalize_keys(gold, keys)
    pred = _normalize_keys(pred, keys)
    if len(gold) != len(pred):
        return False, f"row count {len(pred)} != {len(gold)}"
    if not keys:
        # Single-row comparison of named values (e.g. company vs industry mean).
        for col in spec["values"]:
            target = gold[col].iloc[0]
            candidates = [pred[col].iloc[0]] if col in pred.columns else [
                pred[c].iloc[0] for c in pred.columns if pd.api.types.is_numeric_dtype(pred[c])]
            if not any(close(c, target, rtol, atol) for c in candidates):
                return False, f"value {col} mismatch"
        return True, "ok"
    missing = [k for k in keys if k not in pred.columns]
    if missing:
        return False, f"missing key columns {missing}"
    if spec.get("ordered"):
        if [tuple(r) for r in pred[keys].itertuples(index=False)] != [tuple(r) for r in gold[keys].itertuples(index=False)]:
            return False, "row order/keys mismatch"
    elif sorted(map(tuple, pred[keys].astype(str).values)) != sorted(map(tuple, gold[keys].astype(str).values)):
        return False, "row keys mismatch"
    merged = gold.merge(pred, on=keys, suffixes=("_gold", ""), how="left")
    for col in spec.get("values", []):
        gold_col = f"{col}_gold" if f"{col}_gold" in merged.columns else col
        if col in pred.columns:
            ok = all(close(a, b, rtol, atol) for a, b in zip(merged[col], merged[gold_col]))
        else:
            ok = any(all(close(a, b, rtol, atol) for a, b in zip(merged[c], merged[gold_col]))
                     for c in pred.columns if c not in keys and pd.api.types.is_numeric_dtype(pred[c]))
        if not ok:
            return False, f"values of {col} mismatch"
    return True, "ok"


def score_answer(question: dict, truth: dict, answer, contract: dict) -> dict:
    rtol, atol = contract["numeric"]["rtol"], contract["numeric"]["atol"]
    expected = question["expected_action"]
    predicted = answer.action if answer.action != "error" else "error"
    action_ok = predicted == expected
    result_ok, reason = None, ""
    if expected == "execute":
        if predicted != "execute":
            result_ok, reason = False, f"action {predicted}"
        else:
            spec = question["answer_spec"]
            gold = decode_value(truth["result"])
            if spec["kind"] == "scalar":
                value = to_scalar(answer.value)
                gold_value = to_scalar(gold)
                result_ok = value is not None and close(value, gold_value, rtol, atol)
                reason = "ok" if result_ok else f"scalar {value!r} != {gold_value!r}"
            else:
                result_ok, reason = score_table(answer.value, gold, spec, rtol, atol)
    return {
        "question_id": question["question_id"], "split": question["split"],
        "query_type": question["query_type"], "template_family_id": question["template_family_id"],
        "expected_action": expected, "predicted_action": predicted, "action_correct": action_ok,
        "result_correct": result_ok, "correct": bool(action_ok and (result_ok is not False)),
        "reason": reason, "error": answer.error, "latency_ms": answer.latency_ms, "attempts": answer.attempts,
        "llm_input_tokens": answer.llm_input_tokens, "llm_output_tokens": answer.llm_output_tokens,
        "llm_latency_ms": getattr(answer, "llm_latency_ms", 0.0),
        "source": answer.source, "code": answer.code,
    }


def summarize(rows: pd.DataFrame) -> dict:
    execute = rows.loc[rows.expected_action.eq("execute")]
    return {
        "questions": len(rows),
        "execution_accuracy": float(execute.result_correct.astype("boolean").fillna(False).astype(bool).mean()) if len(execute) else None,
        "execute_questions": len(execute),
        "action_accuracy": float(rows.action_correct.mean()),
        "overall_accuracy": float(rows.correct.mean()),
        "runtime_error_rate": float(rows.predicted_action.eq("error").mean()),
        "mean_latency_ms": float(rows.latency_ms.mean()),
        "llm_input_tokens": int(rows.llm_input_tokens.sum()), "llm_output_tokens": int(rows.llm_output_tokens.sum()),
    }
