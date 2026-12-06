"""Text-to-Pandas methods behind one interface, for ablation and for the product.

Methods (registered in ``configs/nlp.yaml``):

* ``rule_based``  – Vietnamese semantic parser + deterministic code generator (offline).
* ``llm_schema``  – LLM (Gemini) with schema and rules only.
* ``llm_dict``    – + financial dictionary and formulas.
* ``llm_full``    – + retrieved few-shot examples + up to 2 execution-feedback repairs.
* ``hybrid``      – rule-based first; the LLM (``llm_full``) only when the parser cannot
  confidently produce an executable answer. Product default when an LLM is configured.
"""

from dataclasses import asdict, dataclass, field
import json
import math
import time

import pandas as pd

from ..execution.runner import ExecutionResult
from .codegen import generate
from .knowledge import explain, explanation_prompt, label as knowledge_label
from .frame import QueryFrame, condition_text
from .llm import LLMClient, LLMReply
from .prompts import ExampleRetriever, build_system_prompt, format_example
from .schema_linking.catalog import Catalog
from .semantic_parser import parse

METHODS = ("rule_based", "llm_schema", "llm_dict", "llm_full", "hybrid")


@dataclass
class Answer:
    question: str
    method: str
    action: str
    code: str = ""
    value: object = None
    error: str | None = None
    message: str | None = None
    understood: str = ""
    explanation: str | None = None
    assumptions: list = field(default_factory=list)
    frame: dict | None = None
    source: str = ""                    # rule | llm | none
    attempts: int = 0
    latency_ms: float = 0.0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cache_read_tokens: int = 0
    llm_latency_ms: float = 0.0          # API time of the LLM calls (the original time when served from cache)
    intent: str = "none"

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("value")
        return data


EMPTY_TABLE_IS_ANSWER = {"filter", "streak"}


def empty_result(value, intent: str | None = None) -> bool:
    """Missing data (-> no_data), as opposed to a valid empty answer such as 'no company matches'."""
    if value is None:
        return True
    if isinstance(value, pd.DataFrame):
        if value.empty:
            return intent not in EMPTY_TABLE_IS_ANSWER and intent is not None
        numeric = value.select_dtypes("number")
        return bool(len(numeric.columns)) and numeric.isna().all().all() and len(value) <= 1
    if isinstance(value, float):
        return math.isnan(value)
    return False


def describe_frame(frame: QueryFrame) -> str:
    from .terms import metric_label

    parts = []
    names = {"lookup": "Tra cứu", "compare": "So sánh", "rank": "Xếp hạng", "filter": "Lọc", "count": "Đếm",
             "streak": "Chuỗi quý liên tiếp", "trend": "Diễn biến", "growth": "Tăng trưởng",
             "compare_periods": "So sánh hai kỳ", "industry_agg": "Tổng hợp ngành", "industry_rank": "Xếp hạng ngành", "vs_industry": "So với ngành",
             "best_period": "Kỳ cao/thấp nhất", "company_count": "Đếm doanh nghiệp"}
    names["explain_metric"] = "Giải thích chỉ số tài chính"
    parts.append(names.get(frame.intent, frame.intent))
    if frame.metrics:
        parts.append(", ".join(knowledge_label(m) for m in frame.metrics))
    if frame.tickers:
        parts.append(", ".join(frame.tickers))
    if frame.excluded_tickers:
        parts.append("loại trừ " + ", ".join(frame.excluded_tickers))
    if frame.industry:
        parts.append(f"ngành {frame.industry[1]}")
    if frame.period:
        parts.append(frame.period.label)
    if frame.condition:
        parts.append("điều kiện " + condition_text(frame.condition_expression or frame.condition, metric_label))
    if frame.n_consecutive:
        parts.append(f"{frame.n_consecutive} quý liên tiếp")
    if frame.k and frame.intent in ("rank", "industry_rank"):
        parts.append(f"top {frame.k} ({'thấp' if frame.order == 'asc' else 'cao'} nhất)")
    return " · ".join(parts)


class TextToPandas:
    def __init__(self, frames: dict, catalog: Catalog, runner, *, dictionary: dict | None = None,
                 examples: list | None = None, llm: LLMClient | None = None, max_repairs: int = 2):
        self.frames, self.catalog, self.runner = frames, catalog, runner
        self.dictionary = dictionary or {}
        self.retriever = ExampleRetriever(examples or [])
        self.llm, self.max_repairs = llm, max_repairs
        self._system = {}

    # -- rule based ---------------------------------------------------------------------
    def parse(self, question: str) -> QueryFrame:
        return parse(question, self.catalog)

    def _rule(self, question: str) -> Answer:
        started = time.perf_counter()
        frame = self.parse(question)
        answer = Answer(question, "rule_based", frame.action, frame=frame.to_dict(), source="rule",
                        message=frame.message, assumptions=list(frame.assumptions), intent=frame.intent,
                        understood=describe_frame(frame) if frame.action == "execute" else "")
        if frame.action == "explain":
            answer.explanation, answer.message = frame.message, None
            answer.understood, answer.source = describe_frame(frame), "knowledge"
        if frame.action != "execute" or frame.intent in ("risk", "risk_explain"):
            answer.latency_ms = (time.perf_counter() - started) * 1000
            return answer
        answer.code = generate(frame, self.catalog)
        answer.attempts = 1
        self._run(answer)
        answer.latency_ms = (time.perf_counter() - started) * 1000
        return answer

    def _run(self, answer: Answer):
        result: ExecutionResult = self.runner.run(answer.code)
        if not result.ok:
            answer.action, answer.error = "error", result.error
            return result
        answer.value = result.value
        if empty_result(result.value, answer.intent if answer.source == "rule" else None):
            answer.action = "no_data"
            answer.message = answer.message or "Không có số liệu phù hợp với điều kiện/kỳ được hỏi trong dữ liệu."
        else:
            answer.action = "execute"
        return result

    # -- LLM ------------------------------------------------------------------------------
    def _system_prompt(self, with_dictionary: bool) -> str:
        if with_dictionary not in self._system:
            self._system[with_dictionary] = build_system_prompt(
                self.frames["df"], self.frames["dfy"], self.dictionary, self.catalog.latest_period,
                self.catalog.years, with_dictionary=with_dictionary)
        return self._system[with_dictionary]

    def _llm(self, question: str, method: str) -> Answer:
        started = time.perf_counter()
        answer = Answer(question, method, "error", source="llm")
        if self.llm is None:
            answer.error = "Gemini chưa được cấu hình cho phương pháp này."
            return answer
        with_dict = method in ("llm_dict", "llm_full")
        system = self._system_prompt(with_dict)
        content = ""
        if method == "llm_full":
            shots = self.retriever.top(question, k=6)
            if shots:
                content += "Ví dụ đã kiểm chứng:\n\n" + "\n\n".join(format_example(s) for s in shots) + "\n\n"
        content += f"Câu hỏi: {question}\nTrả về JSON."
        messages = [{"role": "user", "content": content}]
        repairs = self.max_repairs if method == "llm_full" else 0
        live_api_ms = 0.0
        for attempt in range(repairs + 1):
            reply: LLMReply = self.llm.complete_json(system, messages)
            answer.attempts = attempt + 1
            answer.llm_input_tokens += reply.input_tokens
            answer.llm_output_tokens += reply.output_tokens
            answer.llm_cache_read_tokens += reply.cache_read_tokens
            answer.llm_latency_ms += reply.latency_ms
            live_api_ms += 0.0 if getattr(reply, "cached", False) else reply.latency_ms
            if not reply.ok:
                answer.error = reply.error
                break
            data = reply.data
            answer.understood = data.get("understood", "")
            answer.assumptions = data.get("assumptions", [])
            answer.message = data.get("message") or None
            answer.action = data.get("action", "execute")
            answer.code = data.get("code", "") if answer.action == "execute" else ""
            if answer.action == "explain":
                answer.intent = "explain_metric"
                answer.frame = QueryFrame(question, action="explain", intent="explain_metric").to_dict()
                answer.explanation, answer.message = answer.message, None
                if not answer.explanation:
                    answer.action, answer.message = "clarify", "Bạn muốn tìm hiểu khái niệm tài chính nào?"
            if answer.action != "execute":
                break
            result = self._run(answer)
            if result.ok:
                break
            messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                         {"role": "user", "content": f"Mã chạy lỗi: {result.error}\nHãy sửa và trả lại JSON đầy đủ. "
                                                     "Không thay đổi dữ liệu để né lỗi."}]
        # End-to-end time with the real API time, also when the answer is replayed from the cache.
        answer.latency_ms = (time.perf_counter() - started) * 1000 - live_api_ms + answer.llm_latency_ms
        return answer

    def _explain(self, question: str, frame: QueryFrame, method: str) -> Answer:
        """A text-only path: a model reply can never execute code here."""
        started = time.perf_counter()
        answer = Answer(question, method, "explain", explanation=explain(frame.metrics),
                        understood=describe_frame(frame), frame=frame.to_dict(),
                        source="knowledge", intent="explain_metric")
        if method != "rule_based" and self.llm is not None:
            reply = self.llm.complete_json(explanation_prompt(frame.metrics),
                                          [{"role": "user", "content": question}])
            answer.attempts = 1
            answer.llm_input_tokens, answer.llm_output_tokens = reply.input_tokens, reply.output_tokens
            answer.llm_cache_read_tokens, answer.llm_latency_ms = reply.cache_read_tokens, reply.latency_ms
            data = reply.data if reply.ok and isinstance(reply.data, dict) else {}
            text = data.get("message")
            if data.get("action") == "explain" and isinstance(text, str) and text.strip():
                answer.explanation, answer.source = text.strip(), "llm"
                answer.understood = data.get("understood") or answer.understood
            else:
                answer.assumptions.append("Phần giải thích được cung cấp từ từ điển chỉ số của dự án.")
        answer.latency_ms = (time.perf_counter() - started) * 1000
        return answer

    # -- public ---------------------------------------------------------------------------
    def answer(self, question: str, method: str = "hybrid") -> Answer:
        if method not in METHODS:
            raise ValueError(f"Phương pháp không hỗ trợ: {method}")
        frame = self.parse(question)
        if frame.action == "explain":
            return self._explain(question, frame, method)
        if method == "rule_based":
            return self._rule(question)
        if method != "hybrid":
            return self._llm(question, method)
        rule = self._rule(question)
        rule.method = "hybrid"
        confident = rule.action in ("execute", "no_data", "out_of_scope") or rule.intent in ("risk", "risk_explain")
        if confident or self.llm is None:
            return rule
        llm = self._llm(question, "llm_full")
        llm.method = "hybrid"
        if llm.action == "error" and llm.error and "xác thực" in llm.error:
            return rule
        llm.frame = rule.frame
        if llm.action == "explain":
            llm.frame = {**(rule.frame or {}), "action": "explain", "intent": "explain_metric", "period": None}
            llm.intent = "explain_metric"
        llm.latency_ms += rule.latency_ms
        return llm
