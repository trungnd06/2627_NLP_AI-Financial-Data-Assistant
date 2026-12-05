"""LLM code paths exercised offline with API-shaped fakes (no credentials, no network)."""

import json
from types import SimpleNamespace

import pytest

from financial_assistant.execution import run_inline
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.llm import ClaudeClient, LLMReply, final_text
from financial_assistant.nlp.schema_linking.catalog import Catalog


class InlineRunner:
    def __init__(self, frames):
        self.frames = frames

    def run(self, code):
        return run_inline(code, self.frames)


class ScriptedLLM:
    """Returns the given replies in order and records every request."""

    def __init__(self, *payloads):
        self.payloads, self.calls = list(payloads), []

    def complete_json(self, system, messages):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})
        payload = self.payloads.pop(0)
        if isinstance(payload, LLMReply):
            return payload
        return LLMReply(True, data=payload, input_tokens=100, output_tokens=20)


def reply(code="", action="execute", understood="ok"):
    return {"action": action, "understood": understood, "code": code, "assumptions": [], "message": ""}


@pytest.fixture()
def build(synthetic):
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    catalog = Catalog.from_frames(synthetic["df"], synthetic["companies"])
    examples = [{"question": "Doanh thu của HPG quý 1 năm 2024", "gold_code": "result = 1",
                 "query_type": "lookup_quarter", "expected_action": "execute", "template_family_id": "lq_1"},
                {"question": "Giá cổ phiếu FPT hôm nay", "gold_code": None, "query_type": "out_of_scope",
                 "expected_action": "out_of_scope", "template_family_id": "oos_1"}]

    def make(llm):
        return TextToPandas(frames, catalog, InlineRunner(frames), llm=llm, examples=examples, max_repairs=2)
    return make


def test_llm_full_repairs_after_execution_error(build, synthetic):
    llm = ScriptedLLM(reply("result = df['no_such_col'].sum()"), reply("result = df.revenue.sum()"))
    answer = build(llm).answer("Tổng doanh thu toàn bộ dữ liệu là bao nhiêu?", "llm_full")
    assert answer.action == "execute" and answer.attempts == 2
    assert answer.value == pytest.approx(synthetic["df"].revenue.sum())
    repair_turn = llm.calls[1]["messages"][-1]["content"]
    assert "no_such_col" in repair_turn                     # the execution error is fed back
    assert answer.llm_input_tokens == 200


def test_llm_schema_does_not_repair_and_unsafe_code_is_blocked(build):
    llm = ScriptedLLM(reply("import os\nresult = 1"))
    answer = build(llm).answer("bất kỳ", "llm_schema")
    assert answer.action == "error" and answer.attempts == 1
    assert "Cấu trúc không được phép" in answer.error


def test_llm_non_execute_actions_skip_execution(build):
    llm = ScriptedLLM(reply(action="out_of_scope", understood="Hỏi giá cổ phiếu"))
    answer = build(llm).answer("Giá HPG mai thế nào?", "llm_dict")
    assert answer.action == "out_of_scope" and answer.code == "" and answer.value is None


def test_prompt_variants_add_dictionary_and_examples(build):
    llm = ScriptedLLM(reply("result = 1"), reply("result = 1"), reply("result = 1"))
    t2p = build(llm)
    for method in ("llm_schema", "llm_dict", "llm_full"):
        t2p.answer("Doanh thu của HPG quý 1 năm 2024", method)
    schema_only, with_dict, full = llm.calls
    assert schema_only["system"] != with_dict["system"]            # dictionary added
    assert with_dict["system"] == full["system"]                   # same cached prefix
    assert "Ví dụ đã kiểm chứng" in full["messages"][0]["content"]
    assert "Ví dụ đã kiểm chứng" not in with_dict["messages"][0]["content"]


def test_hybrid_uses_llm_only_when_parser_is_not_confident(build):
    llm = ScriptedLLM(reply("result = df.revenue.max()"))
    t2p = build(llm)
    confident = t2p.answer("Doanh thu của HPG quý 1 năm 2024", "hybrid")
    assert confident.source == "rule" and not llm.calls
    fallback = t2p.answer("doanh thu bao nhiêu", "hybrid")         # parser asks to clarify
    assert fallback.source == "llm" and fallback.action == "execute" and len(llm.calls) == 1


def test_hybrid_returns_rule_answer_when_credentials_are_missing(build):
    llm = ScriptedLLM(LLMReply(False, error="Chưa cấu hình thông tin xác thực Claude (ant auth login)."))
    answer = build(llm).answer("doanh thu bao nhiêu", "hybrid")
    assert answer.source == "rule" and answer.action == "clarify"


# ---- ClaudeClient response handling, with an SDK-shaped fake client -------------------------

def response(content, stop_reason="end_turn"):
    usage = SimpleNamespace(input_tokens=50, output_tokens=10, cache_read_input_tokens=40)
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage, model="claude-opus-5-5")


def text(t):
    return SimpleNamespace(type="text", text=t)


class FakeSDK:
    def __init__(self, resp):
        self.kwargs = None
        create = self._create
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))
        self.messages = SimpleNamespace(create=create)
        self.resp = resp

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return self.resp


def client_with(resp, **kw):
    client = ClaudeClient(**kw)
    client._client = FakeSDK(resp)
    return client


def test_client_sends_schema_effort_cache_and_fallbacks():
    payload = reply("result = 1")
    client = client_with(response([text(json.dumps(payload))]), effort="low")
    out = client.complete_json("SYSTEM", [{"role": "user", "content": "q"}])
    assert out.ok and out.data == payload and out.cache_read_tokens == 40
    kwargs = client._client.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["output_config"]["effort"] == "low"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["fallbacks"] == "default" and kwargs["betas"] == ["server-side-fallback-2026-07-01"]


def test_client_reads_only_text_after_a_fallback_block():
    payload = reply("result = 2")
    content = [text('{"action": "exe'), SimpleNamespace(type="fallback"), text(json.dumps(payload))]
    out = client_with(response(content)).complete_json("S", [])
    assert out.ok and out.data == payload
    assert final_text([text("a"), text("b")]) == "ab"


@pytest.mark.parametrize("stop_reason, fragment", [("refusal", "từ chối"), ("max_tokens", "max_tokens")])
def test_client_reports_refusal_and_truncation(stop_reason, fragment):
    out = client_with(response([text("{")], stop_reason)).complete_json("S", [])
    assert not out.ok and fragment in out.error


def test_client_rejects_invalid_json():
    out = client_with(response([text("not json")])).complete_json("S", [])
    assert not out.ok and "JSON" in out.error
