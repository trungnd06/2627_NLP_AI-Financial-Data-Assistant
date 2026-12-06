"""GeminiClient behaviour with a fake transport: no network, no real keys."""

import io
import json
import urllib.error

import pytest

from financial_assistant.nlp import llm
from financial_assistant.nlp.llm import FATAL_MARKERS, GeminiClient, gemini_keys, llm_settings, load_local_env, make_llm

KEY_VARS = ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY")
ANSWER = {"action": "execute", "code": "result = df.head()"}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)


def ok_response(data=ANSWER, finish="STOP"):
    return {"candidates": [{"finishReason": finish, "content": {"parts": [
                {"text": "thinking...", "thought": True}, {"text": json.dumps(data)}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 5},
            "modelVersion": "gemini-test-001"}


def http_error(code, message="", details=()):
    payload = json.dumps({"error": {"code": code, "message": message, "details": list(details)}}).encode()
    return urllib.error.HTTPError("https://example.invalid", code, message, {}, io.BytesIO(payload))


DAILY = {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}
MINUTE = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"}


class FakeTransport:
    """Pops one scripted outcome per call (a dict response or an exception) and records the key used."""

    def __init__(self, *outcomes):
        self.outcomes, self.keys, self.bodies = list(outcomes), [], []

    def __call__(self, body, key):
        self.keys.append(key)
        self.bodies.append(body)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client(monkeypatch, transport, keys="k1,k2", **kw):
    monkeypatch.setenv("GEMINI_API_KEYS", keys)
    sleeps = []
    c = GeminiClient("gemini-test", transport=transport, sleep=sleeps.append, min_interval=0, **kw)
    return c, sleeps


def ask(c):
    return c.complete_json("system rules", [{"role": "user", "content": "câu hỏi"},
                                            {"role": "assistant", "content": "{}"},
                                            {"role": "user", "content": "sửa lại"}])


def test_parses_json_and_usage(monkeypatch):
    t = FakeTransport(ok_response())
    c, _ = client(monkeypatch, t)
    reply = ask(c)
    assert reply.ok and reply.data == ANSWER and not reply.cached
    assert (reply.input_tokens, reply.output_tokens, reply.model) == (100, 25, "gemini-test-001")
    body = t.bodies[0]
    assert [m["role"] for m in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["temperature"] == 0.0


def test_cache_hit_costs_no_call(monkeypatch, tmp_path):
    t = FakeTransport(ok_response())
    c, _ = client(monkeypatch, t, cache_dir=tmp_path)
    first, second = ask(c), ask(c)
    assert first.ok and second.ok and second.cached and second.data == ANSWER
    assert len(t.keys) == 1
    stored = next((tmp_path / "gemini-test").glob("*.json")).read_text(encoding="utf-8")
    assert "k1" not in stored and "k2" not in stored          # keys never reach the cache


def test_daily_quota_rotates_then_is_fatal(monkeypatch):
    t = FakeTransport(http_error(429, "quota", [DAILY]), ok_response(),
                      http_error(429, "quota", [DAILY]))
    c, _ = client(monkeypatch, t)
    assert ask(c).ok and t.keys == ["k1", "k2"]
    reply = ask(c)
    assert not reply.ok and any(m in reply.error for m in FATAL_MARKERS)
    assert t.keys == ["k1", "k2", "k2"] and "k2" not in reply.error
    assert not ask(c).ok and len(t.keys) == 3                 # exhausted keys are not retried


def test_rejected_key_rotates(monkeypatch):
    t = FakeTransport(http_error(400, "API key not valid. Please pass a valid API key."), ok_response())
    c, _ = client(monkeypatch, t)
    assert ask(c).ok and t.keys == ["k1", "k2"]


def test_all_keys_rejected_is_auth_error(monkeypatch):
    t = FakeTransport(http_error(403, "denied"))
    c, _ = client(monkeypatch, t, keys="only")
    reply = ask(c)
    assert not reply.ok and "xác thực" in reply.error


def test_per_minute_limit_waits_suggested_delay(monkeypatch):
    t = FakeTransport(http_error(429, "rate", [MINUTE]), http_error(503, "busy"), ok_response())
    c, sleeps = client(monkeypatch, t)
    assert ask(c).ok
    assert sleeps == [7.0, 10.0]                              # retryDelay, then backoff 5*2**1
    assert t.keys == ["k1", "k1", "k1"]                       # transient errors keep the key


def test_retries_are_bounded(monkeypatch):
    t = FakeTransport(*[http_error(503, "busy")] * 3)
    c, _ = client(monkeypatch, t, max_retries=2)
    reply = ask(c)
    assert not reply.ok and reply.error == "Lỗi Gemini API 503." and len(t.keys) == 3


def test_connection_error(monkeypatch):
    t = FakeTransport(urllib.error.URLError("offline"))
    c, _ = client(monkeypatch, t, max_retries=0)
    assert ask(c).error == "Không kết nối được Gemini API."


@pytest.mark.parametrize("response,fragment", [
    (ok_response(finish="MAX_TOKENS"), "token"),
    (ok_response(finish="SAFETY"), "SAFETY"),
    ({"candidates": [], "promptFeedback": {"blockReason": "OTHER"}}, "OTHER"),
    ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "not json"}]}}]}, "JSON"),
])
def test_unusable_answers(monkeypatch, tmp_path, response, fragment):
    c, _ = client(monkeypatch, FakeTransport(response), cache_dir=tmp_path)
    reply = ask(c)
    assert not reply.ok and fragment in reply.error
    assert not any(tmp_path.rglob("*.json"))                  # failures are not cached


def test_no_keys_message(monkeypatch):
    c = GeminiClient("gemini-test", transport=FakeTransport(), sleep=lambda s: None)
    assert "GEMINI_API_KEY" in ask(c).error


def test_gemini_keys_order_and_dedup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEYS", " a , b,,a ")
    monkeypatch.setenv("GEMINI_API_KEY", "b")
    monkeypatch.setenv("GOOGLE_API_KEY", "c")
    assert gemini_keys() == ["a", "b", "c"]


def test_load_local_env_does_not_override(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("# comment\nGEMINI_API_KEYS=\"x,y\"\nexport GEMINI_API_KEY=z\nEMPTY=\n",
                                   encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "already-set")
    monkeypatch.delenv("EMPTY", raising=False)
    assert load_local_env(tmp_path) == ["GEMINI_API_KEYS"]
    assert gemini_keys() == ["x", "y", "already-set"]
    assert load_local_env(tmp_path / "missing") == []


def test_settings_and_factory(monkeypatch, tmp_path):
    nlp = {"llm_provider": "gemini", "llm_models": {"gemini": "gemini-x"},
           "gemini_min_interval_seconds": 2}
    assert llm_settings(nlp) == ("gemini", "gemini-x")
    assert llm_settings({}) == ("gemini", llm.DEFAULT_GEMINI_MODEL)
    assert make_llm(nlp) is None                              # no key -> rule-based fallback
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    g = make_llm(nlp, cache_dir=tmp_path)
    assert isinstance(g, GeminiClient) and g.min_interval == 2 and g.cache_dir == tmp_path / "gemini-x"
    with pytest.raises(ValueError):
        make_llm({"llm_provider": "other"})


def test_default_factory_uses_gemini_and_environment_key(monkeypatch):
    assert make_llm({}) is None
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    result = make_llm({})
    assert isinstance(result, GeminiClient) and result.model == llm.DEFAULT_GEMINI_MODEL
    assert llm.credentials_present()
    assert llm_settings({"llm_model": "gemini-custom"}) == ("gemini", "gemini-custom")


def test_unsupported_provider_is_rejected_without_credentials():
    with pytest.raises(ValueError, match="Gemini"):
        make_llm({"llm_provider": "unsupported"})


def test_gemini_transport_integrates_with_text_to_pandas(monkeypatch, synthetic):
    from financial_assistant.execution import run_inline
    from financial_assistant.nlp.generator import TextToPandas
    from financial_assistant.nlp.schema_linking.catalog import Catalog

    class Runner:
        def run(self, code):
            return run_inline(code, {"df": synthetic["df"], "dfy": synthetic["dfy"]})

    payload = {"action": "execute", "code": "result = df[df.ticker == 'HPG'].revenue.sum()",
               "understood": "Tổng doanh thu HPG", "assumptions": [], "message": ""}
    transport = FakeTransport(ok_response(data=payload))
    gemini, _ = client(monkeypatch, transport)
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    catalog = Catalog.from_frames(synthetic["df"], synthetic["companies"])
    answer = TextToPandas(frames, catalog, Runner(), llm=gemini).answer("Tổng doanh thu HPG", "llm_full")
    assert answer.action == "execute" and answer.source == "llm"
    assert answer.value == pytest.approx(synthetic["df"].loc[lambda d: d.ticker == "HPG", "revenue"].sum())
    assert len(transport.keys) == 1 and answer.llm_input_tokens == 100
