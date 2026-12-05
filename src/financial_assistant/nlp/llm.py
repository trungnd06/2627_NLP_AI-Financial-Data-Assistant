"""LLM clients for Text-to-Pandas with structured JSON output: Claude (Anthropic SDK) or Gemini (REST).

Credentials come from the environment only: Claude via the SDK (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN
or an ``ant auth login`` profile), Gemini via GEMINI_API_KEYS (comma-separated), GEMINI_API_KEY or
GOOGLE_API_KEY, optionally read from the git-ignored ``.env`` by ``load_local_env``. Keys are never written
to notebooks, logs, caches or the sandbox.
"""

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from .prompts import OUTPUT_SCHEMA

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Error texts that must stop a whole evaluation run (no point in sending the remaining questions).
FATAL_MARKERS = ("xác thực", "hết hạn mức")


@dataclass
class LLMReply:
    ok: bool
    data: dict = field(default_factory=dict)
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0
    model: str | None = None
    cached: bool = False


def load_local_env(root) -> list[str]:
    """Read ``<root>/.env`` (git-ignored) into os.environ without overriding variables already set.

    Minimal KEY=VALUE parser (no python-dotenv dependency). Returns the names loaded, never the values.
    """
    path = Path(root) / ".env"
    loaded = []
    if not path.is_file():
        return loaded
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip().removeprefix("export ").strip(), value.strip().strip('"').strip("'")
        if name and value and not os.environ.get(name):
            os.environ[name] = value
            loaded.append(name)
    return loaded


def gemini_keys() -> list[str]:
    """All configured Gemini keys, in order: GEMINI_API_KEYS (comma-separated), GEMINI_API_KEY, GOOGLE_API_KEY."""
    raw = [*os.environ.get("GEMINI_API_KEYS", "").split(","), os.environ.get("GEMINI_API_KEY", ""),
           os.environ.get("GOOGLE_API_KEY", "")]
    return list(dict.fromkeys(k.strip() for k in raw if k and k.strip()))


def credentials_present(provider: str = "claude") -> bool:
    if provider == "gemini":
        return bool(gemini_keys())
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    home = os.path.expanduser("~")
    return any(os.path.isdir(os.path.join(home, p)) for p in (".config/anthropic", "AppData/Roaming/anthropic"))


def llm_settings(nlp_config: dict) -> tuple[str, str]:
    """(provider, model) from the ``nlp`` block of configs/app.yaml."""
    provider = nlp_config.get("llm_provider", "claude")
    models = nlp_config.get("llm_models") or {}
    default = DEFAULT_GEMINI_MODEL if provider == "gemini" else DEFAULT_MODEL
    return provider, models.get(provider) or nlp_config.get("llm_model") or default


def make_llm(nlp_config: dict, cache_dir=None):
    """The configured client, or None when its credentials are absent (the assistant then uses rules)."""
    provider, model = llm_settings(nlp_config)
    if not credentials_present(provider):
        return None
    if provider == "gemini":
        return GeminiClient(model, cache_dir=cache_dir,
                            min_interval=float(nlp_config.get("gemini_min_interval_seconds", 4.5)))
    if provider == "claude":
        return ClaudeClient(model, nlp_config.get("llm_effort", "low"))
    raise ValueError(f"Unknown llm_provider {provider!r} (claude | gemini)")


def final_text(content) -> str:
    """Text written by the model that finished the turn.

    With server-side fallbacks, a model that declines mid-answer leaves its partial text before a
    ``fallback`` block; only the text after the last such block belongs to the final answer.
    """
    blocks = list(content or [])
    last_fallback = max((i for i, b in enumerate(blocks) if getattr(b, "type", None) == "fallback"), default=-1)
    return "".join(b.text for b in blocks[last_fallback + 1:] if getattr(b, "type", None) == "text")


class ClaudeClient:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", max_tokens: int = 8000,
                 use_fallbacks: bool = True, timeout: float = 120.0):
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.use_fallbacks, self.timeout = use_fallbacks, timeout
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=self.timeout)
        return self._client

    def complete_json(self, system: str, messages: list[dict]) -> LLMReply:
        import anthropic

        started = time.perf_counter()
        params = dict(
            model=self.model, max_tokens=self.max_tokens,
            # Stable schema/rules prefix: cache it across questions.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        try:
            if self.use_fallbacks:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
            else:
                response = self.client.messages.create(**params)
        except TypeError as exc:  # the SDK raises TypeError when no credential source resolves
            if "authentication" not in str(exc).lower():
                raise
            return LLMReply(False, error="Chưa cấu hình thông tin xác thực Claude (ant auth login hoặc ANTHROPIC_API_KEY).")
        except anthropic.AuthenticationError:
            return LLMReply(False, error="Chưa cấu hình thông tin xác thực Claude (ant auth login hoặc ANTHROPIC_API_KEY).")
        except anthropic.RateLimitError:
            return LLMReply(False, error="Claude API đang giới hạn tốc độ; thử lại sau.")
        except anthropic.BadRequestError as exc:
            return LLMReply(False, error=f"Yêu cầu không hợp lệ: {exc.message}"[:400])
        except anthropic.APIStatusError as exc:
            return LLMReply(False, error=f"Lỗi Claude API {exc.status_code}.")
        except anthropic.APIConnectionError:
            return LLMReply(False, error="Không kết nối được Claude API.")
        latency = (time.perf_counter() - started) * 1000
        usage = response.usage
        meta = dict(input_tokens=usage.input_tokens or 0, output_tokens=usage.output_tokens or 0,
                    cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                    latency_ms=latency, model=response.model)
        if response.stop_reason == "refusal":
            return LLMReply(False, error="Mô hình từ chối yêu cầu.", **meta)
        if response.stop_reason == "max_tokens":
            return LLMReply(False, error="Phản hồi bị cắt do vượt max_tokens.", **meta)
        text = final_text(response.content)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return LLMReply(False, error="Phản hồi không phải JSON hợp lệ.", **meta)
        return LLMReply(True, data=data, **meta)


def _retry_seconds(error: dict) -> float | None:
    for detail in error.get("details", []):
        delay = detail.get("retryDelay")
        if delay:
            m = re.fullmatch(r"([\d.]+)s", str(delay))
            if m:
                return float(m.group(1))
    return None


def _daily_quota(error: dict) -> bool:
    text = json.dumps(error.get("details", []))
    return "PerDay" in text or "per day" in error.get("message", "").lower()


class GeminiClient:
    """Gemini ``generateContent`` over REST with a JSON-schema response (``responseJsonSchema``).

    Free-tier friendly: answers are cached on disk by request content (re-runs and resumed runs cost no
    quota), calls are spaced by ``min_interval`` seconds, per-minute 429s are retried after the delay the
    API suggests. With several keys (GEMINI_API_KEYS) a key whose daily quota is exhausted, or that is
    rejected, is skipped for the rest of the session; when none is left the error is fatal so evaluation
    stops cleanly. Free-tier quotas are per Google Cloud project: keys of the same project share one quota.
    """

    def __init__(self, model: str = DEFAULT_GEMINI_MODEL, *, timeout: float = 120.0, cache_dir=None,
                 min_interval: float = 4.5, max_retries: int = 4, temperature: float = 0.0,
                 transport=None, sleep=time.sleep):
        self.model, self.timeout, self.temperature = model, timeout, temperature
        self.cache_dir = Path(cache_dir) / model if cache_dir else None
        self.min_interval, self.max_retries = min_interval, max_retries
        self._transport = transport or self._post
        self._sleep, self._last_call = sleep, 0.0
        self._keys, self._key_index = gemini_keys(), 0

    def _next_key(self) -> bool:
        """Move to the next configured key; False when none is left."""
        self._key_index += 1
        return self._key_index < len(self._keys)

    def _post(self, body: dict, key: str) -> dict:
        request = urllib.request.Request(GEMINI_URL.format(model=self.model), json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _body(self, system: str, messages: list[dict]) -> dict:
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages]
        return {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": OUTPUT_SCHEMA,
                                     "temperature": self.temperature}}

    def _cache_path(self, body: dict) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps([self.model, body], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def complete_json(self, system: str, messages: list[dict]) -> LLMReply:
        body = self._body(system, messages)
        path = self._cache_path(body)
        if path is not None and path.is_file():
            stored = json.loads(path.read_text(encoding="utf-8"))
            return LLMReply(True, data=stored["data"], input_tokens=stored["input_tokens"],
                            output_tokens=stored["output_tokens"], latency_ms=stored["latency_ms"],
                            model=stored["model"], cached=True)
        started = time.perf_counter()
        attempt = 0
        while True:
            if self._key_index >= len(self._keys):
                return LLMReply(False, error=("Gemini đã hết hạn mức miễn phí trong ngày trên mọi khóa; chạy lại sau "
                                              "(câu đã trả lời được lưu đệm, không tốn lượt lại).") if self._keys
                                else "Chưa cấu hình thông tin xác thực Gemini (GEMINI_API_KEY).")
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()
            try:
                response = self._transport(body, self._keys[self._key_index])
                break
            except urllib.error.HTTPError as exc:
                try:
                    error = json.loads(exc.read().decode("utf-8")).get("error", {})
                except (ValueError, AttributeError):
                    error = {}
                if exc.code in (401, 403) or (exc.code == 400 and "API key" in error.get("message", "")):
                    if self._next_key():
                        continue
                    return LLMReply(False, error="Khóa Gemini không hợp lệ hoặc không có quyền (lỗi xác thực).")
                if exc.code == 429 and _daily_quota(error):
                    self._next_key()
                    continue                      # next key, or the fatal message at the top of the loop
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(_retry_seconds(error) or min(60.0, 5.0 * 2 ** attempt))
                    attempt += 1
                    continue
                if exc.code == 400:
                    return LLMReply(False, error=f"Yêu cầu không hợp lệ: {error.get('message', '')}"[:400])
                return LLMReply(False, error=f"Lỗi Gemini API {exc.code}.")
            except (urllib.error.URLError, TimeoutError):
                if attempt < self.max_retries:
                    self._sleep(min(60.0, 5.0 * 2 ** attempt))
                    attempt += 1
                    continue
                return LLMReply(False, error="Không kết nối được Gemini API.")
        latency = (time.perf_counter() - started) * 1000
        usage = response.get("usageMetadata", {})
        meta = dict(input_tokens=usage.get("promptTokenCount", 0) or 0,
                    output_tokens=(usage.get("candidatesTokenCount", 0) or 0) + (usage.get("thoughtsTokenCount", 0) or 0),
                    cache_read_tokens=usage.get("cachedContentTokenCount", 0) or 0,
                    latency_ms=latency, model=response.get("modelVersion", self.model))
        candidates = response.get("candidates") or []
        if not candidates:
            reason = (response.get("promptFeedback") or {}).get("blockReason", "không có ứng viên")
            return LLMReply(False, error=f"Gemini không trả lời ({reason}).", **meta)
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        if finish == "MAX_TOKENS":
            return LLMReply(False, error="Phản hồi bị cắt do vượt giới hạn token.", **meta)
        if finish not in (None, "STOP"):
            return LLMReply(False, error=f"Mô hình từ chối hoặc dừng ({finish}).", **meta)
        text = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []) if not p.get("thought"))
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return LLMReply(False, error="Phản hồi không phải JSON hợp lệ.", **meta)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"data": data, "input_tokens": meta["input_tokens"],
                                        "output_tokens": meta["output_tokens"], "latency_ms": latency,
                                        "model": meta["model"]}, ensure_ascii=False), encoding="utf-8")
        return LLMReply(True, data=data, **meta)
