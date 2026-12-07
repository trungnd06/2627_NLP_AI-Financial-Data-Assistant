"""Bounded in-memory conversation sessions, isolated by opaque per-tab identifiers."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from secrets import token_urlsafe
import threading
import time

from ..nlp.conversation import Memory, resolve, remember
from ..nlp.frame import QueryFrame


class ConversationCapacityError(RuntimeError):
    pass


@dataclass
class Session:
    memory: Memory = field(default_factory=Memory)
    lock: object = field(default_factory=threading.Lock)
    touched: float = 0
    users: int = 0
    turns: int = 0


class ConversationStore:
    def __init__(self, *, max_sessions=128, ttl_seconds=1800, clock=time.monotonic):
        if max_sessions < 1 or ttl_seconds <= 0:
            raise ValueError("Conversation capacity and TTL must be positive")
        self.max_sessions, self.ttl, self.clock = max_sessions, ttl_seconds, clock
        self._sessions, self._lock = OrderedDict(), threading.Lock()

    @contextmanager
    def open(self, conversation_id=None):
        with self._lock:
            now = self.clock()
            for key, value in list(self._sessions.items()):
                if not value.users and now - value.touched >= self.ttl:
                    del self._sessions[key]
            reset = bool(conversation_id and conversation_id not in self._sessions)
            if conversation_id not in self._sessions:
                if len(self._sessions) >= self.max_sessions:
                    victim = next((key for key, value in self._sessions.items() if not value.users), None)
                    if victim is None:
                        raise ConversationCapacityError("Các phiên đang bận. Bạn hãy thử lại sau.")
                    del self._sessions[victim]
                conversation_id = token_urlsafe(32)
                self._sessions[conversation_id] = Session(touched=now)
            session = self._sessions[conversation_id]
            session.users += 1  # Includes queued callers: busy sessions cannot be evicted.
            self._sessions.move_to_end(conversation_id)
        try:
            with session.lock:
                yield conversation_id, session, reset
        finally:
            with self._lock:
                session.users -= 1
                session.touched = self.clock()

    def delete(self, conversation_id):
        with self._lock:
            session = self._sessions.get(conversation_id)
            if session is None:
                return
            session.users += 1
        try:
            with session.lock:
                session.memory = Memory()
                with self._lock:
                    self._sessions.pop(conversation_id, None)
        finally:
            with self._lock:
                session.users -= 1


class ConversationalAssistant:
    def __init__(self, assistant, *, store=None):
        self.assistant = assistant
        self.store = store if store is not None else ConversationStore()

    def ask(self, question, method=None, *, conversation_id=None):
        started = time.perf_counter()
        with self.store.open(conversation_id) as (identifier, session, reset):
            resolution = resolve(question, session.memory, self.assistant.catalog)
            if resolution.clear:
                session.memory = Memory()
            if resolution.message:
                action = "explain" if resolution.social else "clarify"
                frame = QueryFrame(question, action=action)
                payload = {"question": question, "type": "knowledge" if resolution.social else "analytics",
                           "action": action, "method": method or "hybrid", "source": "conversation",
                           "frame": frame.to_dict(), "understood": "", "message": None if resolution.social else resolution.message,
                           "explanation": resolution.message if resolution.social else None,
                           "assumptions": [], "code": "", "result": None, "chart": None,
                           "llm_tokens": 0, "attempts": 0, "error": None}
            else:
                payload = self.assistant.ask(resolution.question, "rule_based" if resolution.result_scope else method)
            remember(session.memory, resolution, payload, self.assistant.catalog, turn=session.turns + 1)
            session.turns += 1
            payload["question"] = question
            payload["conversation"] = {"id": identifier, "turn": session.turns,
                                       "used_context": resolution.used, "inherited": resolution.inherited,
                                       "resolved_question": resolution.question if resolution.used else None,
                                       "reset": reset, "cleared": resolution.clear, "result_scope": resolution.result_scope}
            result_context = session.memory.result_context
            payload["conversation"]["result_available"] = bool(result_context and not result_context.reason)
            if reset:
                payload.setdefault("assumptions", []).append("Phiên trước đã kết thúc hoặc máy chủ khởi động lại; câu hỏi này dùng phiên mới.")
            payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            return payload
