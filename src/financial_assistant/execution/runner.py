"""Run validated Pandas code in a persistent, network-less worker process.

Isolation layers (Docker is optional and not assumed on student machines):

1. ``validate_code`` AST allow-list (no imports, dunders, I/O or dynamic evaluation).
2. A separate ``spawn`` process: API keys are removed from its environment, sockets are
   disabled, builtins are reduced to a safe subset and every call works on a *copy* of the
   frames, so generated code can never modify the snapshot used by other questions.
   pandas I/O methods are replaced and a PEP 578 audit hook refuses file writes and process
   creation, so even a method name assembled at run time (``df.apply("to_"+"pickle", ...)``)
   cannot touch the disk.
3. A wall-clock timeout: the worker is killed and restarted when code runs too long.
4. Results cross the process boundary as JSON-compatible primitives, never pickles.
5. One lock serializes request/reply exchanges and start/close/recovery for shared callers.
"""

from dataclasses import dataclass, field
import builtins as _builtins
import json
import math
import multiprocessing as mp
import os
import time
import threading

import numpy as np
import pandas as pd

from .validator import SAFE_BUILTINS, SAFE_CONVERSIONS, CodeValidationError, validate_code

MAX_RESULT_ROWS = 2000
SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


@dataclass
class ExecutionResult:
    ok: bool
    value: object = None              # DataFrame, Series or Python scalar
    error: str | None = None
    error_type: str | None = None     # validation | runtime | timeout | serialization
    elapsed_ms: float = 0.0
    truncated: bool = False
    meta: dict = field(default_factory=dict)


def _plain(value):
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (int, str)):
        return value
    if value is pd.NA or value is pd.NaT:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def encode_value(value) -> dict:
    """Serialize a Pandas result into a JSON-safe envelope."""
    if isinstance(value, pd.Series):
        name = value.name if value.name is not None else "value"
        index_name = value.index.name or "index"
        frame = value.rename(str(name)).reset_index()
        if index_name == "index" and isinstance(value.index, pd.RangeIndex):
            frame = frame.drop(columns="index")
        value = frame
    if isinstance(value, pd.DataFrame):
        frame = value
        if not isinstance(frame.index, pd.RangeIndex) or frame.index.name is not None:
            frame = frame.reset_index()
            if "index" in frame.columns and pd.api.types.is_integer_dtype(frame["index"]):
                frame = frame.drop(columns="index")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [" ".join(str(p) for p in col if str(p)) for col in frame.columns]
        truncated = len(frame) > MAX_RESULT_ROWS
        frame = frame.head(MAX_RESULT_ROWS)
        return {
            "kind": "table", "columns": [str(c) for c in frame.columns],
            "rows": [[_plain(v) for v in row] for row in frame.itertuples(index=False, name=None)],
            "truncated": truncated,
        }
    if isinstance(value, (list, tuple, set)):
        items = list(value)[:MAX_RESULT_ROWS]
        return {"kind": "table", "columns": ["value"], "rows": [[_plain(v)] for v in items],
                "truncated": len(value) > MAX_RESULT_ROWS}
    if isinstance(value, dict):
        return {"kind": "table", "columns": ["key", "value"],
                "rows": [[_plain(k), _plain(v)] for k, v in list(value.items())[:MAX_RESULT_ROWS]],
                "truncated": len(value) > MAX_RESULT_ROWS}
    return {"kind": "scalar", "value": _plain(value)}


def decode_value(envelope: dict):
    if envelope["kind"] == "table":
        return pd.DataFrame(envelope["rows"], columns=envelope["columns"])
    return envelope["value"]


# numpy/pandas C code imports lazily through the *calling* frame's builtins (e.g. ndarray.mean ->
# numpy._core._methods). Generated code cannot name __import__ (the validator rejects "_" names and "__"
# strings), so this hook only serves those internal imports, limited to the analytics stack.
INTERNAL_IMPORT_ROOTS = {"numpy", "pandas", "dateutil", "pytz", "tzdata", "math", "decimal", "numbers",
                         "datetime", "collections", "functools", "operator", "itertools", "warnings", "re"}


def _internal_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.partition(".")[0] not in INTERNAL_IMPORT_ROOTS:
        raise ImportError(f"Import of {name!r} is not allowed in the sandbox.")
    return _builtins.__import__(name, globals, locals, fromlist, level)


def _restricted_builtins():
    allowed = {name: getattr(_builtins, name) for name in SAFE_BUILTINS
               if hasattr(_builtins, name)}
    allowed["__import__"] = _internal_import
    return allowed


def _execute(code: str, frames: dict) -> dict:
    started = time.perf_counter()
    try:
        tree = validate_code(code)
    except CodeValidationError as exc:
        return {"ok": False, "error": str(exc), "error_type": "validation",
                "elapsed_ms": (time.perf_counter() - started) * 1000}
    namespace = {"__builtins__": _restricted_builtins(), "pd": pd, "np": np}
    namespace.update({name: frame.copy(deep=True) for name, frame in frames.items()})
    try:
        exec(compile(tree, "<generated>", "exec"), namespace)  # noqa: S102 - validated above
        envelope = encode_value(namespace["result"])
        json.dumps(envelope, allow_nan=False)
        return {"ok": True, "envelope": envelope,
                "elapsed_ms": (time.perf_counter() - started) * 1000}
    except Exception as exc:  # noqa: BLE001 - every failure is reported to the caller
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:800],
                "error_type": "runtime", "elapsed_ms": (time.perf_counter() - started) * 1000}


def _disable_network():
    import socket

    class _Blocked(socket.socket):
        def __init__(self, *args, **kwargs):
            raise PermissionError("Network access is disabled in the sandbox.")

    socket.socket = _Blocked
    socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(
        PermissionError("Network access is disabled in the sandbox."))


def _blocked_io(*args, **kwargs):
    raise PermissionError("File I/O is disabled in the sandbox.")


def _disable_pandas_io():
    """Replace every pandas I/O method in the worker, whatever way it is reached (attribute or the string
    dispatch of apply/agg/transform, including names built at run time)."""
    classes = [pd.DataFrame, pd.Series, pd.Index]
    try:
        from pandas.io.formats.style import Styler   # needs jinja2; without it df.style cannot run at all
        classes.append(Styler)
    except ImportError:
        pass
    for cls in classes:
        for name in dir(cls):
            if (name.startswith("to_") and name not in SAFE_CONVERSIONS) or name in ("eval", "query", "pipe"):
                try:
                    setattr(cls, name, _blocked_io)
                except (AttributeError, TypeError):
                    pass


# Audit events that change the file system or start processes (PEP 578); raised from C code too.
BLOCKED_AUDIT_EVENTS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
                        "os.link", "os.symlink", "os.utime", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
                        "os.startfile", "os.kill", "os.fork", "subprocess.Popen", "shutil.", "socket.connect",
                        "socket.bind", "urllib.Request", "webbrowser.open")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _sandbox_audit(event: str, args):
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & _WRITE_FLAGS):
            raise PermissionError("Writing files is disabled in the sandbox.")
    elif event.startswith(BLOCKED_AUDIT_EVENTS):
        raise PermissionError(f"{event} is disabled in the sandbox.")


def harden_process():
    """Irreversible hardening of the current process; only ever called in the dedicated worker."""
    for key in list(os.environ):
        if any(marker in key.upper() for marker in SECRET_MARKERS):
            os.environ.pop(key, None)
    _disable_network()
    _disable_pandas_io()
    import sys

    sys.addaudithook(_sandbox_audit)


def _worker(connection, frames):
    harden_process()
    while True:
        try:
            message = connection.recv()
        except EOFError:
            return
        if message is None:
            return
        connection.send(_execute(message, frames))


class SandboxRunner:
    """One worker shared safely by request threads.

    A lock owns the entire request/reply exchange AND worker lifecycle. Waiting
    callers cannot consume another request's reply, close its pipe or replace
    its worker during timeout recovery. Requests execute serially per runner;
    ``timeout`` applies to the worker response, excluding time waiting for the lock.
    """

    def __init__(self, frames: dict, timeout: float = 10.0):
        self.frames = {name: frame for name, frame in frames.items()}
        self.timeout = timeout
        self._context = mp.get_context("spawn")
        self._process = None
        self._connection = None
        self._lock = threading.Lock()

    def _stop_locked(self, *, graceful: bool):
        """Dispose of both IPC endpoints and process state; caller owns _lock."""
        process, connection = self._process, self._connection
        self._process = self._connection = None
        try:
            if process is not None:
                try:
                    if graceful and process.is_alive() and connection is not None:
                        try:
                            connection.send(None)
                        except (OSError, ValueError):
                            pass
                    if graceful:
                        process.join(timeout=2)
                    if process.is_alive():
                        process.kill()
                    process.join(timeout=2)
                finally:
                    # Process.close releases the OS handle after the worker exits.
                    if not process.is_alive():
                        process.close()
        finally:
            if connection is not None:
                connection.close()

    def _start_locked(self):
        """Create at most one worker, including simultaneous first requests."""
        if self._process is not None and self._process.is_alive():
            return
        self._stop_locked(graceful=False)
        parent, child = self._context.Pipe()
        process = None
        try:
            process = self._context.Process(target=_worker, args=(child, self.frames), daemon=True)
            process.start()
        except BaseException:
            parent.close()
            if process is not None:
                if process.pid is not None:
                    if process.is_alive():
                        process.kill()
                    process.join(timeout=2)
                process.close()
            raise
        finally:
            # The child owns its copy after spawn; retaining it here masks EOF.
            child.close()
        self._process, self._connection = process, parent

    def start(self):
        with self._lock:
            self._start_locked()
        return self

    def close(self):
        # An in-flight request finishes (or times out) before shutdown touches IPC.
        with self._lock:
            self._stop_locked(graceful=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def run(self, code: str) -> ExecutionResult:
        started = time.perf_counter()
        try:
            validate_code(code)
        except CodeValidationError as exc:
            return ExecutionResult(False, error=str(exc), error_type="validation")
        with self._lock:
            try:
                self._start_locked()
                self._connection.send(code)
                if not self._connection.poll(self.timeout):
                    # Discard the whole pipe: no late reply can reach a queued caller.
                    self._stop_locked(graceful=False)
                    return ExecutionResult(False, error=f"Quá thời gian {self.timeout:g}s.", error_type="timeout",
                                           elapsed_ms=(time.perf_counter() - started) * 1000)
                reply = self._connection.recv()
            except (EOFError, OSError, ValueError, RuntimeError):
                self._stop_locked(graceful=False)
                return ExecutionResult(False, error="Tiến trình thực thi dừng bất thường.", error_type="runtime",
                                       elapsed_ms=(time.perf_counter() - started) * 1000)
            except BaseException:
                # Also invalidate an interrupted exchange (e.g. KeyboardInterrupt),
                # otherwise its unread reply could be mistaken for the next request.
                self._stop_locked(graceful=False)
                raise
            if not reply["ok"]:
                return ExecutionResult(False, error=reply["error"], error_type=reply["error_type"],
                                       elapsed_ms=reply["elapsed_ms"])
            envelope = reply["envelope"]
            return ExecutionResult(True, value=decode_value(envelope), elapsed_ms=reply["elapsed_ms"],
                                   truncated=bool(envelope.get("truncated")), meta={"envelope": envelope})


def run_inline(code: str, frames: dict) -> ExecutionResult:
    """Same validation/serialization without process isolation; for tests and gold building."""
    reply = _execute(code, frames)
    if not reply["ok"]:
        return ExecutionResult(False, error=reply["error"], error_type=reply["error_type"],
                               elapsed_ms=reply["elapsed_ms"])
    envelope = reply["envelope"]
    return ExecutionResult(True, value=decode_value(envelope), elapsed_ms=reply["elapsed_ms"],
                           truncated=bool(envelope.get("truncated")), meta={"envelope": envelope})
