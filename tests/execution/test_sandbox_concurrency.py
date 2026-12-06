"""Regressions for shared FastAPI worker ownership, recovery and shutdown."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import patch

import pandas as pd
import pytest

from financial_assistant.execution import SandboxRunner


def test_simultaneous_first_requests_start_one_worker_and_match_replies():
    runner = SandboxRunner({"df": pd.DataFrame({"value": [10, 20]})}, timeout=10)
    barrier = Barrier(8)
    created = []
    factory = runner._context.Process

    def create(*args, **kwargs):
        process = factory(*args, **kwargs)
        created.append(process)
        return process

    def ask(index):
        if index < 8:
            barrier.wait(timeout=15)
        result = runner.run(f"result = {index}")
        return index, result

    try:
        with patch.object(runner._context, "Process", side_effect=create):
            with ThreadPoolExecutor(max_workers=8) as pool:
                answers = list(pool.map(ask, range(64)))
        assert len(created) == 1
        for index, answer in answers:
            assert answer.ok, answer.error
            assert answer.value == index, f"Request {index} received {answer.value}"
    finally:
        runner.close()
    assert runner._process is None and runner._connection is None


def test_concurrent_tables_remain_associated_with_the_request_and_cannot_mutate_source():
    frame = pd.DataFrame({"value": [10, 20, 30]})
    with SandboxRunner({"df": frame}, timeout=10) as runner:
        def ask(index):
            result = runner.run(f"df['request_id'] = {index}\nresult = df[['request_id', 'value']]")
            return index, result
        with ThreadPoolExecutor(max_workers=6) as pool:
            answers = list(pool.map(ask, range(36)))
        for index, answer in answers:
            assert answer.ok, answer.error
            assert answer.value.request_id.tolist() == [index] * 3
            assert answer.value.value.tolist() == [10, 20, 30]
        assert "request_id" not in frame.columns


def test_timeout_restarts_before_queued_requests_and_closes_the_old_pipe():
    sent = Event()
    with SandboxRunner({"df": pd.DataFrame({"value": [1, 2]})}, timeout=2) as runner:
        assert runner.run("result = 0").ok  # warm worker before exercising execution timeout
        old_connection, old_pid = runner._connection, runner._process.pid
        original_send = old_connection.send

        def send(code):
            original_send(code)
            if isinstance(code, str) and "10 ** 12" in code:
                sent.set()

        with patch.object(old_connection, "send", side_effect=send):
            with ThreadPoolExecutor(max_workers=4) as pool:
                slow = pool.submit(runner.run, "result = sum(range(10 ** 12))")
                assert sent.wait(timeout=10)
                pending = [(i, pool.submit(runner.run, f"result = {i}")) for i in (41, 42, 43)]
                answer = slow.result(timeout=15)
                assert not answer.ok and answer.error_type == "timeout"
                for expected, future in pending:
                    recovered = future.result(timeout=15)
                    assert recovered.ok and recovered.value == expected, recovered.error
        assert old_connection.closed
        assert runner._process.pid != old_pid


def test_close_waits_for_current_exchange_and_releases_handles():
    received, release, close_started, closed = Event(), Event(), Event(), Event()
    runner = SandboxRunner({"df": pd.DataFrame({"value": [1]})}, timeout=5)
    try:
        assert runner.run("result = 0").ok
        connection = runner._connection
        original_recv = connection.recv

        def recv():
            received.set()
            assert release.wait(timeout=10)
            return original_recv()

        def close():
            close_started.set()
            runner.close()
            closed.set()

        with patch.object(connection, "recv", side_effect=recv):
            with ThreadPoolExecutor(max_workers=2) as pool:
                answer = pool.submit(runner.run, "result = 77")
                try:
                    assert received.wait(timeout=10)
                    shutdown = pool.submit(close)
                    assert close_started.wait(timeout=5)
                    assert not closed.wait(timeout=0.1)
                finally:
                    release.set()
                result = answer.result(timeout=10)
                shutdown.result(timeout=10)
                assert result.ok and result.value == 77
        assert connection.closed
        assert runner._process is None and runner._connection is None
        runner.close()  # idempotent; an explicitly reused runner may start again
        assert runner.run("result = 88").value == 88
    finally:
        release.set()
        runner.close()


@pytest.mark.parametrize("operation,error", [
    ("send", BrokenPipeError("synthetic failed send")),
    ("poll", OSError("synthetic failed poll")),
    ("recv", EOFError("synthetic failed receive")),
])
def test_failed_ipc_discards_the_exchange_and_next_request_recovers(operation, error):
    with SandboxRunner({"df": pd.DataFrame({"value": [1]})}, timeout=5) as runner:
        assert runner.run("result = 0").ok
        connection = runner._connection
        with patch.object(connection, operation, side_effect=error):
            failed = runner.run("result = 99")
        assert not failed.ok and failed.error_type == "runtime"
        assert connection.closed
        assert runner._process is None and runner._connection is None
        recovered = runner.run("result = 123")
        assert recovered.ok and recovered.value == 123


def test_interrupt_cannot_leave_a_reply_for_the_next_request():
    with SandboxRunner({"df": pd.DataFrame({"value": [1]})}, timeout=5) as runner:
        assert runner.run("result = 0").ok
        connection = runner._connection
        with patch.object(connection, "recv", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                runner.run("result = 99")
        assert connection.closed
        recovered = runner.run("result = 456")
        assert recovered.ok and recovered.value == 456


def test_dead_worker_is_reaped_and_replaced_before_the_next_request():
    with SandboxRunner({"df": pd.DataFrame({"value": [1]})}, timeout=5) as runner:
        assert runner.run("result = 0").ok
        process, connection = runner._process, runner._connection
        old_pid = process.pid
        process.kill()
        process.join(timeout=5)
        result = runner.run("result = 321")
        assert result.ok and result.value == 321
        assert connection.closed and runner._process.pid != old_pid


@pytest.mark.parametrize("stage", ["construct", "start"])
def test_worker_start_failure_closes_both_pipe_ends_and_allows_retry(stage):
    runner = SandboxRunner({"df": pd.DataFrame({"value": [1]})}, timeout=5)
    pipe_factory, process_factory = runner._context.Pipe, runner._context.Process
    ends = []

    def pipe():
        pair = pipe_factory()
        ends.extend(pair)
        return pair

    def process(*args, **kwargs):
        if stage == "construct":
            raise OSError("synthetic process construction failure")
        child = process_factory(*args, **kwargs)
        child.start = lambda: (_ for _ in ()).throw(OSError("synthetic spawn failure"))
        return child

    try:
        with patch.object(runner._context, "Pipe", side_effect=pipe), \
             patch.object(runner._context, "Process", side_effect=process):
            failed = runner.run("result = 12")
        assert not failed.ok and failed.error_type == "runtime"
        assert len(ends) == 2 and all(end.closed for end in ends)
        assert runner._process is None and runner._connection is None
        assert runner.run("result = 34").value == 34
    finally:
        runner.close()
