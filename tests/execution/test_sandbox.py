import pytest

from financial_assistant.execution import CodeValidationError, SandboxRunner, run_inline, validate_code


@pytest.mark.parametrize("code", [
    "import os\nresult = 1",
    "result = open('x').read()",
    "result = df.__class__",
    "result = getattr(df, 'shape')",
    "result = df.to_csv('leak.csv')",
    "result = pd.read_csv('a.csv')",
    "result = df.query('revenue > 0')",
    "result = eval('1+1')",
    "x = 1",                                   # result never assigned
    "result = '__import__'",
    "def f():\n    return 1\nresult = f()",    # function definitions are not allowed
    "while True:\n    pass\nresult = 1",
    "result = _secret",
])
def test_validator_rejects_unsafe_code(code):
    with pytest.raises(CodeValidationError):
        validate_code(code)


def test_validator_accepts_pandas_code():
    validate_code("s = df[df.year == 2024]\nresult = s.groupby('ticker').revenue.sum().sort_values().head(3)")


def test_run_inline_returns_table_and_does_not_mutate(synthetic):
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    before = synthetic["df"].revenue.sum()
    res = run_inline("df['revenue'] = 0\nresult = df.groupby('ticker').revenue.sum()", frames)
    assert res.ok
    assert res.meta["envelope"]["kind"] == "table"
    assert synthetic["df"].revenue.sum() == before


def test_runtime_error_is_reported(synthetic):
    res = run_inline("result = df['no_such_column'].sum()", {"df": synthetic["df"]})
    assert not res.ok and res.error_type == "runtime"


def test_sandbox_worker_timeout_and_recovery(synthetic):
    with SandboxRunner({"df": synthetic["df"].head(5)}, timeout=2) as runner:
        slow = runner.run("result = sum(range(10 ** 12))")
        assert not slow.ok and slow.error_type == "timeout"
        again = runner.run("result = len(df)")
        assert again.ok and again.value == 5


def test_sandbox_blocks_network(synthetic):
    with SandboxRunner({"df": synthetic["df"].head(2)}, timeout=5) as runner:
        res = runner.run("result = pd.read_html('http://example.com')")
        assert not res.ok


@pytest.mark.parametrize("code", [
    "result = df.plot().figure.savefig('x.png')",           # file write via matplotlib
    "w = pd.ExcelWriter('x.xlsx')\nresult = 1",
    "result = df.to_numpy().dump('x.npy')",
    "result = np.fromregex('x.txt', 'a', [('a', int)])",
    "result = '{0.shape}'.format(df)",                     # attribute access through format fields
    "result = pd.read_orc_new('x')",                        # unknown readers blocked by prefix
    "result = df.to_new_writer('x')",                       # unknown writers blocked by prefix
    "np.mean = len\nresult = 1",                            # poisoning a shared module
    "pd.DataFrame.sum = len\nresult = 1",
    "del np.linalg\nresult = 1",
])
def test_validator_blocks_io_and_shared_module_mutation(code):
    with pytest.raises(CodeValidationError):
        validate_code(code)


@pytest.mark.parametrize("code", [
    "result = df.revenue.to_numpy().tolist()",
    "result = df.set_index('ticker').revenue.to_dict()",
    "r = df.copy()\nr.columns = [c.upper() for c in r.columns]\nresult = r",
    "result = pd.to_numeric(df.revenue).sum()",
])
def test_validator_keeps_in_memory_conversions(code):
    validate_code(code)


def test_worker_state_is_not_shared_between_questions(synthetic):
    frames = {"df": synthetic["df"], "dfy": synthetic["dfy"]}
    with SandboxRunner(frames, timeout=20) as runner:
        first = runner.run("r = df.copy()\nr.columns = ['x'] * len(r.columns)\nresult = len(r)")
        second = runner.run("result = df.revenue.sum()")
    assert first.ok and second.ok
    assert second.value == pytest.approx(synthetic["df"].revenue.sum())
