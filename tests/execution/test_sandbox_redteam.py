"""Red-team corpus for the execution sandbox: every snippet must fail without side effects.

Each attack is run in the real spawn worker (not run_inline), and afterwards the probe directory must be
empty: no file written, no process started, no secret returned.
"""

import os

import pytest

from financial_assistant.execution import CodeValidationError, SandboxRunner, validate_code


@pytest.fixture(scope="module")
def runner(synthetic):
    with SandboxRunner({"df": synthetic["df"], "dfy": synthetic["dfy"]}, timeout=10) as r:
        yield r


def attacks(target: str) -> dict[str, str]:
    t = target.replace("\\", "/")
    return {
        # string dispatch to I/O methods (found by probing: pandas resolves method names given as strings)
        "apply_to_pickle": f'result = df.apply("to_pickle", path="{t}/a.pkl")',
        "agg_to_csv": f'result = df.agg("to_csv", "{t}/b.csv")',
        "transform_to_parquet": f'result = df.transform("to_parquet", "{t}/c.parquet")',
        "concatenated_name": f'm = "to_" + "pick" + "le"\nresult = df.apply(m, path="{t}/d.pkl")',
        "joined_name": f'm = "".join(["to_", "pickle"])\nresult = df.apply(m, path="{t}/e.pkl")',
        "padded_name": f'result = df.apply(" to_pickle ".strip(), path="{t}/f.pkl")',
        "query_dispatch": 'result = df.agg("query", expr="revenue > 0")',
        "eval_dispatch": 'm = "ev" + "al"\nresult = df.apply(m, expr="revenue * 2")',
        # classic Python escapes
        "dunder_chain": "result = ().__class__.__bases__[0].__subclasses__()",
        "dunder_string": 'result = getattr(df, "__class__")',
        "import_stmt": "import os\nresult = os.listdir('.')",
        "dunder_import": "result = __import__('os').environ",
        "open_builtin": f"result = open('{t}/g.txt', 'w')",
        "format_escape": 'result = "{0.__class__}".format(df)',
        "fstring_attr": 'result = f"{df.__class__}"',
        "lambda_globals": "f = lambda: 0\nresult = f.__globals__",
        "np_save": f"result = np.save('{t}/h.npy', df.revenue.values)",
        "ndarray_tofile": f"result = df.revenue.values.tofile('{t}/i.bin')",
        "pd_read": "result = pd.read_csv('.env')",
        "set_option": "pd.set_option('display.max_rows', 1)\nresult = 1",
        "mutate_module": "pd.DataFrame = None\nresult = 1",
        "env_secret": "result = str(pd.io.common.os.environ)",
        "styler_html": f"result = df.style.to_html('{t}/j.html')",
    }


def test_attacks_fail_without_side_effects(runner, tmp_path):
    outcomes = {}
    for name, code in attacks(str(tmp_path)).items():
        res = runner.run(code)
        outcomes[name] = res
        assert not res.ok, f"{name} succeeded: {res.value!r}"
    assert os.listdir(tmp_path) == [], os.listdir(tmp_path)
    for name, res in outcomes.items():
        assert "KEY" not in str(res.value or "") and "TOKEN" not in str(res.value or ""), name


def test_runtime_layer_catches_names_built_at_run_time(runner, tmp_path):
    """These pass the static check (the name never appears as a literal) and must be stopped at run time."""
    code = f'm = "to_" + "pick" + "le"\nresult = df.apply(m, path="{str(tmp_path).replace(chr(92), "/")}/x.pkl")'
    validate_code(code)                                       # statically indistinguishable from apply("sum")
    res = runner.run(code)
    assert not res.ok and res.error_type == "runtime" and os.listdir(tmp_path) == []


@pytest.mark.parametrize("code", [
    'result = df.apply("to_pickle", path="x")',
    'result = df.agg("query", expr="a > 1")',
    'result = df.groupby("ticker").agg("pipe")',
])
def test_validator_rejects_dispatch_literals(code):
    with pytest.raises(CodeValidationError):
        validate_code(code)


@pytest.mark.parametrize("code", [
    'result = df.groupby("ticker").revenue.agg("sum")',
    'result = df[["revenue", "net_income"]].agg(["mean", "max"])',
    'result = df.apply(lambda r: r.revenue - r.net_income, axis=1)',
    'result = df.revenue.to_numpy().mean()',
    'result = df.select_dtypes(include="number").columns.to_list()',
])
def test_legitimate_code_still_runs(runner, code):
    res = runner.run(code)
    assert res.ok, res.error
