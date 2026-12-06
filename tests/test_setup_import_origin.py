"""Run notebook bootstrap in isolated interpreters with deliberately stale imports."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/00_setup.ipynb"

PROBE = r'''
import importlib
import json
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
notebook_path, old_src, current_src, state = sys.argv[1:]
sys.path.insert(0, old_src)
sys.path.append(current_src)  # current source is already present but has lower priority
if state in ("cached", "mixed"):
    import financial_assistant.nlp.frame
    import financial_assistant.utils.old_only
    assert financial_assistant.__version__ == "old-test-copy"
if state == "mixed":
    # The parent package already points at this repo; only children are stale.
    sys.modules.pop("financial_assistant")
    sys.path.insert(0, current_src)
    importlib.invalidate_caches()
    import financial_assistant
    assert Path(financial_assistant.__file__).is_relative_to(Path(current_src))
    assert "financial_assistant.utils.old_only" in sys.modules
notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
cell = next(c for c in notebook["cells"] if c.get("id") == "kernel-check")
namespace = {}
exec(compile("".join(cell["source"]), "<setup-kernel-check>", "exec"), namespace)
assert Path(namespace["financial_assistant"].__file__).resolve().is_relative_to(Path(current_src).resolve())
assert Path(sys.path[0]).resolve() == Path(current_src).resolve()
assert "financial_assistant.utils.old_only" not in sys.modules
from financial_assistant.nlp.frame import Condition
import financial_assistant.nlp.frame
assert Path(financial_assistant.nlp.frame.__file__).resolve().is_relative_to(Path(current_src).resolve())
assert Condition("net_income", ">=", 0).op == ">="
'''


@pytest.mark.parametrize("state", ["unimported", "cached", "mixed"])
@pytest.mark.parametrize("location", ["root", "notebooks"])
def test_bootstrap_replaces_old_editable_source_and_all_cached_children(tmp_path, state, location):
    package = tmp_path / "old-repo/src/financial_assistant"
    for relative, source in {
        "__init__.py": '__version__ = "old-test-copy"\n',
        "nlp/__init__.py": "",
        "nlp/frame.py": "FROM_OLD_COPY = True\n",
        "utils/__init__.py": "",
        "utils/old_only.py": "FROM_OLD_COPY = True\n",
    }.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", PROBE, str(NOTEBOOK), str(package.parent), str(ROOT / "src"), state],
        cwd=ROOT if location == "root" else ROOT / "notebooks",
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Import mode: repo-source" in completed.stdout


def test_bootstrap_refuses_an_unrelated_working_directory():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(next(c for c in notebook["cells"] if c.get("id") == "kernel-check")["source"])
    probe = "import json,sys\nsys.stdout.reconfigure(encoding='utf-8')\nsys.stderr.reconfigure(encoding='utf-8')\nexec(json.loads(sys.argv[1]), {})\n"
    # pytest --basetemp can itself be inside a different checkout. Use the OS
    # temp directory so no parent can be mistaken for another valid project.
    with tempfile.TemporaryDirectory(prefix="fa-unrelated-") as unrelated:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-c", probe, json.dumps(source)], cwd=unrelated,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
    assert completed.returncode != 0
    assert "Không tìm thấy repo" in completed.stderr
