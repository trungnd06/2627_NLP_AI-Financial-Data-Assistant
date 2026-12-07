"""Execute the notebooks in a fresh kernel (current interpreter) and save executed copies.

  python scripts/check_notebooks.py            # all, 00-13
  python scripts/check_notebooks.py 05 09      # a subset

Source notebooks stay clean; executed copies go to evaluation/results/notebook_checks/. Steps 01-02 run
offline: collection replays the saved snapshot (checksums only) and HTTP is blocked in the executed copy.
"""

from pathlib import Path
import sys
import tempfile
import time

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
from nbclient import NotebookClient

from financial_assistant.utils.paths import get_project_root

ORDER = ["00_setup", "01_collect_data", "02_clean_standardize", "03_features", "04_nlp_benchmark",
         "05_text_to_pandas", "06_risk_dataset", "07_pattern_mining", "08_model_selection",
         "09_final_evaluation", "10_assistant_demo", "11_report_export", "12_conversation", "13_result_context"]
OFFLINE = {"01_collect_data", "02_clean_standardize"}
NETWORK_GUARD = ("from unittest.mock import patch\n"
                 "network_guard = patch('requests.sessions.Session.request', "
                 "side_effect=AssertionError('This check must stay offline'))\n"
                 "network_guard.start()")


class CurrentInterpreterSpec(KernelSpecManager):
    """Run the kernel with this interpreter, whatever kernel the notebook metadata names."""

    def get_kernel_spec(self, kernel_name):
        if kernel_name == "financial-assistant-check":
            return KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                              display_name="Financial Assistant (current interpreter)", language="python")
        return super().get_kernel_spec(kernel_name)


def prepare(stem: str, notebook) -> None:
    """Edits applied to the executed copy only."""
    if stem == "01_collect_data":
        cell = next(c for c in notebook.cells if c.get("id") == "collection-parameters")
        if "ALLOW_NETWORK = True" not in cell.source:
            raise RuntimeError("Cannot locate the explicit collection network setting.")
        cell.source = cell.source.replace("ALLOW_NETWORK = True", "ALLOW_NETWORK = False")
    if stem in OFFLINE:
        notebook.cells.insert(0, nbformat.v4.new_code_cell(NETWORK_GUARD))


def run(root: Path, stem: str, destination: Path) -> float:
    source = root / "notebooks" / f"{stem}.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    prepare(stem, notebook)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="kernel-", dir=destination) as runtime:
        manager = KernelManager(kernel_name="financial-assistant-check", kernel_spec_manager=CurrentInterpreterSpec(),
                                connection_file=str(Path(runtime) / "connection.json"))
        client = NotebookClient(notebook, km=manager, timeout=900, resources={"metadata": {"path": str(source.parent)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    nbformat.write(notebook, destination / f"{stem}.executed.ipynb")
    return time.perf_counter() - started


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    destination = root / "evaluation/results/notebook_checks"
    destination.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in ORDER if not sys.argv[1:] or any(s.startswith(a) for a in sys.argv[1:])]
    for stem in wanted:
        print(f"{stem}: ok ({run(root, stem, destination):.0f}s)", flush=True)


if __name__ == "__main__":
    main()
