"""Execute notebook 02 in a fresh kernel and prohibit HTTP calls during validation."""

from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

from check_setup_notebook import CurrentInterpreterSpec
from financial_assistant.utils.paths import get_project_root


def main():
    root = get_project_root(Path(__file__))
    source = root / "notebooks/02_clean_standardize.ipynb"
    destination = root / "evaluation/results/normalization_notebook_check"
    destination.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    # Guard is only in this executed validation copy, not the student's source notebook.
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        "from unittest.mock import patch\n"
        "network_guard = patch('requests.sessions.Session.request', "
        "side_effect=AssertionError('Notebook 02 must stay offline'))\n"
        "network_guard.start()"
    ))
    with tempfile.TemporaryDirectory(prefix="kernel-", dir=destination) as runtime:
        manager = KernelManager(kernel_name="financial-assistant-check",
            kernel_spec_manager=CurrentInterpreterSpec(),
            connection_file=str(Path(runtime) / "connection.json"))
        client = NotebookClient(notebook, km=manager, timeout=180,
            resources={"metadata": {"path": str(source.parent)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    output = destination / "02_clean_standardize.executed.ipynb"
    nbformat.write(notebook, output)
    print(f"Notebook 02 passed offline with a fresh kernel: {output.relative_to(root)}")


if __name__ == "__main__":
    main()
