"""Execute notebook 00 with this interpreter and a fresh, temporary kernel."""

import argparse
from pathlib import Path
import sys
import tempfile

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
import nbformat
from nbclient import NotebookClient

from financial_assistant.utils.paths import get_project_root, project_path


class CurrentInterpreterSpec(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        if kernel_name == "financial-assistant-check":
            return KernelSpec(
                argv=[
                    sys.executable, "-m", "ipykernel_launcher",
                    "-f", "{connection_file}",
                ],
                display_name="Financial Assistant (current interpreter)",
                language="python",
            )
        return super().get_kernel_spec(kernel_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="evaluation/results/setup_notebook_check/00_setup.executed.ipynb",
        help="Output path relative to the project; the source notebook stays clean.",
    )
    arguments = parser.parse_args()
    root = get_project_root(Path(__file__))
    destination = project_path(root, arguments.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = root / "notebooks" / "00_setup.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    with tempfile.TemporaryDirectory(prefix="kernel-", dir=destination.parent) as runtime:
        manager = KernelManager(
            kernel_name="financial-assistant-check",
            kernel_spec_manager=CurrentInterpreterSpec(),
            connection_file=str(Path(runtime) / "connection.json"),
        )
        client = NotebookClient(
            notebook, km=manager, timeout=90,
            resources={"metadata": {"path": str(source.parent)}},
        )
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    nbformat.write(notebook, destination)
    print(f"Notebook passed with a fresh kernel: {destination.relative_to(root)}")


if __name__ == "__main__":
    main()
