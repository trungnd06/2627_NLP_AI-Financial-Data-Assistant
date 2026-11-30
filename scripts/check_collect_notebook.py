"""Execute notebook 01 offline in a fresh kernel (pilot by default, expansion opt-in)."""

from pathlib import Path
import argparse
import tempfile

from jupyter_client import KernelManager
import nbformat
from nbclient import NotebookClient

from check_setup_notebook import CurrentInterpreterSpec
from financial_assistant.utils.paths import get_project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Requires an existing expanded snapshot.")
    args = parser.parse_args()
    root = get_project_root(Path(__file__))
    source = root / "notebooks" / "01_collect_data.ipynb"
    destination = root / "evaluation" / "results" / "collection_notebook_check"
    destination.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    parameters = next(cell for cell in notebook.cells if cell.id == "collection-parameters")
    if "ALLOW_NETWORK = True" not in parameters.source:
        raise RuntimeError("Cannot locate the explicit collection network setting.")
    parameters.source = parameters.source.replace("ALLOW_NETWORK = True", "ALLOW_NETWORK = False")
    if not args.expanded:
        if 'CONFIG_FILE = "configs/data_expanded.yaml"' not in parameters.source:
            raise RuntimeError("Cannot locate the notebook configuration parameter.")
        parameters.source = parameters.source.replace(
            'CONFIG_FILE = "configs/data_expanded.yaml"', 'CONFIG_FILE = "configs/data.yaml"',
        )
    with tempfile.TemporaryDirectory(prefix="kernel-", dir=destination) as runtime:
        manager = KernelManager(
            kernel_name="financial-assistant-check",
            kernel_spec_manager=CurrentInterpreterSpec(),
            connection_file=str(Path(runtime) / "connection.json"),
        )
        client = NotebookClient(
            notebook, km=manager, timeout=120,
            resources={"metadata": {"path": str(source.parent)}},
        )
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    output = destination / "01_collect_data.executed.ipynb"
    nbformat.write(notebook, output)
    print(f"Notebook passed offline with a fresh kernel (expanded={args.expanded}): {output.relative_to(root)}")


if __name__ == "__main__":
    main()
