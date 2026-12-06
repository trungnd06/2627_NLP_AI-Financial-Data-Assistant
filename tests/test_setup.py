"""Setup contracts: paths, configuration, reproducibility and notebook layout."""

from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from financial_assistant.utils.config import load_setup_config
from financial_assistant.utils.diagnostics import (
    llm_configuration_status, pandas_smoke_test,
)
from financial_assistant.utils.paths import (
    ensure_directories, get_project_root, project_path,
)
from financial_assistant.utils.reproducibility import (
    config_fingerprint, set_seed, write_environment_manifest,
)


ROOT = get_project_root(Path(__file__))


class SetupTests(unittest.TestCase):
    def test_find_project_from_notebook_or_file(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "pyproject.toml").write_text(
                '[project]\nname = "financial-data-assistant"\n', encoding="utf-8"
            )
            nested = base / "notebooks" / "experiments"
            nested.mkdir(parents=True)
            notebook = nested / "example.ipynb"
            notebook.write_text("{}", encoding="utf-8")
            self.assertEqual(get_project_root(nested), base.resolve())
            self.assertEqual(get_project_root(notebook), base.resolve())

    def test_unknown_project_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                get_project_root(temp)

    def test_path_traversal_and_absolute_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for candidate in ("../outside", str(Path(temp).resolve())):
                with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                    project_path(temp, candidate)

    def test_directory_validation_happens_before_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with self.assertRaises(ValueError):
                ensure_directories(base, ["must_not_be_created", "../outside"])
            self.assertFalse((base / "must_not_be_created").exists())

    def test_setup_configuration_and_invalid_types(self):
        config = load_setup_config(ROOT / "configs" / "setup.yaml")
        for section, key, bad in (
            ("project", "seed", True),
            ("project", "python_versions", ["3.9"]),
            ("checks", "subprocess_timeout_seconds", -1),
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temp:
                invalid = deepcopy(config)
                invalid[section][key] = bad
                file = Path(temp) / "setup.yaml"
                file.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_setup_config(file)

    def test_seed_repeats_python_and_numpy_samples(self):
        set_seed(42)
        first = (random.random(), np.random.random(4).tolist())
        set_seed(42)
        second = (random.random(), np.random.random(4).tolist())
        self.assertEqual(first, second)

    def test_manifest_preserves_previous_run(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            file = write_environment_manifest(base, "setup-example", {"passed": True})
            with self.assertRaises(FileExistsError):
                write_environment_manifest(base, "setup-example", {"passed": False})
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")), {"passed": True})

    def test_manifest_rejects_invalid_run_id_and_nan(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                write_environment_manifest(Path(temp), "../outside", {})
            with self.assertRaises(ValueError):
                write_environment_manifest(Path(temp), "setup-bad", {"value": float("nan")})
            self.assertFalse((Path(temp) / "artifacts").exists())

    def test_config_hash_is_order_independent(self):
        self.assertEqual(config_fingerprint({"a": 1, "b": 2}), config_fingerprint({"b": 2, "a": 1}))
        self.assertNotEqual(config_fingerprint({"a": 1}), config_fingerprint({"a": 2}))

    def test_llm_status_never_returns_secrets(self):
        secret = "test-private-key-do-not-log"
        endpoint = "https://user:password@example.invalid/api"
        with patch.dict(os.environ, {"GEMINI_API_KEY": secret, "GOOGLE_API_KEY": endpoint}):
            result = llm_configuration_status()
        self.assertTrue(result["variables_present"]["GEMINI_API_KEY"])
        serialized = json.dumps(result)
        self.assertNotIn(secret, serialized)
        self.assertNotIn(endpoint, serialized)
        self.assertEqual(result["connection_test"], "not_run")

    def test_pandas_smoke_uses_checked_synthetic_data(self):
        source, result = pandas_smoke_test()
        self.assertEqual(len(source), 3)
        self.assertEqual(dict(zip(result["company"], result["total_revenue"])), {"A": 300, "B": 150})

    def test_notebook_has_markdown_before_every_code_cell(self):
        notebook = json.loads((ROOT / "notebooks" / "00_setup.ipynb").read_text(encoding="utf-8"))
        cells = notebook["cells"]
        self.assertEqual(cells[0]["cell_type"], "markdown")
        self.assertIn("Mục đích", "".join(cells[0]["source"]))
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            with self.subTest(cell=index):
                self.assertEqual(cells[index - 1]["cell_type"], "markdown")
                self.assertTrue("".join(cell["source"]).startswith("# Mục tiêu:"))

    def test_first_cell_recovers_when_editable_path_is_not_loaded(self):
        # -I -S reproduces a kernel that has not loaded the editable .pth file.
        probe = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "sys.stdout.reconfigure(encoding='utf-8')\n"
            "sys.stderr.reconfigure(encoding='utf-8')\n"
            "notebook = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "cell = next(c for c in notebook['cells'] if c.get('id') == 'kernel-check')\n"
            "exec(compile(''.join(cell['source']), '<notebook-cell-1>', 'exec'), {})\n"
        )
        for working_directory in (ROOT, ROOT / "notebooks"):
            with self.subTest(cwd=working_directory):
                result = subprocess.run(
                    [
                        sys.executable, "-I", "-S", "-c", probe,
                        str(ROOT / "notebooks" / "00_setup.ipynb"),
                    ],
                    cwd=working_directory, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Import mode: repo-source", result.stdout)
                self.assertIn("financial_assistant", result.stdout)


if __name__ == "__main__":
    unittest.main()
