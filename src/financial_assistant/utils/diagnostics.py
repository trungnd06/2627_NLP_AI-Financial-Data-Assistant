"""Offline setup probes. Every check is called explicitly, never on import."""

from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from packaging.specifiers import SpecifierSet


def package_inventory(config: dict) -> list[dict]:
    rows = []
    groups = [
        (name, constraint, True)
        for name, constraint in config["required_packages"].items()
        if name != "tomli" or sys.version_info < (3, 11)
    ] + [(name, "", False) for name in config.get("optional_packages", [])]
    for name, constraint, required in groups:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        compatible = installed is not None and (
            not constraint or installed in SpecifierSet(constraint)
        )
        rows.append({
            "package": name,
            "version": installed,
            "constraint": constraint or "optional",
            "required": required,
            "status": "ok" if compatible else ("missing" if installed is None else "incompatible"),
        })
    return rows


def assert_core_ready(config: dict, rows: list[dict]) -> None:
    expected = config["project"]["python_versions"]
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    problems = [row["package"] for row in rows if row["required"] and row["status"] != "ok"]
    if actual not in expected:
        problems.append(f"Python {'/'.join(expected)} required, current {actual}")
    if problems:
        raise RuntimeError(
            "Setup chua dat: " + ", ".join(problems)
            + ". Chon kernel Python 3.10/3.11 va cai package voi extra [notebook]."
        )


def pandas_smoke_test():
    """Use invented company labels; this is not real financial data."""
    import numpy as np
    import pandas as pd

    toy = pd.DataFrame({
        "company": ["A", "B", "A"],
        "revenue": [100, 150, 200],
    })
    grouped = toy.groupby("company")["revenue"].sum().sort_index()
    if grouped.to_dict() != {"A": 300, "B": 150}:
        raise AssertionError("Pandas aggregation produced an unexpected result.")
    if not np.isfinite(grouped.to_numpy()).all():
        raise AssertionError("Pandas smoke output is not finite.")
    return toy, grouped.rename("total_revenue").reset_index()


def llm_configuration_status() -> dict:
    """Report booleans only; never copy credential or endpoint values."""
    names = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL")
    return {
        "variables_present": {name: bool(os.environ.get(name, "").strip()) for name in names},
        "connection_test": "not_run",
        "status": "deferred_to_step_05",
    }


def docker_status(enabled: bool, timeout: int) -> dict:
    result = {"cli_found": shutil.which("docker") is not None, "sandbox_test": "not_run"}
    if not enabled:
        return {**result, "status": "not_requested"}
    if not result["cli_found"]:
        return {**result, "status": "cli_missing"}
    try:
        probe = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {**result, "status": "daemon_unavailable"}
    if probe.returncode != 0:
        return {**result, "status": "daemon_unavailable"}
    # A daemon responding does not verify code isolation or sandbox policies.
    return {**result, "status": "daemon_reachable", "server_version": probe.stdout.strip()}


def seq2pat_status(enabled: bool, timeout: int) -> dict:
    try:
        version = metadata.version("seq2pat")
    except metadata.PackageNotFoundError:
        return {"status": "not_installed", "smoke_test": "not_run", "needed_before": "07"}
    if not enabled:
        return {"status": "installed", "version": version, "smoke_test": "not_requested"}
    try:
        probe = subprocess.run(
            [sys.executable, "-m", __name__, "--seq2pat-smoke"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        if probe.returncode == 0 and json.loads(probe.stdout)["passed"]:
            return {"status": "ok", "version": version, "smoke_test": "passed"}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, KeyError):
        pass
    return {"status": "probe_failed", "version": version, "smoke_test": "failed", "needed_before": "07"}


def environment_report(config: dict, rows: list[dict], integrations: dict, seed_info: dict) -> dict:
    from financial_assistant import __version__

    assert_core_ready(config, rows)
    return {
        "schema_version": 1,
        "step": "00_setup",
        "project_version": __version__,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "timezone": config["project"]["timezone"],
        "packages": rows,
        "seed": seed_info,
        "core_status": "passed",
        "pandas_smoke_test": "passed",
        "integrations": integrations,
        "network_requests": "not_run",
    }


def _seq2pat_smoke() -> None:
    from sequential.seq2pat import Seq2Pat

    patterns = Seq2Pat(sequences=[["A", "B", "D"], ["A", "D"], ["B", "C"]]).get_patterns(
        min_frequency=2
    )
    passed = any(row[:-1] == ["A", "D"] and row[-1] == 2 for row in patterns)
    print(json.dumps({"passed": passed}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:] != ["--seq2pat-smoke"]:
        raise SystemExit("Supported command: --seq2pat-smoke")
    _seq2pat_smoke()
