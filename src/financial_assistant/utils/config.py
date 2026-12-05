"""Load and validate the configuration for the setup notebook."""

from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from packaging.specifiers import InvalidSpecifier, SpecifierSet

SUPPORTED_PYTHON = ("3.10", "3.11", "3.12", "3.13")


def load_setup_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Setup configuration must be a YAML mapping.")
    project = config.get("project", {})
    if not isinstance(project, dict):
        raise ValueError("project must be a mapping.")
    seed = project.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("project.seed must be an integer in [0, 2**32).")
    versions = project.get("python_versions")
    if (
        not isinstance(versions, list)
        or not versions
        or any(version not in SUPPORTED_PYTHON for version in versions)
    ):
        raise ValueError("project.python_versions must list supported versions: " + ", ".join(SUPPORTED_PYTHON) + ".")
    try:
        ZoneInfo(project["timezone"])
    except (KeyError, TypeError, ZoneInfoNotFoundError) as exc:
        raise ValueError("project.timezone must be a valid IANA timezone.") from exc
    required = config.get("required_packages")
    if not isinstance(required, dict) or not required:
        raise ValueError("required_packages must be a nonempty mapping.")
    for name, specifier in required.items():
        if not isinstance(name, str) or not isinstance(specifier, str):
            raise ValueError("Package names and version constraints must be strings.")
        try:
            SpecifierSet(specifier)
        except InvalidSpecifier as exc:
            raise ValueError(f"Invalid version constraint for {name}.") from exc
    optional = config.get("optional_packages", [])
    if not isinstance(optional, list) or not all(isinstance(p, str) for p in optional):
        raise ValueError("optional_packages must be a list of package names.")
    directories = config.get("required_directories")
    if not isinstance(directories, list) or not directories:
        raise ValueError("required_directories must be a nonempty list.")
    if not all(isinstance(item, str) and item.strip() for item in directories):
        raise ValueError("Directory entries must be nonempty relative paths.")
    checks = config.get("checks", {})
    if not isinstance(checks, dict):
        raise ValueError("checks must be a mapping.")
    for key in ("run_seq2pat_smoke_if_installed", "probe_docker"):
        if not isinstance(checks.get(key), bool):
            raise ValueError(f"checks.{key} must be a boolean.")
    timeout = checks.get("subprocess_timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 120:
        raise ValueError("Subprocess timeout must be an integer in [1, 120].")
    return config
