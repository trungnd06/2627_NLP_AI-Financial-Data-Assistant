"""Resolve project paths without depending on one developer's filesystem."""

from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10; declared as a conditional dependency.
    import tomli as tomllib


def get_project_root(start: str | Path | None = None) -> Path:
    """Find this project's pyproject.toml from a directory or a file."""
    location = Path.cwd() if start is None else Path(start).expanduser()
    location = location.resolve()
    if location.is_file():
        location = location.parent
    for candidate in (location, *location.parents):
        marker = candidate / "pyproject.toml"
        if marker.is_file():
            with marker.open("rb") as stream:
                metadata = tomllib.load(stream)
            if metadata.get("project", {}).get("name") == "financial-data-assistant":
                return candidate
    raise FileNotFoundError(
        "Khong tim thay goc financial-data-assistant. "
        "Mo notebook trong repo hoac truyen start=thu_muc_repo."
    )


def project_path(root: str | Path, relative: str | Path) -> Path:
    """Resolve a relative path, rejecting traversal outside the project."""
    base = Path(root).resolve()
    part = Path(relative)
    if part.is_absolute():
        raise ValueError("Project paths must be relative to the repository.")
    resolved = (base / part).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("Project path escapes the repository.")
    return resolved


def ensure_directories(root: Path, directories: list[str]) -> list[dict]:
    """Create only the directories explicitly requested by a notebook."""
    # Validate every path first so a bad later entry cannot cause partial work.
    targets = [(name, project_path(root, name)) for name in directories]
    rows = []
    for name, target in targets:
        existed = target.is_dir()
        target.mkdir(parents=True, exist_ok=True)
        rows.append({"directory": name, "status": "exists" if existed else "created"})
    return rows
