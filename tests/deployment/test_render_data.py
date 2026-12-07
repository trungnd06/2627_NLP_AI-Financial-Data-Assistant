"""Offline deployment checks: restore integrity, file scope and path traversal."""

import importlib.util
from pathlib import Path
import zipfile

import pytest

_spec = importlib.util.spec_from_file_location(
    "render_data", Path(__file__).resolve().parents[2] / "scripts/render_data.py"
)
deployment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deployment)


def project(root):
    (root / "configs").mkdir(parents=True)
    (root / "configs/app.yaml").write_text(
        "feature_version: features_test\nrisk_config: configs/risk.yaml\nbenchmark_version: bench_test\n"
    )
    (root / "configs/risk.yaml").write_text("feature_version: features_test\nrisk_version: risk_test\n")
    return root


def snapshot(tmp_path):
    source = project(tmp_path / "source")
    required, _, _ = deployment.runtime_paths(source)
    for name in required:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic fixture")
    (source / ".env").write_text("SECRET=must-not-be-packaged")
    (source / "data/raw").mkdir()
    (source / "data/raw/private.json").write_text("must-not-be-packaged")
    archive = tmp_path / "runtime.zip"
    checksum = deployment.pack(source, archive)
    return archive, checksum, required


def test_snapshot_round_trip_excludes_secrets_and_raw_data(tmp_path):
    archive, checksum, required = snapshot(tmp_path)
    with zipfile.ZipFile(archive) as contents:
        assert set(contents.namelist()) == required
    target = project(tmp_path / "target")
    deployment.extract(target, archive, checksum)
    assert all((target / name).read_bytes() == b"synthetic fixture" for name in required)
    assert not (target / ".env").exists()


def test_bad_checksum_rejects_before_writing(tmp_path):
    archive, _, _ = snapshot(tmp_path)
    target = project(tmp_path / "target")
    with pytest.raises(ValueError, match="checksum mismatch"):
        deployment.extract(target, archive, "0" * 64)
    assert not (target / "data").exists()


@pytest.mark.parametrize("unexpected", ["../escape.txt", ".env", "data/raw/private.json"])
def test_rejects_unexpected_entries_before_writing(tmp_path, unexpected):
    archive, _, _ = snapshot(tmp_path)
    with zipfile.ZipFile(archive, "a") as contents:
        contents.writestr(unexpected, "not allowed")
    target = project(tmp_path / "target")
    with pytest.raises(ValueError, match="Unexpected snapshot entry"):
        deployment.extract(target, archive, deployment.digest(archive))
    assert not (target / "data").exists()


def test_missing_input_reports_before_creating_archive(tmp_path):
    source = project(tmp_path / "source")
    output = tmp_path / "runtime.zip"
    with pytest.raises(ValueError, match="Missing runtime inputs"):
        deployment.pack(source, output)
    assert not output.exists()


def test_restore_downloads_and_checks_snapshot_offline(tmp_path, monkeypatch):
    archive, checksum, required = snapshot(tmp_path)
    target = project(tmp_path / "target")
    monkeypatch.setenv("RUNTIME_DATA_URL", "https://example.invalid/runtime.zip")
    monkeypatch.setenv("RUNTIME_DATA_SHA256", checksum)

    class Response:
        url = "https://example.invalid/runtime.zip"

        def __enter__(self):
            self.source = archive.open("rb")
            return self

        def read(self, size):
            return self.source.read(size)

        def __exit__(self, *_):
            self.source.close()

    monkeypatch.setattr(deployment.urllib.request, "urlopen", lambda *a, **kw: Response())
    deployment.restore(target)
    assert all((target / name).exists() for name in required)
