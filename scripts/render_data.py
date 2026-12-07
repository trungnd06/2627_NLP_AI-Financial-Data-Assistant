"""Package local web data, or restore the same snapshot during a Render build.

Run locally: python scripts/render_data.py pack
Run on Render: python scripts/render_data.py restore
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 100 * 1024 * 1024


def runtime_paths(root):
    """Explicit web inputs only: exclude raw data, keys, models and LLM caches."""
    config = yaml.safe_load((root / "configs/app.yaml").read_text(encoding="utf-8"))
    risk = yaml.safe_load((root / config["risk_config"]).read_text(encoding="utf-8"))
    fv, rv, bv = config["feature_version"], risk["risk_version"], config["benchmark_version"]
    feature = f"data/features/{fv}"
    required = {f"{feature}/{name}" for name in (
        "analytics.parquet", "annual.parquet", "companies.parquet", "data_dictionary.json",
    )}
    required.add(f"data/features/{risk['feature_version']}/risk/{rv}/scores.parquet")
    optional = {f"{feature}/coverage_by_industry.csv"}
    for split in ("dev", "test", "stress", "stress_v2", "stress_v3"):
        optional.update(f"evaluation/results/{bv}/nlp_{split}/{name}" for name in (
            "summary.json", "accuracy_by_query_type.csv",
        ))
    for folder, names in {
        "nlp_robustness_prefix": ["accuracy.csv"],
        "nlp_robustness": ["accuracy_salt-v2.csv"],
        "nlp_analysis": ["errors.csv", "cost.csv", "pairwise.csv", "oracle.csv"],
        "nlp_ablation": ["summary.json"],
    }.items():
        optional.update(f"evaluation/results/{bv}/{folder}/{name}" for name in names)
    optional.update(f"evaluation/results/{rv}/final/{name}" for name in (
        "risk_metrics.csv", "ablation_deltas.csv", "by_industry.csv", "by_sample_role.csv",
        "by_target_period.csv", "manifest.json",
    ))
    optional.add(f"evaluation/results/{rv}/risk_validation.csv")
    return required, optional, f"evaluation/results/{bv}/nlp_robustness/"


def allowed_name(name, required, optional, robust_prefix):
    if name in required | optional:
        return True
    return name.startswith(robust_prefix) and re.fullmatch(
        r"accuracy_[A-Za-z0-9_.-]*llm[A-Za-z0-9_.-]*_salt-v2\.csv", name[len(robust_prefix):]
    ) is not None


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def pack(root, output):
    required, optional, robust_prefix = runtime_paths(root)
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise ValueError("Missing runtime inputs:\n" + "\n".join(missing))
    optional.update(p.relative_to(root).as_posix() for p in
                    (root / robust_prefix).glob("accuracy_*llm*_salt-v2.csv"))
    names = sorted(required | {name for name in optional if (root / name).is_file()})
    if sum((root / name).stat().st_size for name in names) > MAX_BYTES:
        raise ValueError("Runtime snapshot exceeds 100 MiB; inspect inputs before deploying.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(root / name, name)
    checksum = digest(output)
    output.with_suffix(".sha256").write_text(checksum + "\n", encoding="ascii")
    output.with_suffix(".files.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"Created: {output}\nFiles: {len(names)}\nSize: {output.stat().st_size / 1048576:.2f} MiB")
    print(f"RUNTIME_DATA_SHA256={checksum}")
    return checksum


def extract(root, archive_path, expected):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("RUNTIME_DATA_SHA256 must contain the 64-character SHA-256 from pack.")
    if digest(archive_path) != expected.lower():
        raise ValueError("Snapshot checksum mismatch; verify URL and SHA-256 belong to the same ZIP.")
    required, optional, robust_prefix = runtime_paths(root)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)) or not required.issubset(names):
            raise ValueError("Snapshot contains duplicate entries or is missing required inputs.")
        if sum(member.file_size for member in members) > MAX_BYTES:
            raise ValueError("Unpacked snapshot exceeds 100 MiB.")
        for member in members:
            if not allowed_name(member.filename, required, optional, robust_prefix):
                raise ValueError(f"Unexpected snapshot entry: {member.filename}")
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root.resolve()):
                raise ValueError("Snapshot path escapes the project directory.")
        for member in members:
            destination = root / member.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    print(f"Restored {len(names)} runtime files; SHA-256 verified.")


def restore(root):
    url = os.environ.get("RUNTIME_DATA_URL", "").strip()
    checksum = os.environ.get("RUNTIME_DATA_SHA256", "").strip()
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Set RUNTIME_DATA_URL to an HTTPS direct download URL for render-runtime.zip.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
        raise ValueError("Set RUNTIME_DATA_SHA256 to the checksum printed by pack.")
    request = urllib.request.Request(url, headers={"User-Agent": "financial-assistant-render/1.0"})
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "runtime.zip"
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as output:
            if urllib.parse.urlsplit(response.url).scheme != "https":
                raise ValueError("Download redirected to a non-HTTPS URL.")
            size = 0
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > MAX_BYTES:
                    raise ValueError("Downloaded snapshot exceeds 100 MiB.")
                output.write(block)
        extract(root, path, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "restore"))
    args = parser.parse_args()
    try:
        if args.action == "pack":
            pack(ROOT, ROOT / "dist/render-runtime.zip")
        else:
            restore(ROOT)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Snapshot download failed (HTTP {exc.code}); check the direct URL.") from None
    except urllib.error.URLError:
        raise SystemExit("Snapshot download failed; check the URL and network availability.") from None
    except (ValueError, FileNotFoundError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
