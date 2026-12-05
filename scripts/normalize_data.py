"""Run step 02 locally; this command never downloads data or trains a model."""

import argparse
import json
from pathlib import Path
import sys

from financial_assistant.data.normalize import normalize_dataset, verify_normalized_snapshot
from financial_assistant.utils.paths import get_project_root, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/normalization_market.yaml")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    result = normalize_dataset(root, project_path(root, args.config))
    print(json.dumps(result["quality_report"], ensure_ascii=False, indent=2))
    print(verify_normalized_snapshot(root, result["manifest_path"]))


if __name__ == "__main__":
    main()
