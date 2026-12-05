"""Normalize the collected annual statements offline: python scripts/normalize_annual.py"""

import argparse
import json
from pathlib import Path
import sys

from financial_assistant.data.annual import run_annual_normalization
from financial_assistant.utils.paths import get_project_root


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_annual.yaml")
    args = parser.parse_args()
    result = run_annual_normalization(get_project_root(Path(__file__)), args.config)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1, default=str))
    print(f"manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
