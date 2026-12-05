"""Step 03 from the terminal: python scripts/build_features.py [--config configs/features.yaml]"""

import argparse
import json
from pathlib import Path
import sys

from financial_assistant.data.features import run_features
from financial_assistant.utils.paths import get_project_root, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/features.yaml")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    result = run_features(root, project_path(root, args.config))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    print(result["coverage"].to_string(index=False))


if __name__ == "__main__":
    main()
