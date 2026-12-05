"""Collect or replay the configured step-01 company universe from the project root."""

import argparse
import json
from pathlib import Path
import sys

from financial_assistant.data.collect import collect_pilot
from financial_assistant.utils.paths import get_project_root, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_market.yaml")
    parser.add_argument("--allow-network", action="store_true", help="Download missing snapshots.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    result = collect_pilot(root, project_path(root, args.config), allow_network=args.allow_network)
    print(result["summary"].to_string(index=False))
    print(json.dumps({
        "dataset_version": result["dataset_version"],
        "network_requests": result["network_requests"],
        "inventory_rows": len(result["inventory"]),
        "feasibility": result["feasibility"],
        "failed": result["collection_log"].query("status == 'failed'").to_dict("records"),
    }, ensure_ascii=False, indent=2))
    if not result["feasibility"]["ready_for_step02"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
