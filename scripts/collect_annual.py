"""Collect annual (audited) statements for the 519-company universe.

    python scripts/collect_annual.py --allow-network      # first time (~17 minutes, 1 request/s)
    python scripts/collect_annual.py                      # offline replay + checksum verification
"""

import argparse
from pathlib import Path
import sys

from financial_assistant.data.annual import collect_annual
from financial_assistant.utils.paths import get_project_root


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data_annual.yaml")
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    root = get_project_root(Path(__file__))

    def progress(p):
        if p["completed"] % 25 == 0 or p["completed"] == p["total"]:
            print(f"  {p['completed']}/{p['total']} {p['ticker']} · failures {p['failures']} · "
                  f"requests {p['network_requests']}", flush=True)

    result = collect_annual(root, args.config, allow_network=args.allow_network, progress=progress)
    inv = result["inventory"]
    print(f"rows {len(inv)} · tickers {inv.ticker.nunique() if len(inv) else 0} · failures {len(result['failures'])}")
    print(f"manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
