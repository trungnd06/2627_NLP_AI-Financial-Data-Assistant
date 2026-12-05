"""Collect/replay the ICB reference snapshot and (re)write the matched control universe.

    python scripts/build_reference.py --allow-network      # first time
    python scripts/build_reference.py                      # offline replay + checksum check
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from financial_assistant.data.reference import build_control_sample, build_market_universe, collect_reference
from financial_assistant.utils.paths import get_project_root

REFERENCE_VERSION = "vndirect_icb_20261204_v1"
CONTROL_FILE = "configs/universes/control_sample_20261204.json"
MARKET_FILE = "configs/universes/market_universe_20261204.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    result = collect_reference(root, REFERENCE_VERSION, allow_network=args.allow_network)
    industry_map = result["industry_map"]
    risk = json.loads((root / "configs/universes/risk_candidates_20261130.json").read_text(encoding="utf-8"))
    cases = {c["ticker"] for c in risk["companies"]} | {"HPG", "HSG", "NKG", "FPT", "CMG", "ELC"}
    controls, rule = build_control_sample(industry_map, cases)
    payload = {
        "version": "control_sample_20261204", "reference_version": REFERENCE_VERSION,
        "purpose": "Industry-matched comparison companies for risk-pattern mining; not health labels.",
        "selection": rule, "companies": controls,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    target = root / CONTROL_FILE
    if target.exists() and target.read_text(encoding="utf-8") != text:
        old = json.loads(target.read_text(encoding="utf-8"))
        if [c["ticker"] for c in old["companies"]] != [c["ticker"] for c in controls]:
            raise SystemExit("Control sample changed; create a new dated universe file instead of overwriting.")
    else:
        target.write_text(text, encoding="utf-8")
    market, market_rule = build_market_universe(industry_map, cases | {c["ticker"] for c in controls})
    market_text = json.dumps({
        "version": "market_universe_20261204", "reference_version": REFERENCE_VERSION,
        "purpose": "Remaining eligible non-financial HOSE/HNX issuers, so the study covers the whole "
                   "eligible population rather than a hand-picked sample.",
        "selection": market_rule, "companies": market}, ensure_ascii=False, indent=2) + "\n"
    market_path = root / MARKET_FILE
    if not market_path.exists():
        market_path.write_text(market_text, encoding="utf-8")
    elif [c["ticker"] for c in json.loads(market_path.read_text(encoding="utf-8"))["companies"]] != [c["ticker"] for c in market]:
        raise SystemExit("Market universe changed; create a new dated universe file instead of overwriting.")
    covered = industry_map.loc[industry_map.ticker.isin(cases)]
    print(json.dumps({
        "reference_version": REFERENCE_VERSION, "network_requests": result["network_requests"],
        "listed_or_classified_tickers": len(industry_map),
        "cases_with_icb_l2": int(covered.icb_l2_code.notna().sum()), "cases_total": len(cases),
        "controls_selected": len(controls),
        "control_file_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "market_controls": len(market),
        "market_file_sha256": hashlib.sha256(market_path.read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
