"""Reference snapshot: ICB industries/listings, and a reproducible matched control sample.

Why: the 100 risk candidates were chosen *because* of warning evidence. Industry-aware
mining and risk models need (1) a verifiable industry field and (2) an industry-matched
comparison group that was not selected on outcome evidence. Both are rebuilt here from a
checksummed public snapshot with a fixed, documented sampling rule.
"""

from datetime import date
import hashlib
import json
from pathlib import Path

import pandas as pd

from .adapters.vndirect import (
    NON_FINANCIAL_EXCLUDED_L2, classification_request, read_classification, read_stocks,
    stocks_request,
)
from .storage import SnapshotClient, sha256, utc_now
from ..utils.paths import project_path

FLOORS = ("HOSE", "HNX", "UPCOM")


def collect_reference(root: Path, version: str, *, allow_network: bool = False) -> dict:
    """Download (or replay) the ICB/listing snapshot and write an industry map."""
    root = Path(root).resolve()
    raw_root = project_path(root, f"data/raw/{version}")
    meta_root = project_path(root, f"data/metadata/{version}")
    manifest_path = project_path(root, f"artifacts/manifests/{version}/reference_manifest.json")
    expected = {}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {s["raw_file"].split(f"data/raw/{version}/", 1)[1]: s["sha256"] for s in old["source_files"]}
    session = None
    if allow_network:
        import requests

        session = requests.Session()
        # The endpoint rejects the default python-requests agent with HTTP 403.
        session.headers["User-Agent"] = "Mozilla/5.0"
    client = SnapshotClient(raw_root, allow_network=allow_network, interval=1.0,
                            expected_checksums=expected, session=session)
    sources, industries, stocks = [], [], []
    for level in (1, 2, 3, 4):
        url, params = classification_request(level)
        payload, record = client.get(f"icb_level{level}.json", url, params=params)
        industries += read_classification(payload, level)
        sources.append(record)
    for floor in FLOORS:
        url, params = stocks_request(floor)
        payload, record = client.get(f"stocks_{floor}.json", url, params=params)
        stocks += read_stocks(payload)
        sources.append(record)
    level_of = {}
    for row in industries:
        for ticker in row["tickers"]:
            level_of.setdefault((ticker, row["level"]), row)
    listing = pd.DataFrame(stocks).drop_duplicates("ticker").set_index("ticker")
    tickers = sorted(set(listing.index) | {t for (t, _) in level_of})
    rows = []
    for ticker in tickers:
        l1, l2 = level_of.get((ticker, 1)), level_of.get((ticker, 2))
        l3, l4 = level_of.get((ticker, 3)), level_of.get((ticker, 4))
        info = listing.loc[ticker].to_dict() if ticker in listing.index else {}
        rows.append({
            "ticker": ticker,
            "icb_l1_code": l1 and l1["industry_code"], "icb_l1_name": l1 and l1["name_vi"],
            "icb_l2_code": l2 and l2["industry_code"], "icb_l2_name": l2 and l2["name_vi"],
            "icb_l2_name_en": l2 and l2["name_en"],
            "icb_l3_code": l3 and l3["industry_code"], "icb_l3_name": l3 and l3["name_vi"],
            "icb_l4_code": l4 and l4["industry_code"], "icb_l4_name": l4 and l4["name_vi"],
            "floor": info.get("floor"), "company_name": info.get("company_name"),
            "short_name": info.get("short_name"), "listed_date": info.get("listed_date"),
            "listing_status": info.get("status"),
            "classification_scope": "provider_current_icb_as_of_collection",
        })
    industry_map = pd.DataFrame(rows)
    meta_root.mkdir(parents=True, exist_ok=True)
    industry_map.to_parquet(meta_root / "industry_map.parquet", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "tickers"} | {"n_tickers": len(r["tickers"])}
                  for r in industries]).to_csv(meta_root / "icb_sectors.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "schema_version": 1, "reference_version": version, "provider": "vndirect_finfo_public",
        "created_at": utc_now(),
        "source_files": [{"raw_file": f"data/raw/{version}/{s['raw_file']}", "request_url": s["request_url"],
                          "sha256": s["sha256"], "collected_at": s["collected_at"]} for s in sources],
        "outputs": [{"path": f"data/metadata/{version}/{p.name}", "sha256": sha256(p.read_bytes())}
                    for p in sorted(meta_root.iterdir()) if p.is_file()],
        "network_requests": client.network_requests,
        "limitations": [
            "ICB mapping is the provider's current classification, not a point-in-time history.",
            "Delisted issuers may be missing from listings and classification lists.",
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"industry_map": industry_map, "manifest_path": manifest_path,
            "network_requests": client.network_requests}


def build_market_universe(industry_map: pd.DataFrame, excluded: set[str], *, listed_before: str = "2020-01-01",
                          floors=("HOSE", "HNX")) -> tuple[list[dict], dict]:
    """Every eligible non-financial issuer (a population rule, not a sample)."""
    frame = industry_map
    eligible = frame.loc[
        frame.floor.isin(floors) & frame.listing_status.eq("listed")
        & frame.icb_l2_code.notna() & ~frame.icb_l2_code.isin(NON_FINANCIAL_EXCLUDED_L2)
        & ~frame.ticker.isin(excluded) & frame.ticker.str.fullmatch(r"[A-Z]{3}")
        & (pd.to_datetime(frame.listed_date, errors="coerce") < pd.Timestamp(listed_before))
    ].sort_values("ticker")
    companies = [{"ticker": r["ticker"], "company_name": r["company_name"], "icb_l2_code": r["icb_l2_code"],
                  "icb_l2_name": r["icb_l2_name"], "floor": r["floor"], "listed_date": r["listed_date"],
                  "role": "market_control"} for r in eligible.to_dict("records")]
    rule = {
        "design": "all eligible non-financial issuers on the selected exchanges (population, no sampling)",
        "eligibility": {"floors": list(floors), "listing_status": "listed", "listed_before": listed_before,
                        "excluded_icb_l2": sorted(NON_FINANCIAL_EXCLUDED_L2),
                        "excluded": "risk candidates, pilot and matched-control tickers (listed separately)"},
        "count_by_icb_l2": eligible.groupby("icb_l2_name").ticker.count().sort_values(ascending=False).to_dict(),
        "created_on": date.today().isoformat(),
        "limitations": ["Currently listed issuers only (survivorship).",
                        "Role is a sampling role, not a financial-health label."],
    }
    return companies, rule


def _order_key(seed: int, ticker: str) -> str:
    return hashlib.sha256(f"{seed}:{ticker}".encode()).hexdigest()


def build_control_sample(industry_map: pd.DataFrame, case_tickers: set[str], *, seed: int = 20261204,
                         listed_before: str = "2020-01-01", min_per_sector: int = 3,
                         floors=("HOSE", "HNX")) -> tuple[list[dict], dict]:
    """Industry-matched control sample, drawn by a seeded hash order within each ICB L2 sector."""
    frame = industry_map.copy()
    cases = frame.loc[frame.ticker.isin(case_tickers) & frame.icb_l2_code.notna()]
    case_counts = cases.groupby("icb_l2_code").ticker.count()
    eligible = frame.loc[
        frame.floor.isin(floors) & frame.listing_status.eq("listed")
        & frame.icb_l2_code.notna() & ~frame.icb_l2_code.isin(NON_FINANCIAL_EXCLUDED_L2)
        & ~frame.ticker.isin(case_tickers) & frame.ticker.str.fullmatch(r"[A-Z]{3}")
        & (pd.to_datetime(frame.listed_date, errors="coerce") < pd.Timestamp(listed_before))]
    chosen, strata = [], []
    for code, n_cases in case_counts.sort_index().items():
        if code in NON_FINANCIAL_EXCLUDED_L2:
            continue
        pool = eligible.loc[eligible.icb_l2_code.eq(code)].copy()
        pool["_order"] = pool.ticker.map(lambda t: _order_key(seed, t))
        target = min(len(pool), max(min_per_sector, int(n_cases)))
        picked = pool.sort_values("_order").head(target)
        strata.append({"icb_l2_code": code, "icb_l2_name": picked.icb_l2_name.iloc[0] if len(picked) else None,
                       "cases": int(n_cases), "eligible_controls": len(pool), "selected": len(picked)})
        for row in picked.to_dict("records"):
            chosen.append({"ticker": row["ticker"], "company_name": row["company_name"],
                           "icb_l2_code": code, "icb_l2_name": row["icb_l2_name"], "floor": row["floor"],
                           "listed_date": row["listed_date"], "role": "matched_control"})
    rule = {
        "design": "industry-matched control group (case-control style, not outcome-labelled)",
        "seed": seed, "order": "sha256(f'{seed}:{ticker}') ascending within ICB L2 sector",
        "target_per_sector": f"max({min_per_sector}, number of case companies in the sector), capped by eligible",
        "eligibility": {"floors": list(floors), "listing_status": "listed", "listed_before": listed_before,
                        "excluded_icb_l2": sorted(NON_FINANCIAL_EXCLUDED_L2),
                        "excluded": "all case tickers (risk candidates and pilot)"},
        "strata": strata, "created_on": date.today().isoformat(),
        "limitations": [
            "Controls are currently listed issuers (survivorship); cases include delisted/restricted issuers.",
            "Matching is on current ICB L2 sector only, not on size or exchange.",
            "Control status is a sampling role, not evidence of financial health.",
        ],
    }
    return chosen, rule
