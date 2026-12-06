"""Collect a bounded, replayable company universe and report coverage explicitly."""

from importlib import metadata
import json
from pathlib import Path

import pandas as pd

from .adapters.cafef import (
    financial_request, profile_request, read_profile, inspect_financial_page,
)
from .collection_config import load_collection_config
from .storage import SnapshotClient, SourceError, utc_now, sha256
from ..utils.paths import project_path
from ..utils.reproducibility import config_fingerprint


CORE_METRICS = {
    "revenue": ("KQKD", "KQKD_2"),
    "net_income": ("KQKD", "KQKD_13"),
    "total_assets": ("CDKT", "CDKT_27"),
    "total_liabilities": ("CDKT", "CDKT_28"),
    "equity": ("CDKT", "CDKT_31"),
    "operating_cash_flow": ("HDKD", "HDKD_20"),
}
INVENTORY_COLUMNS = [
    "ticker", "provider_block", "provider_year", "provider_quarter",
    "provider_period_label", "provider_report_type", "metric_code", "metric_name",
    "raw_value_text", "provider_unit", "published_at", "available_at",
    "historical_revision_id", "period_basis", "fiscal_calendar_status",
    "source_document_id", "source_sha256", "collected_at", "raw_file",
]


def _json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def metric_coverage(inventory: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Audit presence only. No financial normalization or missing-value filling."""
    available = set()
    for row in inventory.to_dict("records"):
        text = row["raw_value_text"]
        if text is None:
            continue
        raw = json.loads(text)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            available.add((
                row["ticker"], row["provider_year"], row["provider_quarter"],
                row["provider_block"], row["metric_code"],
            ))
    rows = []
    for company in config["companies"]:
        for year in range(config["start_year"], config["end_year"] + 1):
            for quarter in range(1, 5):
                for metric, (block, code) in CORE_METRICS.items():
                    rows.append({
                        "ticker": company["ticker"], "industry_id": company["industry_id"],
                        "provider_year": year, "provider_quarter": quarter, "metric": metric,
                        "present": (company["ticker"], year, quarter, block, code) in available,
                    })
    return pd.DataFrame(rows)


def compare_spot_checks(inventory, config, successful_references):
    rows = []
    for check in config["spot_checks"]:
        subset = inventory[
            (inventory["ticker"] == check["ticker"])
            & (inventory["provider_year"] == check["year"])
            & (inventory["provider_quarter"] == check["quarter"])
            & (inventory["provider_block"] == check["block"])
            & (inventory["metric_code"] == check["metric_code"])
        ]
        actual = None
        if len(subset) == 1 and subset.iloc[0]["raw_value_text"] is not None:
            actual = json.loads(subset.iloc[0]["raw_value_text"])
        passed = (
            check["reference"] in successful_references
            and isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and actual == check["expected_value"]
        )
        rows.append({
            **check, "observed_value_text": None if actual is None else str(actual),
            "passed": bool(passed),
            "verification_method": "curated_issuer_pdf_values_compared_to_api",
            "reference_url": config["references"][check["reference"]]["url"],
            "issuer_index_reported_publication_date": config["reference_publication_date"],
            "publication_date_scope": "issuer_document_only_not_api_history",
        })
    return pd.DataFrame(rows)


def summarize_pilot(coverage, companies, checks, config):
    periods = coverage.groupby(
        ["ticker", "provider_year", "provider_quarter"], as_index=False
    )["present"].all()
    counts = periods.groupby("ticker")["present"].sum().to_dict()
    rows = []
    profiled = set(companies["ticker"]) if not companies.empty else set()
    for company in config["companies"]:
        count = int(counts.get(company["ticker"], 0))
        rows.append({
            **company, "complete_quarters": count,
            "requested_quarters": 4 * (config["end_year"] - config["start_year"] + 1),
            "profile_available": company["ticker"] in profiled,
            "pilot_eligible": count >= config["minimum_quarters_per_company"]
                and company["ticker"] in profiled,
        })
    summary = pd.DataFrame(rows)
    eligible = int(summary["pilot_eligible"].sum())
    references_ok = not checks.empty and bool(checks["passed"].all())
    ready = eligible >= config["minimum_pilot_companies"] and references_ok
    feasibility = {
        "schema_version": 1, "provider": "cafef",
        "dataset_version": config["dataset_version"],
        "status": "pilot_collected" if ready else "pilot_incomplete",
        "decision": "proceed_to_step02_retrospective_only" if ready else "review_failed_or_missing_sources",
        "ready_for_step02": ready,
        "configured_companies": len(config["companies"]), "eligible_companies": eligible,
        "spot_checks_passed": int(checks["passed"].sum()) if not checks.empty else 0,
        "spot_checks_total": len(checks),
        "point_in_time_eligible": False,
        "historical_publication_dates_available": False,
        "historical_report_revisions_available": False,
        "industry_classification": "project_pilot_grouping_not_historical_ICB",
        "unit_validation_scope": "HPG_2025Q3_issuer_spot_checks_only",
        "bulk_expansion_performed": config.get("collection_mode") == "expanded",
        "limitations": [
            "API provides a latest snapshot, not a historical as-of archive.",
            "published_at and available_at of financial observations remain null.",
            "Issuer PDF date is not assigned to all API observations.",
            "Profile MarginDocumentDate is a margin-eligibility notice, not a financial filing date.",
            "Provider type/year/quarter and fiscal calendars require confirmation in step 02.",
            "CFO Q3 in the issuer spot check is cumulative Jan–Sep, not standalone Q3.",
            "Pilot industry groups require independent classification validation.",
            "No early-warning performance claim is supported by this snapshot alone.",
        ],
    }
    return summary, feasibility


def collect_pilot(root: Path, config_path: Path, *, allow_network=False, session=None,
                  progress=None) -> dict:
    """Collect the configured universe; report each completed company via progress(dict)."""
    # Match project_path(): Windows 8.3 aliases and relative inputs must have
    # one canonical spelling before relative manifest paths are calculated.
    root, config_path = Path(root).resolve(), Path(config_path).resolve()
    config = load_collection_config(config_path)
    version = config["dataset_version"]
    raw_root = project_path(root, f"data/raw/{version}")
    metadata_root = project_path(root, f"data/metadata/{version}")
    manifest_root = project_path(root, f"artifacts/manifests/{version}")
    manifest_path = manifest_root / "collection_manifest.json"
    fingerprint = config_fingerprint(config)
    previous = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["config_sha256"] != fingerprint:
            raise ValueError("Configuration changed. Set a new dataset_version; do not mix snapshots.")
    # Fail before any downloads when the promised Parquet writer is unavailable.
    try:
        metadata.version("pyarrow")
    except metadata.PackageNotFoundError:
        raise RuntimeError('Install the data extra: python -m pip install -e ".[data]"') from None
    metadata_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    # Save configuration before work so interrupted runs also retain their identity.
    if not manifest_path.exists():
        _json_file(manifest_path, {
            "dataset_version": version, "config_sha256": fingerprint,
            "created_at": utc_now(), "status": "collecting",
        })
    client = SnapshotClient(
        raw_root, allow_network=allow_network, timeout=config["timeout_seconds"],
        max_attempts=config["max_attempts"], interval=config["request_interval_seconds"],
        session=session,
        expected_checksums={
            str(Path(source["raw_file"]).relative_to(
                Path("data") / "raw" / version
            )).replace("\\", "/"): source["sha256"]
            for source in previous.get("source_files", [])
        },
    )
    sources, logs, inventory_rows, company_rows, successful_references = [], [], [], [], set()

    def record_success(record, ticker, resource):
        relative = str((raw_root / record["raw_file"]).relative_to(root)).replace("\\", "/")
        source = {
            **record, "raw_file": relative, "ticker": ticker, "resource": resource,
            "provider": "cafef" if ticker else "issuer_reference",
            "source_document_id": record["sha256"],
            "published_at": None, "available_at": None, "historical_revision_id": None,
        }
        sources.append(source)
        logs.append({
            "ticker": ticker, "resource": resource, "status": "ok",
            "cache_hit": record["cache_hit"], "collected_at": record["collected_at"],
            "raw_file": relative, "error": None,
        })
        return source

    def record_failure(ticker, resource, error):
        logs.append({
            "ticker": ticker, "resource": resource, "status": "failed",
            "cache_hit": False, "collected_at": None, "raw_file": None,
            "error": str(error) if isinstance(error, SourceError) else type(error).__name__,
        })

    for company_index, company in enumerate(config["companies"], 1):
        ticker = company["ticker"]
        company_log_start = len(logs)
        try:
            url, params = profile_request(ticker)
            payload, record = client.get(f"{ticker}/profile.json", url, params=params)
            parsed = read_profile(payload, ticker)
            record_success(record, ticker, "profile")
            company_rows.append({
                **company, **parsed,
                "industry_source": "not_verified" if company["industry_id"] == "unverified"
                    else "project_pilot_grouping",
                "fiscal_calendar_status": "not_verified",
            })
        except SourceError as error:
            record_failure(ticker, "profile", error)
        for resource in ("summary", "cashflow"):
            for page in range(1, config["max_pages"] + 1):
                try:
                    url, params = financial_request(ticker, resource, page, config["page_size"])
                    payload, record = client.get(f"{ticker}/{resource}_page{page}.json", url, params=params)
                    rows, years = inspect_financial_page(payload, ticker, resource)
                    source = record_success(record, ticker, f"{resource}_page{page}")
                    for row in rows:
                        if config["start_year"] <= row["provider_year"] <= config["end_year"]:
                            inventory_rows.append({
                                **row, "source_document_id": source["source_document_id"],
                                "source_sha256": source["sha256"],
                                "collected_at": source["collected_at"], "raw_file": source["raw_file"],
                            })
                    if not years or min(years) <= config["start_year"]:
                        break
                except SourceError as error:
                    record_failure(ticker, f"{resource}_page{page}", error)
                    break
        # Raw snapshots already persist per request; checkpoint the log per company
        # so an interrupted bulk run leaves readable progress and can resume its cache.
        # A finished snapshot replayed from cache stays byte-identical until something new is fetched.
        if client.network_requests or not previous.get("outputs"):
            pd.DataFrame(logs).to_csv(
                metadata_root / "collection_log.csv", index=False, encoding="utf-8-sig",
            )
        if progress is not None:
            company_logs = logs[company_log_start:]
            progress({
                "completed": company_index, "total": len(config["companies"]),
                "ticker": ticker,
                "successful_resources": sum(log["status"] == "ok" for log in company_logs),
                "failed_resources": sum(log["status"] == "failed" for log in company_logs),
                "network_requests": client.network_requests,
            })
    for name, reference in config["references"].items():
        try:
            _, record = client.get(
                f"references/{reference['filename']}", reference["url"], kind=reference["kind"],
            )
            record_success(record, None, name)
            successful_references.add(name)
        except SourceError as error:
            record_failure(None, name, error)
    inventory = pd.DataFrame(inventory_rows, columns=INVENTORY_COLUMNS)
    # Identical overlap between provider pages is harmless; conflicting versions
    # remain visible and make single-valued spot checks fail instead of guessing.
    inventory = inventory.drop_duplicates().reset_index(drop=True)
    companies = pd.DataFrame(company_rows)
    coverage = metric_coverage(inventory, config)
    checks = compare_spot_checks(inventory, config, successful_references)
    summary, feasibility = summarize_pilot(coverage, companies, checks, config)
    log_frame = pd.DataFrame(logs)
    failed_counts = log_frame.loc[log_frame["status"] == "failed", "ticker"].value_counts()
    summary["failed_requests"] = summary["ticker"].map(failed_counts).fillna(0).astype(int)
    data_tickers = set(inventory["ticker"])
    summary["has_financial_rows"] = summary["ticker"].isin(data_tickers)
    summary["collection_status"] = [
        "no_financial_data" if not has_rows else
        "complete_core_metrics" if complete == requested and profiled and errors == 0 else "partial"
        for has_rows, complete, requested, profiled, errors in zip(
            summary["has_financial_rows"], summary["complete_quarters"],
            summary["requested_quarters"], summary["profile_available"], summary["failed_requests"],
        )
    ]
    all_complete = bool(summary["collection_status"].eq("complete_core_metrics").all())
    references_complete = bool(checks["passed"].all()) and not checks.empty
    scope_complete = all_complete and references_complete and not log_frame["status"].eq("failed").any()
    feasibility.update({
        "all_configured_companies_complete": bool(scope_complete),
        "companies_with_financial_data": int(summary["has_financial_rows"].sum()),
        "companies_without_financial_data": int((~summary["has_financial_rows"]).sum()),
        "companies_with_complete_core_metrics": int(summary["collection_status"].eq("complete_core_metrics").sum()),
    })
    if config.get("collection_mode") == "expanded":
        feasibility["status"] = "expanded_collected" if scope_complete else "expanded_partial"
        feasibility["industry_classification"] = "pilot_project_groups_and_unverified_candidates"
        feasibility["limitations"].append(
            "Readiness for step 02 uses a minimum usable subset, not proof all configured companies are complete."
        )
        feasibility["limitations"].append(
            "2026 candidate evidence is sampling metadata, not a fraud label or information known in 2021–2025."
        )
    source_frame = pd.DataFrame(sources) if sources else pd.DataFrame(columns=[
        "ticker", "resource", "collected_at", "published_at", "available_at", "sha256", "cache_hit",
    ])
    result = {
        "dataset_version": version, "metadata_root": metadata_root,
        "manifest_path": manifest_path, "inventory": inventory, "sources": source_frame,
        "companies": companies, "coverage": coverage, "spot_checks": checks,
        "summary": summary, "feasibility": feasibility,
        "collection_log": pd.DataFrame(logs), "network_requests": client.network_requests,
    }
    recorded_files = {source["raw_file"] for source in previous.get("source_files", [])}
    if (previous.get("outputs") and client.network_requests == 0
            and not any(log["status"] == "failed" for log in logs)
            and {source["raw_file"] for source in sources} <= recorded_files):
        # Offline replay of a finished snapshot: verify it and keep it byte-identical. Rewriting would flip
        # cache_hit/executed_at and break the input hashes that the normalization manifests pinned.
        verify_collection_snapshot(root, manifest_path)
        return {**result, "replayed": True}
    source_frame.to_parquet(metadata_root / "sources.parquet", index=False)
    inventory.to_parquet(metadata_root / "source_inventory.parquet", index=False)
    companies.to_parquet(metadata_root / "companies.parquet", index=False)
    pd.DataFrame(logs).to_csv(metadata_root / "collection_log.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(metadata_root / "metric_coverage.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(metadata_root / "spot_checks.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(metadata_root / "pilot_summary.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(metadata_root / "company_collection_summary.csv", index=False, encoding="utf-8-sig")
    _json_file(manifest_root / "source_feasibility.json", feasibility)
    manifest = {
        "schema_version": 1, "dataset_version": version, "config_sha256": fingerprint,
        "config_file": str(Path(config_path).relative_to(root)).replace("\\", "/"),
        "executed_at": utc_now(), "status": feasibility["status"],
        "network_requests_this_run": client.network_requests,
        "packages": {name: metadata.version(name) for name in ("pandas", "pyarrow", "requests", "PyYAML")},
        "requested_years": [config["start_year"], config["end_year"]],
        "source_files": [{
            key: source[key] for key in (
                "ticker", "resource", "request_url", "raw_file", "sha256",
                "collected_at", "byte_count",
            )
        } for source in sources],
        "inventory_rows": len(inventory), "log_rows": len(logs),
        "failed_requests": sum(log["status"] == "failed" for log in logs),
        "data_redistribution": "not_granted_by_this_project; keep provider data local",
    }
    # Preserve the identity of a known snapshot even if a later replay has
    # missing files. Do not silently redefine its baseline after a failed fetch.
    recorded_sources = {
        source["raw_file"]: source for source in previous.get("source_files", [])
    }
    recorded_sources.update({source["raw_file"]: source for source in manifest["source_files"]})
    manifest["source_files"] = list(recorded_sources.values())
    manifest["outputs"] = [{
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "sha256": sha256(path.read_bytes()),
    } for path in (
        metadata_root / "sources.parquet", metadata_root / "source_inventory.parquet",
        metadata_root / "companies.parquet", metadata_root / "collection_log.csv",
        metadata_root / "metric_coverage.csv", metadata_root / "spot_checks.csv",
        metadata_root / "pilot_summary.csv", manifest_root / "source_feasibility.json",
        metadata_root / "company_collection_summary.csv",
    )]
    _json_file(manifest_path, manifest)
    return {**result, "replayed": False}


def verify_collection_snapshot(root: Path, manifest_path: Path) -> dict:
    """Check raw and derived-file integrity without requesting anything."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    files = [
        {"path": source["raw_file"], "sha256": source["sha256"]}
        for source in manifest["source_files"]
    ] + manifest.get("outputs", [])
    for record in files:
        file = project_path(root, record["path"])
        if not file.is_file() or sha256(file.read_bytes()) != record["sha256"]:
            raise SourceError(f"Missing or modified snapshot file: {record['path']}")
    return {
        "dataset_version": manifest["dataset_version"],
        "verified_files": len(files), "raw_files": len(manifest["source_files"]),
        "network_requests": 0, "status": "verified",
    }
