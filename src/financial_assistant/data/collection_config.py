"""Validate a bounded pilot or an explicitly configured expansion before requests."""

from pathlib import Path
import hashlib
import json
import re
from urllib.parse import urlparse

import yaml


def load_collection_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get("provider") != "cafef":
        raise ValueError("Step 01 currently supports the CafeF public adapter.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(config.get("dataset_version", ""))):
        raise ValueError("Invalid dataset_version.")
    bounds = {
        "start_year": (2000, 2100), "end_year": (2000, 2100),
        "page_size": (4, 40), "max_pages": (1, 3),
        "timeout_seconds": (1, 60), "max_attempts": (1, 3),
        "minimum_pilot_companies": (1, 200), "minimum_quarters_per_company": (1, 40),
    }
    for key, (low, high) in bounds.items():
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"Invalid collection setting: {key}.")
    if config["start_year"] > config["end_year"]:
        raise ValueError("start_year must not exceed end_year.")
    interval = config.get("request_interval_seconds")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not 0.2 <= interval <= 10:
        raise ValueError("request_interval_seconds must be in [0.2, 10].")
    companies = config.get("companies")
    mode = config.get("collection_mode", "pilot")
    if mode not in ("pilot", "expanded"):
        raise ValueError("collection_mode must be pilot or expanded.")
    if not isinstance(companies, list):
        raise ValueError("companies must be a list.")
    if config.get("universe_manifest"):
        if mode != "expanded":
            raise ValueError("A universe manifest requires collection_mode: expanded.")
        config_dir = Path(path).resolve().parent
        manifest_path = (config_dir / config["universe_manifest"]).resolve()
        if not manifest_path.is_relative_to(config_dir):
            raise ValueError("Universe manifest must stay inside the configuration directory.")
        body = manifest_path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if digest != config.get("universe_sha256"):
            raise ValueError("Universe checksum changed; review it and set a new dataset_version.")
        universe = json.loads(body)
        candidates = universe["companies"]
        if len(candidates) != 100 or len({c["ticker"] for c in candidates}) != 100:
            raise ValueError("Expected exactly 100 distinct expansion candidates.")
        # Evidence categories are sampling metadata, not financial features or fraud labels.
        companies = companies + [{
            "ticker": candidate["ticker"], "company_name": candidate["company_name"],
            "industry_id": "unverified", "industry_name": "Chưa xác minh ngành",
        } for candidate in candidates]
        config["companies"] = companies
    for extra in config.get("additional_universes", []) or []:
        # Further pinned universes, e.g. an industry-matched control sample.
        if mode != "expanded":
            raise ValueError("Additional universes require collection_mode: expanded.")
        config_dir = Path(path).resolve().parent
        extra_path = (config_dir / extra["manifest"]).resolve()
        if not extra_path.is_relative_to(config_dir):
            raise ValueError("Universe manifest must stay inside the configuration directory.")
        body = extra_path.read_bytes()
        if hashlib.sha256(body).hexdigest() != extra.get("sha256"):
            raise ValueError("Additional universe checksum changed; set a new dataset_version.")
        known = {c["ticker"] for c in companies}
        for item in json.loads(body)["companies"]:
            if item["ticker"] in known:
                raise ValueError(f"Ticker appears in two universes: {item['ticker']}.")
            companies.append({
                "ticker": item["ticker"], "company_name": item.get("company_name"),
                "industry_id": f"icb_{item['icb_l2_code']}", "industry_name": item["icb_l2_name"],
                "sample_role": item.get("role", "additional"),
            })
        config["companies"] = companies
    maximum = 10 if mode == "pilot" else 800
    if not 1 <= len(companies) <= maximum:
        raise ValueError(f"Use 1–{maximum} companies for collection_mode={mode}.")
    tickers = []
    for company in companies:
        if not isinstance(company, dict) or not re.fullmatch(r"[A-Z0-9]{3,10}", company.get("ticker", "")):
            raise ValueError("Invalid ticker.")
        if not all(isinstance(company.get(k), str) and company[k] for k in ("industry_id", "industry_name")):
            raise ValueError("Each company needs a project industry grouping.")
        tickers.append(company["ticker"])
    if len(set(tickers)) != len(tickers):
        raise ValueError("Duplicate tickers are not allowed.")
    if config["minimum_pilot_companies"] > len(companies):
        raise ValueError("The pilot threshold exceeds the configured company count.")
    references = config.get("references")
    if not isinstance(references, dict) or not references:
        raise ValueError("Provide issuer documents for spot checks.")
    for identifier, reference in references.items():
        url = urlparse(reference.get("url", ""))
        filename = reference.get("filename", "")
        if url.scheme != "https" or not url.netloc or url.username or url.password:
            raise ValueError(f"Invalid reference URL: {identifier}.")
        if not filename or Path(filename).name != filename or "\\" in filename:
            raise ValueError("Reference filenames must be plain filenames.")
        if reference.get("kind") not in ("pdf", "html"):
            raise ValueError("Reference kind must be pdf or html.")
    checks = config.get("spot_checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("At least one explicit spot check is required.")
    for check in checks:
        if check.get("reference") not in references or check.get("ticker") not in tickers:
            raise ValueError("Spot check refers to an unknown document or ticker.")
        expected = check.get("expected_value")
        if isinstance(expected, bool) or not isinstance(expected, int):
            raise ValueError("Spot-check amounts must be integer VND values.")
    return config
