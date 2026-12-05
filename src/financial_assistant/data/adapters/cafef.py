"""Read the public endpoints used by CafeF's financial statement web page.

Endpoint evidence: https://cafef.vn/du-lieu/hose/hpg-tai-chinh.chn
Raw JSON is preserved; this adapter does not standardize financial numbers.
"""

import json

from ..storage import SourceError

FINANCIAL_BASE = "https://apiweb.cafef.vn/api/v1/BCTC/"
PROFILE_URL = "https://cafef.vn/du-lieu/Ajax/PageNew/CompanyIntro.ashx"
ENDPOINTS = {"summary": "GetReportSummary", "cashflow": "GetReportLCTT"}
BLOCKS = {"summary": {"CDKT", "KQKD"}, "cashflow": {"HDKD", "HDDT", "HDTC"}}


def profile_request(ticker):
    return PROFILE_URL, {"Symbol": ticker}


def financial_request(ticker, resource, page, size, type_time="QUY"):
    """``type_time``: ``QUY`` (quarterly) or ``NAM`` (annual, audited where available)."""
    if type_time not in ("QUY", "NAM"):
        raise ValueError("type_time must be QUY or NAM")
    return FINANCIAL_BASE + ENDPOINTS[resource], {
        "symbol": ticker, "pageIndex": page, "pageSize": size,
        "reportType": "ALL", "TypeTime": type_time,
    }


# Annual report types: the second letter K marks an audited (kiểm toán) report.
ANNUAL_REPORT_TYPES = {"HK": ("consolidated", True), "K": ("standalone", True),
                       "H": ("consolidated", False), "N": ("standalone", False)}


def inspect_annual_page(payload, ticker, resource):
    """Source-native annual rows (quater == 0); amounts are not converted here."""
    value = payload.get("value")
    if payload.get("isSuccess") is not True or not isinstance(value, dict):
        raise SourceError("Financial response schema changed.")
    if not isinstance(value.get("templace"), list) or not isinstance(value.get("data"), list):
        raise SourceError("Missing CafeF template/data blocks.")
    labels = {(block["code"], item["code"]): item.get("name", "")
              for block in value["templace"] for item in block.get("data", [])}
    rows = []
    for block in value["data"]:
        code = block.get("code")
        if code not in BLOCKS[resource]:
            continue
        for period in block.get("data", []):
            if str(period.get("symbol", "")).upper() != ticker:
                raise SourceError("Financial payload contains a different ticker.")
            year = period.get("year")
            if isinstance(year, bool) or not isinstance(year, int) or period.get("quater") not in (0, None):
                raise SourceError("Unexpected annual year/quarter fields.")
            for item in period.get("data", []):
                raw = item.get("value")
                rows.append({
                    "ticker": ticker, "provider_block": code, "provider_year": year,
                    "provider_period_label": period.get("time"), "provider_report_type": period.get("type"),
                    "metric_code": str(item.get("code", "")),
                    "metric_name": labels.get((code, item.get("code")), ""),
                    "raw_value_text": None if raw is None else json.dumps(raw, ensure_ascii=False, allow_nan=False),
                    "provider_unit": value.get("unit"),
                })
    return rows


def read_profile(payload, ticker):
    data = payload.get("Data")
    if not isinstance(data, dict) or str(data.get("Symbol", "")).upper() != ticker:
        raise SourceError("Profile ticker/schema mismatch.")
    return {
        "ticker": ticker, "company_name": data.get("Name"),
        "company_website": data.get("Web"), "company_intro": data.get("Intro"),
    }


def inspect_financial_page(payload, ticker, resource):
    """Return source-native period/metric inventory, without converting amounts."""
    value = payload.get("value")
    if payload.get("isSuccess") is not True or not isinstance(value, dict):
        raise SourceError("Financial response schema changed.")
    if not isinstance(value.get("templace"), list) or not isinstance(value.get("data"), list):
        raise SourceError("Missing CafeF template/data blocks.")
    labels = {
        (block["code"], item["code"]): item.get("name", "")
        for block in value["templace"] for item in block.get("data", [])
    }
    rows, period_years = [], []
    for block in value["data"]:
        code = block.get("code")
        if code not in BLOCKS[resource]:
            continue
        for period in block.get("data", []):
            if str(period.get("symbol", "")).upper() != ticker:
                raise SourceError("Financial payload contains a different ticker.")
            year, quarter = period.get("year"), period.get("quater")
            if isinstance(year, bool) or not isinstance(year, int) or quarter not in (1, 2, 3, 4):
                raise SourceError("Unexpected fiscal year/quarter fields.")
            period_years.append(year)
            for item in period.get("data", []):
                raw = item.get("value")
                # Strings retain integer precision and the distinction from missing.
                text = None if raw is None else json.dumps(raw, ensure_ascii=False, allow_nan=False)
                rows.append({
                    "ticker": ticker, "provider_block": code,
                    "provider_year": year, "provider_quarter": quarter,
                    "provider_period_label": period.get("time"),
                    "provider_report_type": period.get("type"),
                    "metric_code": str(item.get("code", "")),
                    "metric_name": labels.get((code, item.get("code")), ""),
                    "raw_value_text": text,
                    "provider_unit": value.get("unit"),
                    "published_at": None, "available_at": None,
                    "historical_revision_id": None,
                    "period_basis": "source_native_not_normalized",
                    "fiscal_calendar_status": "not_verified",
                })
    return rows, period_years
