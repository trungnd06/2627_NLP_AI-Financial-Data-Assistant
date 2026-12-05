"""Check normalized tables without interpreting anomalies as corporate misconduct."""

from collections import Counter
from decimal import Decimal

import pandas as pd

CORE_COLUMNS = ["revenue", "net_income", "total_assets", "total_liabilities", "equity",
                "operating_cash_flow_quarter"]


def check_balances(financials, config):
    rows = []
    for row in financials.to_dict("records"):
        a, debt, equity = (row.get(k) for k in ("total_assets", "total_liabilities", "equity"))
        status, difference = "not_testable", None
        if all(isinstance(v, Decimal) for v in (a, debt, equity)):
            difference = a - debt - equity
            tolerance = max(Decimal(config["balance_absolute_tolerance_vnd"]),
                            abs(a) * Decimal(config["balance_relative_tolerance"]))
            status = "passed" if abs(difference) <= tolerance else "failed"
        rows.append({"financial_record_id": row["financial_record_id"], "ticker": row["ticker"],
                     "provider_year": row["provider_year"], "provider_quarter": row["provider_quarter"],
                     "report_type": row["report_type"], "balance_status": status,
                     "balance_difference_vnd": None if difference is None else format(difference, "f")})
    return pd.DataFrame(rows)


def quality_report(observations, financials, companies, issues, balances, stats):
    counts = Counter()
    for text in observations["quality_flags"]:
        counts.update(filter(None, text.split("|")))
    complete = financials[CORE_COLUMNS].notna().all(axis=1)
    return {
        **stats, "observations": len(observations), "financial_records": len(financials),
        "configured_companies": len(companies), "companies_in_financials": int(financials.ticker.nunique()),
        "complete_core_records": int(complete.sum()),
        "balance_status_counts": balances.balance_status.value_counts().to_dict(),
        "quality_flag_counts": dict(counts), "raw_numeric_issues": len(issues),
        "selected_observations": int(observations.selected.sum()),
        "quarantined_observations": int(observations.quarantined.sum()),
        "ready_for_step03_exploration": bool(complete.any()),
        "strict_normalization_complete": bool(
            len(observations) and observations.quality_flags.eq("").all()
            and complete.all() and companies.industry_status.eq("verified").all()
            and balances.balance_status.eq("passed").all()),
        "point_in_time_eligible": bool(len(observations) and observations.available_at.notna().all()),
        "research_mode": "retrospective_provisional",
        "limitations": [
            "Default VND scale, H/N mapping and flow bases are explicitly provisional outside reviewed anchors.",
            "Unknown fiscal calendars retain provider period labels; no calendar dates are invented.",
            "Provisional quarterly cash flow differences use provider year/quarter ordering; validate fiscal boundaries before research use.",
            "A quality issue or accounting difference does not establish fraud or a financial reporting violation.",
            "An HPG spot check does not validate all companies, periods or individual statements.",
            "No historical filing/revision archive is supplied; publication and availability dates remain unknown.",
        ],
    }
