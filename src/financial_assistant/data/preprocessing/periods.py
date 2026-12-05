"""Resolve calendar dates only from an explicit reviewed provider-period convention."""

import calendar
from datetime import date


def fiscal_period(year, quarter, review):
    result = {
        "fiscal_period_id": f"provider:{year}Q{quarter}",
        "fiscal_year": None, "fiscal_quarter": None,
        "period_start": None, "period_end": None, "calendar_status": "unverified",
    }
    if review.get("calendar_status") != "verified":
        return result
    if review.get("provider_period_convention") != "fiscal_end_year":
        raise ValueError("Only reviewed fiscal_end_year provider convention is supported.")
    end_month = int(review["fiscal_year_end_month"])
    if not 1 <= end_month <= 12 or not 1 <= quarter <= 4:
        raise ValueError("Invalid fiscal month or quarter.")
    start_month = end_month % 12 + 1
    start_year = year if end_month == 12 else year - 1
    index = start_year * 12 + start_month - 1 + (quarter - 1) * 3
    qyear, qmonth0 = divmod(index, 12)
    end_year, end_month0 = divmod(index + 2, 12)
    start = date(qyear, qmonth0 + 1, 1)
    end = date(end_year, end_month0 + 1, calendar.monthrange(end_year, end_month0 + 1)[1])
    result.update(fiscal_period_id=f"FY{year}Q{quarter}", fiscal_year=year,
                  fiscal_quarter=quarter, period_start=start.isoformat(),
                  period_end=end.isoformat(), calendar_status="verified")
    return result
