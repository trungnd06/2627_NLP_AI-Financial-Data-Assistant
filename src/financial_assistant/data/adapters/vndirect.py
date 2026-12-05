"""Read VNDirect's public FinFo reference endpoints (ICB classification and listings).

Evidence: https://api-finfo.vndirect.com.vn/v4/industry_classification and /v4/stocks.
The classification is the provider's *current* ICB mapping at collection time. It is not a
historical classification archive; downstream code records it as ``as_of_collection``.
"""

from ..storage import SourceError

BASE = "https://api-finfo.vndirect.com.vn/v4/"
NON_FINANCIAL_EXCLUDED_L2 = {"8300", "8500", "8700"}  # Banks, Insurance, Financial services


def classification_request(level: int):
    return BASE + "industry_classification", {"q": f"industryLevel:{level}", "size": 200}


def stocks_request(floor: str):
    return BASE + "stocks", {"q": f"type:STOCK~floor:{floor}~status:listed", "size": 2000}


def read_classification(payload: dict, level: int) -> list[dict]:
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise SourceError("ICB classification schema changed.")
    out = []
    for row in rows:
        if str(row.get("industryLevel")) != str(level):
            raise SourceError("Unexpected ICB level in response.")
        tickers = [t.strip().upper() for t in str(row.get("codeList") or "").split(",") if t.strip()]
        out.append({
            "industry_code": str(row["industryCode"]), "level": level,
            "parent_code": row.get("higherLevelCode"),
            "name_vi": " ".join(str(row.get("vietnameseName", "")).split()),
            "name_en": " ".join(str(row.get("englishName", "")).split()),
            "tickers": tickers,
        })
    return out


def read_stocks(payload: dict) -> list[dict]:
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise SourceError("Stock listing schema changed.")
    return [{
        "ticker": str(r.get("code", "")).upper(), "floor": r.get("floor"),
        "company_name": r.get("companyName"), "short_name": r.get("shortName"),
        "company_name_en": r.get("companyNameEng"), "listed_date": r.get("listedDate"),
        "index_code": r.get("indexCode"), "status": r.get("status"),
    } for r in rows if r.get("type") == "STOCK"]
