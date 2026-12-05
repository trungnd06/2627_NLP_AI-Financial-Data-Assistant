"""Step 03: one analytics table, versioned feature records and lineage.

Outputs (``data/features/<feature_version>/``):

* ``analytics.parquet`` – one row per company × quarter on a single statement basis, money in
  tỷ đồng (float) and ratios in %; this is the ``df`` that Text-to-Pandas queries.
* ``financial_features.parquet`` – long contract ``03 → 06`` (feature_record_id, value,
  formula_version, source_observation_ids, available_at, quality_flags).
* ``feature_lineage.parquet`` – feature_record_id → every source observation.
* ``companies.parquet`` – company master with ICB industries and sampling role.
* ``data_dictionary.json`` and ``coverage_by_industry.csv``.
"""

from datetime import timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from .storage import sha256, utc_now
from ..utils.paths import project_path

MONEY = {
    "revenue": "revenue", "net_income": "net_income", "net_income_parent": "net_income_parent",
    "total_assets": "total_assets", "total_liabilities": "total_liabilities", "equity": "equity",
    "operating_cash_flow_quarter": "cfo",
}
EXTRA_FLOWS = {"investing_cash_flow_quarter": "cfi", "financing_cash_flow_quarter": "cff"}

DICTIONARY = {
    "ticker": ("Mã chứng khoán", "", "chuỗi in hoa, ví dụ HPG"),
    "company_name": ("Tên doanh nghiệp", "", "theo hồ sơ CafeF/VNDirect"),
    "short_name": ("Tên ngắn", "", ""),
    "floor": ("Sàn niêm yết", "", "HOSE, HNX hoặc UPCOM"),
    "industry": ("Ngành ICB cấp 2", "", "ví dụ 'Tài nguyên', 'Xây dựng & Vật liệu'"),
    "industry_code": ("Mã ngành ICB cấp 2", "", ""),
    "sector_l1": ("Ngành ICB cấp 1", "", ""),
    "subindustry": ("Phân ngành ICB cấp 4", "", "ví dụ 'Thép', 'Dịch vụ máy tính'"),
    "sample_role": ("Vai trò trong mẫu", "", "pilot, risk_candidate hoặc matched_control; không phải nhãn sai phạm"),
    "year": ("Năm (theo nhãn nguồn)", "", "giả định năm dương lịch"),
    "quarter": ("Quý 1–4", "", ""),
    "period": ("Kỳ dạng 'YYYYQn'", "", "ví dụ '2025Q3'"),
    "period_end": ("Ngày cuối quý (giả định lịch dương)", "", ""),
    "report_type": ("Loại báo cáo", "", "consolidated (hợp nhất) hoặc standalone (riêng lẻ)"),
    "revenue": ("Doanh thu thuần trong quý", "tỷ đồng", "KQKD mã 10"),
    "net_income": ("Lợi nhuận sau thuế trong quý (LNST)", "tỷ đồng", "KQKD mã 60"),
    "net_income_parent": ("LNST của cổ đông công ty mẹ", "tỷ đồng", ""),
    "total_assets": ("Tổng tài sản cuối quý", "tỷ đồng", "CĐKT mã 270"),
    "total_liabilities": ("Nợ phải trả cuối quý", "tỷ đồng", "CĐKT mã 300"),
    "equity": ("Vốn chủ sở hữu cuối quý", "tỷ đồng", "CĐKT mã 400"),
    "cfo": ("Lưu chuyển tiền thuần từ HĐKD trong quý", "tỷ đồng", "tách từ số lũy kế; Q1 = lũy kế"),
    "cfi": ("Lưu chuyển tiền thuần từ HĐ đầu tư trong quý", "tỷ đồng", ""),
    "cff": ("Lưu chuyển tiền thuần từ HĐ tài chính trong quý", "tỷ đồng", ""),
    "net_margin": ("Biên lợi nhuận ròng", "%", "net_income / revenue × 100; null nếu revenue ≤ 0"),
    "roa": ("ROA quý", "%", "net_income / total_assets × 100"),
    "roe": ("ROE quý", "%", "net_income / equity × 100; null nếu equity ≤ 0"),
    "debt_to_assets": ("Nợ phải trả / Tổng tài sản", "%", "total_liabilities / total_assets × 100"),
    "debt_to_equity": ("Nợ phải trả / Vốn chủ", "lần", "null nếu equity ≤ 0"),
    "equity_ratio": ("Vốn chủ / Tổng tài sản", "%", ""),
    "cfo_to_assets": ("CFO / Tổng tài sản", "%", ""),
    "accruals_to_assets": ("Dồn tích (LNST − CFO) / Tổng tài sản", "%", "Sloan accruals"),
    "revenue_yoy": ("Tăng trưởng doanh thu cùng kỳ", "%", "so với cùng quý năm trước; null nếu kỳ gốc ≤ 1 tỷ"),
    "net_income_yoy": ("Tăng trưởng LNST cùng kỳ", "%", "null nếu LNST kỳ gốc ≤ 1 tỷ"),
    "revenue_qoq": ("Tăng trưởng doanh thu so với quý trước", "%", ""),
    "is_loss": ("Lỗ trong quý (LNST < 0)", "bool", ""),
    "negative_cfo": ("CFO âm trong quý", "bool", ""),
    "negative_equity": ("Vốn chủ sở hữu âm", "bool", ""),
    "core_complete": ("Đủ 6 chỉ tiêu cốt lõi", "bool", ""),
    "balance_status": ("Kiểm tra Tài sản = Nợ + Vốn chủ", "", "passed/failed/not_testable"),
    "available_at": ("Thời điểm giả định số liệu khả dụng", "", "proxy hạn công bố, không phải ngày công bố thực"),
    # dfy (annual) only
    "quarters_reported": ("Số quý có báo cáo trong năm", "", "0–4"),
    "annual_source": ("Nguồn số liệu năm", "", "audited_annual, annual_statement, quarterly_sum, mixed hoặc missing"),
    "annual_report_type": ("Loại BCTC năm của nguồn", "", "HK/K = đã kiểm toán hợp nhất/riêng lẻ"),
    "audited": ("Lợi nhuận năm lấy từ BCTC đã kiểm toán", "bool", ""),
    "net_income_quarter_sum": ("Tổng LNST 4 báo cáo quý", "tỷ đồng", "null nếu thiếu quý"),
    "audit_adjustment_ni": ("Chênh lệch LNST sau kiểm toán so với tổng 4 quý", "tỷ đồng",
                            "LNST kiểm toán − tổng LNST 4 quý"),
    "audit_adjustment_pct": ("Chênh lệch LNST sau kiểm toán", "%", "so với |tổng 4 quý|; null nếu gốc ≤ 1 tỷ"),
}
RATIOS = ["net_margin", "roa", "roe", "debt_to_assets", "debt_to_equity", "equity_ratio",
          "cfo_to_assets", "accruals_to_assets", "revenue_yoy", "net_income_yoy", "revenue_qoq"]


def load_feature_config(path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    policy = config["availability_policy"]
    if policy["mode"] != "statutory_deadline_proxy" or not 1 <= int(policy["lag_days"]) <= 120:
        raise ValueError("Unsupported availability policy.")
    ZoneInfo(policy["timezone"])
    return config


def quarter_end(year: int, quarter: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=3 * quarter, day=1) + pd.offsets.MonthEnd(0)


def proxy_available_at(year: int, quarter: int, policy: dict) -> pd.Timestamp:
    """Start of the day after quarter end + lag, in the configured timezone."""
    end = quarter_end(year, quarter)
    day = (end + timedelta(days=int(policy["lag_days"]) + 1)).normalize()
    return day.tz_localize(ZoneInfo(policy["timezone"]))


def _to_float(value, divisor):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, Decimal):
        return float(value / Decimal(divisor))
    return float(value) / divisor


REPORT_TYPE_POLICY = "latest_coverage_then_eligible_then_consolidated"


def choose_report_types(financials: pd.DataFrame, policy: str = REPORT_TYPE_POLICY) -> dict:
    """One statement basis per company (no switching inside a sequence).

    The basis that reaches the company's most recent eligible period wins, so a firm that stopped
    consolidating (e.g. DHG after divesting its subsidiaries) is analysed on the standalone statements it
    still publishes; ties → more eligible periods → consolidated.
    """
    if policy != REPORT_TYPE_POLICY:
        raise ValueError(f"Unknown report_type_policy {policy!r}")
    work = financials.assign(_c=financials.report_type.eq("consolidated"),
                             _p=(financials.provider_year * 4 + financials.provider_quarter)
                             .where(financials.exploration_eligible.astype(bool)))
    scores = (work.groupby(["ticker", "provider_report_type"])
              .agg(eligible=("exploration_eligible", "sum"), complete=("core_metrics_complete", "sum"),
                   consolidated=("_c", "max"), latest=("_p", "max"))
              .reset_index())
    keys = ["latest", "eligible", "complete", "consolidated"]
    scores = scores.sort_values(["ticker"] + keys, ascending=[True] + [False] * len(keys), na_position="last")
    return scores.drop_duplicates("ticker").set_index("ticker").provider_report_type.to_dict()


def build_companies(processed_companies, industry_map, root, config) -> pd.DataFrame:
    roles = {t: "pilot" for t in config["pilot_tickers"]}
    evidence = {}
    for role, rel in config["universes"].items():
        payload = json.loads(project_path(root, rel).read_text(encoding="utf-8"))
        for item in payload["companies"]:
            roles.setdefault(item["ticker"], role)
            if role == "risk_candidate":
                evidence[item["ticker"]] = {"primary_evidence": item.get("primary_evidence"),
                                            "evidence_priority": item.get("priority"),
                                            "evidence_summary": item.get("reason_summary")}
    imap = industry_map.set_index("ticker")
    rows = []
    for row in processed_companies.to_dict("records"):
        ticker = row["ticker"]
        ref = imap.loc[ticker].to_dict() if ticker in imap.index else {}
        rows.append({
            "ticker": ticker,
            "company_name": row.get("company_name") or ref.get("company_name"),
            "short_name": ref.get("short_name") or row.get("company_name"),
            "floor": ref.get("floor"), "listed_date": ref.get("listed_date"),
            "industry": ref.get("icb_l2_name") or "Chưa phân loại",
            "industry_code": ref.get("icb_l2_code") or "0000",
            "industry_en": ref.get("icb_l2_name_en"),
            "sector_l1": ref.get("icb_l1_name"), "industry_l3": ref.get("icb_l3_name"),
            "subindustry": ref.get("icb_l4_name"),
            "sample_role": roles.get(ticker, "unknown"),
            "industry_source": "vndirect_icb_current" if ref else "missing",
            "website": row.get("company_website"),
            **evidence.get(ticker, {"primary_evidence": None, "evidence_priority": None, "evidence_summary": None}),
        })
    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


def build_analytics(financials, observations, companies, config) -> pd.DataFrame:
    divisor = int(config["money_divisor"])
    policy = config["availability_policy"]
    chosen = choose_report_types(financials, config.get("report_type_policy", REPORT_TYPE_POLICY))
    fin = financials.loc[financials.provider_report_type.eq(financials.ticker.map(chosen))].copy()
    extra = observations.loc[observations.selected & ~observations.quarantined
                             & observations.metric_id.isin(EXTRA_FLOWS),
                             ["ticker", "provider_year", "provider_quarter", "provider_report_type",
                              "metric_id", "value_vnd", "observation_id"]]
    extra_values = {(r.ticker, r.provider_year, r.provider_quarter, r.provider_report_type, r.metric_id):
                    (r.value_vnd, r.observation_id) for r in extra.itertuples()}
    rows = []
    for r in fin.to_dict("records"):
        key = (r["ticker"], r["provider_year"], r["provider_quarter"], r["provider_report_type"])
        out = {"ticker": r["ticker"], "year": int(r["provider_year"]), "quarter": int(r["provider_quarter"]),
               "report_type": r["report_type"], "provider_report_type": r["provider_report_type"],
               "balance_status": r["balance_status"], "core_complete": bool(r["core_metrics_complete"]),
               "exploration_eligible": bool(r["exploration_eligible"]),
               "financial_record_id": r["financial_record_id"]}
        ids = json.loads(r["source_observation_ids"])
        for source, target in MONEY.items():
            out[target] = _to_float(r.get(source), divisor)
        for source, target in EXTRA_FLOWS.items():
            value, oid = extra_values.get(key + (source,), (None, None))
            out[target] = _to_float(value, divisor)
            if oid:
                ids.append(oid)
        out["source_observation_ids"] = json.dumps(sorted(set(ids)))
        flags = set(filter(None, str(r["quality_flags"]).split("|"))) | {"fiscal_calendar_assumed",
                                                                          "availability_proxy"}
        out["quality_flags"] = "|".join(sorted(flags))
        rows.append(out)
    df = pd.DataFrame(rows)
    df["period"] = df.year.astype(str) + "Q" + df.quarter.astype(str)
    df["period_index"] = df.year * 4 + df.quarter - 1
    df["period_end"] = [quarter_end(y, q) for y, q in zip(df.year, df.quarter)]
    df["available_at"] = [proxy_available_at(y, q, policy) for y, q in zip(df.year, df.quarter)]
    df = df.sort_values(["ticker", "period_index"]).reset_index(drop=True)

    def ratio(num, den, positive_den=True, scale=100.0):
        den_ok = den > 0 if positive_den else den != 0
        return np.where(den_ok & num.notna() & den.notna(), num / den.where(den_ok) * scale, np.nan)

    df["net_margin"] = ratio(df.net_income, df.revenue)
    df["roa"] = ratio(df.net_income, df.total_assets)
    df["roe"] = ratio(df.net_income, df.equity)
    df["debt_to_assets"] = ratio(df.total_liabilities, df.total_assets)
    df["debt_to_equity"] = ratio(df.total_liabilities, df.equity, scale=1.0)
    df["equity_ratio"] = ratio(df.equity, df.total_assets)
    df["cfo_to_assets"] = ratio(df.cfo, df.total_assets)
    df["accruals_to_assets"] = ratio(df.net_income - df.cfo, df.total_assets)
    # Lags by period_index, never by row position (missing quarters must not shift data).
    base = float(config["growth_min_base_ty_dong"])
    lookup = df.set_index(["ticker", "period_index"])
    for lag, suffix in ((4, "yoy"), (1, "qoq")):
        keys = list(zip(df.ticker, df.period_index - lag))
        prev = lookup.reindex(keys)
        prev_rev = prev.revenue.to_numpy()
        prev_ni = prev.net_income.to_numpy()
        df[f"_prev_rev_{suffix}"] = prev_rev
        df[f"_prev_ids_{suffix}"] = prev.source_observation_ids.to_numpy()
        df[f"revenue_{suffix}"] = np.where(prev_rev > base, (df.revenue / prev_rev - 1) * 100, np.nan)
        if suffix == "yoy":
            df["net_income_yoy"] = np.where(prev_ni > base, (df.net_income / prev_ni - 1) * 100, np.nan)
    df["is_loss"] = df.net_income < 0
    df["negative_cfo"] = df.cfo < 0
    df["negative_equity"] = df.equity < 0
    for col, source in (("is_loss", "net_income"), ("negative_cfo", "cfo"), ("negative_equity", "equity")):
        df[col] = df[col].astype("boolean").mask(df[source].isna())
    df = df.merge(companies[["ticker", "company_name", "short_name", "floor", "industry", "industry_code",
                             "sector_l1", "subindustry", "sample_role"]], on="ticker", how="left")
    return df


FLOW_COLUMNS = ["revenue", "net_income", "net_income_parent", "cfo", "cfi", "cff"]
STOCK_COLUMNS = ["total_assets", "total_liabilities", "equity"]
COMPANY_COLUMNS = ["ticker", "company_name", "short_name", "floor", "industry", "industry_code",
                   "sector_l1", "subindustry", "sample_role"]


ANNUAL_PREFERENCE = {"consolidated": ("HK", "H"), "standalone": ("K", "N")}
CORE_ANNUAL = ["revenue", "net_income", "total_assets", "total_liabilities", "equity", "cfo"]


def select_annual_statements(statements: pd.DataFrame | None, basis_by_ticker: dict, divisor: float) -> pd.DataFrame:
    """One annual statement per ticker × year on the company's quarterly basis, audited first.

    ``statements`` is :func:`financial_assistant.data.annual.normalize_annual` output (VND). The basis
    is never switched: a company analysed on consolidated quarters only takes consolidated annuals.
    """
    columns = ["ticker", "year", "annual_report_type", "audited"] + FLOW_COLUMNS + STOCK_COLUMNS
    if statements is None or statements.empty:
        return pd.DataFrame(columns=columns)
    s = statements.loc[statements.basis.eq(statements.ticker.map(basis_by_ticker))].copy()
    s["_rank"] = [ANNUAL_PREFERENCE.get(b, ()).index(t) if t in ANNUAL_PREFERENCE.get(b, ()) else 9
                  for b, t in zip(s.basis, s.provider_report_type)]
    s = s.loc[s._rank < 9].sort_values(["ticker", "year", "_rank"]).drop_duplicates(["ticker", "year"])
    for col in FLOW_COLUMNS + STOCK_COLUMNS:
        s[col] = pd.to_numeric(s[col], errors="coerce") / divisor
    return s.rename(columns={"provider_report_type": "annual_report_type"})[columns].reset_index(drop=True)


def build_annual(df: pd.DataFrame, min_base: float = 1.0, statements: pd.DataFrame | None = None,
                 divisor: float = 1e9) -> pd.DataFrame:
    """Annual table ``dfy``.

    Values come from the provider's annual statement (audited ``HK``/``K`` first) on the company's
    quarterly basis; a metric the annual statement lacks falls back to the quarterly data — flows
    summed over exactly 4 reported quarters, stocks at Q4. ``annual_source`` records the outcome and
    ``audit_adjustment_*`` compares the audited net income with the sum of the 4 quarterly reports.
    """
    grouped = df.groupby(["ticker", "year"])
    quarterly = grouped.agg(quarters_reported=("quarter", "nunique")).reset_index()
    for col in FLOW_COLUMNS:
        sums = grouped[col].agg(lambda x: x.sum() if x.notna().sum() == 4 else np.nan)
        quarterly[col] = sums.to_numpy()
    q4 = df.loc[df.quarter.eq(4)].set_index(["ticker", "year"])[STOCK_COLUMNS]
    quarterly = quarterly.join(q4, on=["ticker", "year"])
    quarterly.loc[quarterly.quarters_reported < 4, FLOW_COLUMNS] = np.nan
    basis = df.drop_duplicates("ticker").set_index("ticker").report_type.to_dict()
    official = select_annual_statements(statements, basis, divisor)
    official = official.loc[official.ticker.isin(basis) & official.year.between(df.year.min(), df.year.max())]
    annual = quarterly.merge(official, on=["ticker", "year"], how="outer", suffixes=("_q", ""))
    annual["quarters_reported"] = annual.quarters_reported.fillna(0).astype(int)
    from_official = pd.DataFrame(index=annual.index)
    for col in FLOW_COLUMNS + STOCK_COLUMNS:
        value = pd.to_numeric(annual[col], errors="coerce").astype(float)
        from_official[col] = value.notna()
        annual[col] = value.where(value.notna(), annual[f"{col}_q"])
    core_present = annual[CORE_ANNUAL].notna()
    n_official = (from_official[CORE_ANNUAL] & core_present).sum(axis=1)
    n_present = core_present.sum(axis=1)
    annual["annual_source"] = np.select(
        [n_present.eq(0), n_official.eq(n_present), n_official.eq(0)],
        ["missing", np.where(annual.audited.eq(True), "audited_annual", "annual_statement"), "quarterly_sum"],
        default="mixed")
    annual["audited"] = annual.audited.eq(True) & from_official.net_income
    annual["annual_report_type"] = annual.annual_report_type.where(annual.annual_report_type.notna(), None)
    annual["net_income_quarter_sum"] = annual.net_income_q
    gap = (annual.net_income.where(annual.audited) - annual.net_income_q).round(6)   # float noise → exact 0
    annual["audit_adjustment_ni"] = gap
    annual["audit_adjustment_pct"] = np.where(annual.net_income_q.abs() > min_base,
                                              (gap / annual.net_income_q.abs() * 100).round(4), np.nan)
    annual = annual.drop(columns=[c for c in annual.columns if c.endswith("_q")])

    def safe(num, den, scale=100.0):
        return np.where((den > 0) & num.notna(), num / den.where(den > 0) * scale, np.nan)

    annual["net_margin"] = safe(annual.net_income, annual.revenue)
    annual["roa"] = safe(annual.net_income, annual.total_assets)
    annual["roe"] = safe(annual.net_income, annual.equity)
    annual["debt_to_assets"] = safe(annual.total_liabilities, annual.total_assets)
    annual["debt_to_equity"] = safe(annual.total_liabilities, annual.equity, 1.0)
    annual["equity_ratio"] = safe(annual.equity, annual.total_assets)
    annual["cfo_to_assets"] = safe(annual.cfo, annual.total_assets)
    prev = annual.set_index(["ticker", "year"]).reindex(list(zip(annual.ticker, annual.year - 1)))
    annual["revenue_yoy"] = np.where(prev.revenue.to_numpy() > min_base,
                                     (annual.revenue / prev.revenue.to_numpy() - 1) * 100, np.nan)
    annual["net_income_yoy"] = np.where(prev.net_income.to_numpy() > min_base,
                                        (annual.net_income / prev.net_income.to_numpy() - 1) * 100, np.nan)
    annual["is_loss"] = (annual.net_income < 0).astype("boolean").mask(annual.net_income.isna())
    annual["negative_cfo"] = (annual.cfo < 0).astype("boolean").mask(annual.cfo.isna())
    annual["negative_equity"] = (annual.equity < 0).astype("boolean").mask(annual.equity.isna())
    companies = df.drop_duplicates("ticker")[COMPANY_COLUMNS + ["report_type"]]
    return companies.merge(annual, on="ticker").sort_values(["ticker", "year"]).reset_index(drop=True)


def build_feature_records(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    records, lineage = [], []
    version = config["formula_version"]
    for row in df.to_dict("records"):
        own_ids = json.loads(row["source_observation_ids"])
        for name in RATIOS + ["cfo", "cfi", "cff", "revenue", "net_income", "total_assets",
                              "total_liabilities", "equity"]:
            value = row[name]
            ids = list(own_ids)
            flags = []
            if name.endswith("_yoy") or name.endswith("_qoq"):
                suffix = name.rsplit("_", 1)[1]
                prev_ids = row[f"_prev_ids_{suffix}"]
                if isinstance(prev_ids, str):
                    ids += json.loads(prev_ids)
                else:
                    flags.append("missing_base_period")
            if value is None or (isinstance(value, float) and np.isnan(value)):
                flags.append("undefined_or_missing")
            unit = DICTIONARY[name][1] or "ty_dong"
            fid = hashlib.sha256(json.dumps([row["ticker"], row["period"], row["provider_report_type"], name,
                                             version, sorted(ids)]).encode()).hexdigest()
            records.append({
                "feature_record_id": fid, "ticker": row["ticker"],
                "fiscal_period_id": f"provider:{row['period']}", "report_type": row["report_type"],
                "feature_name": name, "value": None if (isinstance(value, float) and np.isnan(value)) else float(value),
                "unit": unit, "formula_version": version, "source_observation_ids": json.dumps(sorted(set(ids))),
                "available_at": row["available_at"], "availability_basis": "statutory_deadline_proxy",
                "quality_flags": "|".join(sorted(set(flags) | set(row["quality_flags"].split("|")))),
            })
            lineage += [{"feature_record_id": fid, "source_observation_id": i} for i in sorted(set(ids))]
    return pd.DataFrame(records), pd.DataFrame(lineage).drop_duplicates()


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["industry", "sample_role"]).agg(
        companies=("ticker", "nunique"), company_quarters=("ticker", "size"),
        core_complete=("core_complete", "mean"), loss_rate=("is_loss", "mean"),
        negative_cfo_rate=("negative_cfo", "mean"))
        .round(3).reset_index().sort_values(["industry", "sample_role"]))


def load_annual_statements(root, config) -> pd.DataFrame | None:
    """Normalized annual statements (``annual_statements.parquet``) when ``input_annual_version`` is set."""
    version = config.get("input_annual_version")
    if not version:
        return None
    path = project_path(root, f"data/processed/{version}/annual_statements.parquet")
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path} — chạy scripts/normalize_annual.py.")
    return pd.read_parquet(path)


def run_features(root, config_path) -> dict:
    root = Path(root).resolve()
    config = load_feature_config(config_path)
    processed = project_path(root, f"data/processed/{config['input_processed_version']}")
    financials = pd.read_parquet(processed / "financials.parquet")
    observations = pd.read_parquet(processed / "observations.parquet",
                                   columns=["ticker", "provider_year", "provider_quarter", "provider_report_type",
                                            "metric_id", "value_vnd", "observation_id", "selected", "quarantined"])
    processed_companies = pd.read_parquet(processed / "companies.parquet")
    industry_map = pd.read_parquet(project_path(root, f"data/metadata/{config['reference_version']}/industry_map.parquet"))
    companies = build_companies(processed_companies, industry_map, root, config)
    df = build_analytics(financials, observations, companies, config)
    features, lineage = build_feature_records(df, config)
    analytics = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    out = project_path(root, f"data/features/{config['feature_version']}")
    out.mkdir(parents=True, exist_ok=True)
    analytics.to_parquet(out / "analytics.parquet", index=False)
    statements = load_annual_statements(root, config)
    annual = build_annual(analytics, float(config["growth_min_base_ty_dong"]), statements,
                          float(config["money_divisor"]))
    annual.to_parquet(out / "annual.parquet", index=False)
    features.to_parquet(out / "financial_features.parquet", index=False)
    lineage.to_parquet(out / "feature_lineage.parquet", index=False)
    companies.to_parquet(out / "companies.parquet", index=False)
    coverage = coverage_table(analytics)
    coverage.to_csv(out / "coverage_by_industry.csv", index=False, encoding="utf-8-sig")
    dictionary = {name: {"description": d, "unit": u, "note": n} for name, (d, u, n) in DICTIONARY.items()}
    (out / "data_dictionary.json").write_text(json.dumps({
        "feature_version": config["feature_version"], "formula_version": config["formula_version"],
        "money_unit": "tỷ đồng (1e9 VND)", "columns": dictionary,
        "availability_policy": config["availability_policy"],
        "report_type_policy": config["report_type_policy"],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "companies": int(analytics.ticker.nunique()), "company_quarters": len(analytics),
        "core_complete_rows": int(analytics.core_complete.sum()),
        "periods": sorted(analytics.period.unique().tolist()),
        "roles": analytics.drop_duplicates("ticker").sample_role.value_counts().to_dict(),
        "industries": int(analytics.industry.nunique()), "feature_records": len(features),
        "lineage_links": len(lineage),
        "annual": {"company_years": len(annual), "by_source": annual.annual_source.value_counts().to_dict(),
                   "net_income_by_year": annual.loc[annual.net_income.notna()].groupby("year").ticker.nunique()
                   .to_dict()},
    }
    manifest = {
        "schema_version": 1, "feature_version": config["feature_version"], "created_at": utc_now(),
        "config": config, "inputs": {
            "processed_manifest": f"artifacts/manifests/{config['input_processed_version']}/normalization_manifest.json",
            "reference_manifest": f"artifacts/manifests/{config['reference_version']}/reference_manifest.json",
            **({"annual_manifest": f"artifacts/manifests/{config['input_annual_version']}/annual_manifest.json"}
               if config.get("input_annual_version") else {})},
        "outputs": [{"path": str(p.relative_to(root)).replace("\\", "/"), "sha256": sha256(p.read_bytes())}
                    for p in sorted(out.iterdir()) if p.is_file()],
        "summary": summary, "point_in_time_eligible": False,
        "research_mode": "retrospective_with_statutory_deadline_proxy",
    }
    manifest_path = project_path(root, f"artifacts/manifests/{config['feature_version']}/features_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return {"analytics": analytics, "annual": annual, "features": features, "lineage": lineage, "companies": companies,
            "coverage": coverage, "summary": summary, "manifest_path": manifest_path, "output_root": out}


def load_analytics(root, feature_version: str) -> dict:
    """Return {'df': quarterly, 'dfy': annual, 'companies': master} for the assistant."""
    out = project_path(root, f"data/features/{feature_version}")
    if not (out / "analytics.parquet").is_file():
        raise FileNotFoundError(f"Thiếu {out}/analytics.parquet — chạy bước 03 (scripts/build_features.py).")
    return {"df": pd.read_parquet(out / "analytics.parquet"), "dfy": pd.read_parquet(out / "annual.parquet"),
            "companies": pd.read_parquet(out / "companies.parquet")}
