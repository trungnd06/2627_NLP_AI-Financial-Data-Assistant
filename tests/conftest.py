"""Shared synthetic fixtures: a small, deterministic df/dfy with the same schema as step 03."""

import numpy as np
import pandas as pd
import pytest

COMPANIES = [
    ("HPG", "Hòa Phát", "CTCP Tập đoàn Hòa Phát", "Tài nguyên Cơ bản", "Thép"),
    ("HSG", "Hoa Sen", "CTCP Tập đoàn Hoa Sen", "Tài nguyên Cơ bản", "Thép"),
    ("NKG", "Thép Nam Kim", "CTCP Thép Nam Kim", "Tài nguyên Cơ bản", "Thép"),
    ("VNM", "Vinamilk", "CTCP Sữa Việt Nam", "Thực phẩm & Đồ uống", "Thực phẩm"),
    ("MSN", "Masan", "CTCP Tập đoàn Masan", "Thực phẩm & Đồ uống", "Thực phẩm"),
    ("FPT", "FPT", "CTCP FPT", "Công nghệ", "Phần mềm"),
]


def _frames():
    rng = np.random.default_rng(7)
    rows = []
    for ci, (ticker, short, legal, industry, sub) in enumerate(COMPANIES):
        for year in range(2021, 2026):
            for q in range(1, 5):
                revenue = 1000 * (ci + 1) * (1 + 0.05 * (year - 2021)) + rng.normal(0, 50)
                ni = revenue * (0.08 - 0.03 * ci) + rng.normal(0, 10)
                assets = revenue * 4
                liab = assets * (0.3 + 0.08 * ci)
                cfo = ni * 1.1 + rng.normal(0, 20)
                rows.append({"ticker": ticker, "year": year, "quarter": q, "period": f"{year}Q{q}",
                             "period_index": year * 4 + q - 1, "short_name": short, "company_name": legal,
                             "floor": "HOSE", "industry": industry, "industry_code": f"icb_{ci}", "sector_l1": industry,
                             "subindustry": sub, "sample_role": "pilot", "revenue": revenue, "net_income": ni,
                             "net_income_parent": ni * 0.9, "total_assets": assets, "total_liabilities": liab,
                             "equity": assets - liab, "cfo": cfo, "cfi": -cfo / 2, "cff": -cfo / 3})
    df = pd.DataFrame(rows)
    df = df.loc[~((df.ticker == "FPT") & (df.period == "2025Q4"))].reset_index(drop=True)
    df["net_margin"] = df.net_income / df.revenue * 100
    df["roa"] = df.net_income / df.total_assets * 100
    df["roe"] = df.net_income / df.equity * 100
    df["debt_to_assets"] = df.total_liabilities / df.total_assets * 100
    df["debt_to_equity"] = df.total_liabilities / df.equity
    df["equity_ratio"] = df.equity / df.total_assets * 100
    df["cfo_to_assets"] = df.cfo / df.total_assets * 100
    df["accruals_to_assets"] = (df.net_income - df.cfo) / df.total_assets * 100
    keyed = df.set_index(["ticker", "period_index"])
    prev = keyed.reindex(list(zip(df.ticker, df.period_index - 4)))
    df["revenue_yoy"] = (df.revenue.to_numpy() / prev.revenue.to_numpy() - 1) * 100
    df["net_income_yoy"] = (df.net_income.to_numpy() / prev.net_income.to_numpy() - 1) * 100
    df["is_loss"] = df.net_income < 0
    df["negative_cfo"] = df.cfo < 0
    df["negative_equity"] = df.equity < 0
    flows = ["revenue", "net_income", "net_income_parent", "cfo", "cfi", "cff"]
    dfy = (df.groupby(["ticker", "year"]).agg(**{c: (c, "sum") for c in flows}, quarters_reported=("quarter", "size"))
           .reset_index())
    stocks = df.loc[df.quarter.eq(4), ["ticker", "year", "total_assets", "total_liabilities", "equity"]]
    dfy = dfy.merge(stocks, on=["ticker", "year"], how="left")
    meta = df.drop_duplicates("ticker")[["ticker", "short_name", "company_name", "industry", "subindustry", "sector_l1"]]
    dfy = dfy.merge(meta, on="ticker")
    dfy["net_margin"] = dfy.net_income / dfy.revenue * 100
    dfy["roe"] = dfy.net_income / dfy.equity * 100
    dfy["roa"] = dfy.net_income / dfy.total_assets * 100
    dfy["debt_to_assets"] = dfy.total_liabilities / dfy.total_assets * 100
    # Annual-only columns of step 03 (audited annual statements vs. the sum of 4 quarterly reports).
    dfy["audited"] = dfy.quarters_reported.eq(4)
    dfy["annual_source"] = np.where(dfy.audited, "audited_annual", "quarterly_sum")
    dfy["audit_adjustment_pct"] = np.where(dfy.audited, (dfy.index % 7 - 3) * 5.0, np.nan)
    companies = df.drop_duplicates("ticker")[["ticker", "short_name", "company_name", "floor", "industry",
                                              "industry_code", "sector_l1", "subindustry", "sample_role"]]
    return df, dfy, companies.reset_index(drop=True)


@pytest.fixture(scope="session")
def synthetic():
    df, dfy, companies = _frames()
    return {"df": df, "dfy": dfy, "companies": companies}


@pytest.fixture(autouse=True)
def no_real_llm_keys(monkeypatch):
    """Tests never see the developer's real keys (.env) and so never call a paid/free-tier API."""
    for name in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("financial_assistant.nlp.llm.load_local_env", lambda root: [])
    monkeypatch.setattr("financial_assistant.assistant.service.load_local_env", lambda root: [])
    monkeypatch.setattr("financial_assistant.nlp.experiment.load_local_env", lambda root: [])
