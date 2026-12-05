"""Annual (audited) statement parsing and normalization, offline."""

from pathlib import Path
import unittest

import pandas as pd

from financial_assistant.data.adapters.cafef import financial_request, inspect_annual_page
from financial_assistant.data.annual import (cashflow_totals, is_zero_text, normalize_annual, placeholder_keys,
                                             zero_total_keys)
from financial_assistant.data.normalize import load_normalization_config
from financial_assistant.data.storage import SourceError

ROOT = Path(__file__).resolve().parents[2]

TEMPLATE = [
    {"code": "KQKD", "data": [{"code": "KQKD_2", "name": "Doanh thu thuần"},
                              {"code": "KQKD_13", "name": "Lợi nhuận sau thuế"}]},
    {"code": "CDKT", "data": [{"code": "CDKT_27", "name": "Tổng cộng tài sản"},
                              {"code": "CDKT_28", "name": "Nợ phải trả"},
                              {"code": "CDKT_31", "name": "Vốn chủ sở hữu"}]},
]


def summary_payload(periods, ticker="HPG"):
    data = []
    for block in ("KQKD", "CDKT"):
        data.append({"code": block, "data": [
            {"symbol": ticker, "year": year, "quater": 0, "time": str(year), "type": ptype,
             "data": [{"code": code, "value": value} for code, value in values.items() if code.startswith(block)]}
            for year, ptype, values in periods]})
    return {"isSuccess": True, "value": {"unit": None, "templace": TEMPLATE, "data": data}}


class AnnualTests(unittest.TestCase):
    def setUp(self):
        self.config = load_normalization_config(ROOT / "configs/normalization_market.yaml")

    def test_request_uses_annual_time_type(self):
        _, params = financial_request("HPG", "summary", 1, 8, type_time="NAM")
        self.assertEqual(params["TypeTime"], "NAM")
        with self.assertRaises(ValueError):
            financial_request("HPG", "summary", 1, 8, type_time="MONTH")

    def test_inspect_rejects_quarterly_rows_and_foreign_tickers(self):
        payload = summary_payload([(2024, "HK", {"KQKD_2": 10})])
        payload["value"]["data"][0]["data"][0]["quater"] = 2
        with self.assertRaises(SourceError):
            inspect_annual_page(payload, "HPG", "summary")
        with self.assertRaises(SourceError):
            inspect_annual_page(summary_payload([(2024, "HK", {"KQKD_2": 10})], ticker="VNM"), "HPG", "summary")

    def test_zero_text(self):
        self.assertTrue(is_zero_text(None))
        self.assertTrue(is_zero_text("0"))
        self.assertTrue(is_zero_text("0.0"))
        self.assertFalse(is_zero_text("12.5"))

    def test_cashflow_placeholders_follow_a_missing_operating_cash_flow(self):
        rows = pd.DataFrame([
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDKD", "raw_value_text": "0"},
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDDT", "raw_value_text": "0"},
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDTC", "raw_value_text": "5"},
            {"ticker": "A", "provider_year": 2025, "provider_block": "HDKD", "raw_value_text": "7"},
            {"ticker": "A", "provider_year": 2025, "provider_block": "HDDT", "raw_value_text": "0"},
            {"ticker": "A", "provider_year": 2025, "provider_block": "CDKT", "raw_value_text": None},
        ])
        keys = placeholder_keys(rows, ["ticker", "provider_year"])
        self.assertIn(("A", 2024, "HDKD"), keys)
        self.assertIn(("A", 2024, "HDDT"), keys)       # all zero next to a missing CFO
        self.assertNotIn(("A", 2024, "HDTC"), keys)    # non-zero blocks are never discarded
        self.assertNotIn(("A", 2025, "HDDT"), keys)    # real CFO: genuinely no investing activity
        self.assertIn(("A", 2025, "CDKT"), keys)

    def test_zero_total_next_to_nonzero_lines_is_missing(self):
        totals = cashflow_totals(self.config)
        cfo = "Lưu chuyển tiền thuần từ hoạt động kinh doanh"
        rows = pd.DataFrame([
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDKD", "metric_code": "HDKD_20",
             "metric_name": cfo, "raw_value_text": "0"},
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDKD", "metric_code": "HDKD_11",
             "metric_name": "- Tăng, giảm các khoản phải thu", "raw_value_text": "-1139"},
            {"ticker": "A", "provider_year": 2024, "provider_block": "HDDT", "metric_code": "HDDT_29",
             "metric_name": "Lưu chuyển tiền thuần từ hoạt động đầu tư", "raw_value_text": "0"},
            {"ticker": "A", "provider_year": 2025, "provider_block": "HDKD", "metric_code": "HDKD_9",
             "metric_name": "- Các khoản điều chỉnh khác", "raw_value_text": "0"},    # reused slot, other item
            {"ticker": "A", "provider_year": 2025, "provider_block": "HDKD", "metric_code": "HDKD_11",
             "metric_name": "- Tăng, giảm các khoản phải thu", "raw_value_text": "12"},
        ])
        period = ["ticker", "provider_year"]
        zero_totals = zero_total_keys(rows, period, totals)
        self.assertEqual(zero_totals, {("A", 2024, "HDKD", "HDKD_20")})
        keys = placeholder_keys(rows, period, zero_totals)
        self.assertIn(("A", 2024, "HDDT"), keys)       # empty investing block next to a missing CFO
        self.assertNotIn(("A", 2024, "HDKD"), keys)    # the block itself has real lines

    def test_normalize_annual_values_basis_and_balance(self):
        payload = summary_payload([
            (2024, "HK", {"KQKD_2": 1000, "KQKD_13": 120, "CDKT_27": 500, "CDKT_28": 300, "CDKT_31": 200}),
            (2023, "HK", {"KQKD_2": 0, "KQKD_13": 0, "CDKT_27": 400, "CDKT_28": 100, "CDKT_31": 250}),
        ])
        inventory = pd.DataFrame(inspect_annual_page(payload, "HPG", "summary"))
        out = normalize_annual(inventory, self.config).set_index("year")
        unit = float(self.config["default_unit_multiplier"])
        self.assertEqual(out.loc[2024, "revenue"], 1000 * unit)
        self.assertEqual(out.loc[2024, "basis"], "consolidated")
        self.assertTrue(out.loc[2024, "audited"])
        self.assertEqual(out.loc[2024, "balance_status"], "passed")
        self.assertTrue(pd.isna(out.loc[2023, "revenue"]))           # all-zero income statement = not filed
        self.assertIn("placeholder_kqkd", out.loc[2023, "quality_flags"])
        self.assertEqual(out.loc[2023, "balance_status"], "failed")  # 400 != 100 + 250


def quarter_rows(ticker, year, quarters, report_type="consolidated", ni=10.0):
    base = dict(ticker=ticker, company_name=ticker, short_name=ticker, floor="HOSE", industry="X", industry_code="1",
                sector_l1="Y", subindustry="Z", sample_role="market_control", report_type=report_type)
    return [base | dict(year=year, quarter=q, revenue=100.0, net_income=ni, net_income_parent=ni, cfo=5.0, cfi=-1.0,
                        cff=0.0, total_assets=1000.0 + q, total_liabilities=600.0, equity=400.0 + q)
            for q in quarters]


def statement(ticker, year, ptype, basis, audited, **values):
    row = dict(ticker=ticker, year=year, provider_report_type=ptype, basis=basis, audited=audited,
               quality_flags="", balance_status="passed")
    for col in ("revenue", "net_income", "net_income_parent", "total_assets", "total_liabilities", "equity",
                "cfo", "cfi", "cff"):
        row[col] = values.get(col)
    return row


class BuildAnnualTests(unittest.TestCase):
    def build(self, quarters, statements):
        from financial_assistant.data.features import build_annual
        return build_annual(pd.DataFrame(quarters), 1.0, pd.DataFrame(statements), 1e9).set_index(["ticker", "year"])

    def test_audited_first_quarter_sum_fallback_and_audit_gap(self):
        quarters = quarter_rows("A", 2024, [1, 2, 3, 4]) + quarter_rows("B", 2024, [1, 3, 4]) \
            + quarter_rows("C", 2024, [1, 2, 3, 4])
        statements = [
            statement("A", 2024, "HK", "consolidated", True, revenue=410e9, net_income=30e9, total_assets=1010e9,
                      total_liabilities=600e9, equity=410e9, cfo=None),
            statement("A", 2024, "H", "consolidated", False, revenue=1.0, net_income=1.0),
            statement("B", 2024, "HK", "consolidated", True, revenue=380e9, net_income=-5e9, total_assets=900e9,
                      total_liabilities=950e9, equity=-50e9, cfo=-2e9),
            statement("C", 2024, "K", "standalone", True, revenue=1.0, net_income=1.0),   # other basis: ignored
            statement("D", 2024, "HK", "consolidated", True, revenue=1.0, net_income=1.0),  # not in the universe
        ]
        out = self.build(quarters, statements)
        a = out.loc[("A", 2024)]
        self.assertEqual(a.revenue, 410.0)                    # audited wins over 4 × 100
        self.assertEqual(a.cfo, 20.0)                          # missing in audited → 4-quarter sum
        self.assertEqual(a.annual_source, "mixed")
        self.assertEqual(a.annual_report_type, "HK")
        self.assertTrue(a.audited)
        self.assertEqual(a.net_income_quarter_sum, 40.0)
        self.assertEqual(a.audit_adjustment_ni, -10.0)
        self.assertEqual(a.audit_adjustment_pct, -25.0)
        b = out.loc[("B", 2024)]
        self.assertEqual(b.quarters_reported, 3)
        self.assertEqual(b.annual_source, "audited_annual")    # a missing quarter no longer drops the year
        self.assertTrue(b.is_loss and b.negative_cfo and b.negative_equity)
        self.assertTrue(pd.isna(b.audit_adjustment_ni))       # no 4-quarter base to compare with
        self.assertTrue(pd.isna(b.roe))                       # negative equity → undefined
        c = out.loc[("C", 2024)]
        self.assertEqual(c.annual_source, "quarterly_sum")
        self.assertEqual(c.revenue, 400.0)
        self.assertEqual(c.total_assets, 1004.0)              # stock at Q4
        self.assertFalse(c.audited)
        self.assertNotIn("D", out.index.get_level_values(0))

    def test_without_statements_matches_quarter_sum_policy(self):
        out = self.build(quarter_rows("A", 2024, [1, 2, 4]), [])
        self.assertTrue(pd.isna(out.loc[("A", 2024)].revenue))
        self.assertEqual(out.loc[("A", 2024)].annual_source, "quarterly_sum")   # Q4 stocks only


if __name__ == "__main__":
    unittest.main()
