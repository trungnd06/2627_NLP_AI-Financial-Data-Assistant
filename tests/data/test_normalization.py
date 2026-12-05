"""Contracts for money, fiscal periods, duplicate versions, YTD lineage and offline outputs."""

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import yaml

from financial_assistant.data.asof import select_as_of
from financial_assistant.data.normalize import (
    load_normalization_config, normalize_observations, quarterize_cashflows,
    build_financials, normalize_dataset, verify_normalized_snapshot,
)
from financial_assistant.data.preprocessing.numbers import parse_money
from financial_assistant.data.preprocessing.periods import fiscal_period
from financial_assistant.data.storage import sha256
from financial_assistant.data.quality import check_balances

ROOT = Path(__file__).resolve().parents[2]


def raw_row(code="HDKD_20", name="Lưu chuyển tiền thuần từ hoạt động kinh doanh",
            value="100", quarter=1, year=2025, kind="H", source="a"):
    block = code.split("_")[0]
    return dict(ticker="HPG", provider_block=block, provider_year=year,
        provider_quarter=quarter, provider_period_label=f"Q{quarter}-{year}",
        provider_report_type=kind, metric_code=code, metric_name=name,
        raw_value_text=value, provider_unit=None, published_at=None, available_at=None,
        historical_revision_id=None, source_document_id=source, source_sha256=source,
        collected_at="2026-11-30T00:00:00+00:00", raw_file="data/raw/test/source.json")


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_normalization_config(ROOT / "configs/normalization_market.yaml")

    def normalize(self, rows):
        return normalize_observations(pd.DataFrame(rows), self.config)[0]

    def test_exact_amounts_null_zero_and_invalid_values(self):
        self.assertEqual(parse_money("9007199254740993")[0], Decimal("9007199254740993"))
        self.assertEqual(parse_money("1.5", "1000000")[0], Decimal("1500000"))
        self.assertEqual(parse_money("0")[0], Decimal(0))
        for value in (None, "null", '"123"', "true", "NaN", "1e28"):
            self.assertIsNone(parse_money(value)[0])
        self.assertEqual(parse_money("1e28")[1], "absolute_value_exceeds_review_threshold")

    def test_unknown_calendar_has_no_invented_dates(self):
        period = fiscal_period(2025, 3, {})
        self.assertIsNone(period["period_end"])
        self.assertIsNone(period["fiscal_year"])
        self.assertEqual(period["fiscal_period_id"], "provider:2025Q3")

    def test_reviewed_non_calendar_fiscal_year(self):
        review = {"calendar_status": "verified", "provider_period_convention": "fiscal_end_year",
                  "fiscal_year_end_month": 9}
        self.assertEqual(fiscal_period(2025, 1, review)["period_start"], "2024-10-01")
        self.assertEqual(fiscal_period(2025, 3, review)["period_end"], "2025-06-30")
        self.assertEqual(fiscal_period(2025, 4, review)["period_end"], "2025-09-30")

    def test_direct_cashflow_template_requires_label_not_only_slot(self):
        direct = raw_row(code="HDKD_9")
        wrong = raw_row(code="HDKD_9", name="Các khoản điều chỉnh khác", value="999", source="b")
        frame = self.normalize([direct, wrong])
        self.assertTrue(frame.set_index("source_id").loc["a", "selected"])
        self.assertTrue(frame.set_index("source_id").loc["b", "quarantined"])

    def test_unknown_report_type_is_preserved_and_quarantined(self):
        frame = self.normalize([raw_row(kind="M")])
        self.assertEqual(frame.iloc[0].provider_report_type, "M")
        self.assertTrue(frame.iloc[0].quarantined)
        self.assertFalse(frame.iloc[0].selected)

    def test_provider_unit_scale_and_unsupported_currency(self):
        row = raw_row()
        row["provider_unit"] = "MILLION_VND"
        self.assertEqual(self.normalize([row]).iloc[0].value_vnd, Decimal("100000000"))
        row["provider_unit"] = "USD"
        result = self.normalize([row]).iloc[0]
        self.assertTrue(result.quarantined)
        self.assertIn("unsupported_provider_unit", result.quality_flags)

    def test_negative_equity_is_not_removed_and_balance_difference_is_flagged(self):
        row = dict(financial_record_id="test", ticker="HPG", provider_year=2025,
                   provider_quarter=1, report_type="consolidated",
                   total_assets=Decimal(100), total_liabilities=Decimal(150), equity=Decimal(-50))
        result = check_balances(pd.DataFrame([row]), self.config)
        self.assertEqual(result.iloc[0].balance_status, "passed")
        row["equity"] = Decimal(-40)
        self.assertEqual(check_balances(pd.DataFrame([row]), self.config).iloc[0].balance_status, "failed")

    def test_duplicate_copies_keep_provenance_but_conflicts_select_nothing(self):
        same = self.normalize([raw_row(source="a"), raw_row(source="b")])
        self.assertEqual(len(same), 2)
        self.assertEqual(same.selected.sum(), 1)
        conflict = self.normalize([raw_row(source="a"), raw_row(value="101", source="b")])
        self.assertEqual(conflict.selected.sum(), 0)
        self.assertTrue(conflict.quarantined.all())

    def test_ytd_difference_requires_adjacent_compatible_type_and_year(self):
        rows = [raw_row(value="100", quarter=1), raw_row(value="350", quarter=2),
                raw_row(value="900", quarter=4), raw_row(value="9999", quarter=1, kind="N"),
                raw_row(value="7777", quarter=3, year=2024)]
        frame = quarterize_cashflows(self.normalize(rows))
        derived = frame.query("metric_id=='operating_cash_flow_quarter' and provider_report_type=='H' and provider_year==2025").set_index("provider_quarter")
        self.assertEqual(derived.loc[1, "value_vnd"], Decimal(100))
        self.assertEqual(derived.loc[2, "value_vnd"], Decimal(250))
        self.assertEqual(len(json.loads(derived.loc[2, "input_observation_ids"])), 2)
        self.assertIsNone(derived.loc[4, "value_vnd"])
        self.assertIn("missing_previous_ytd", derived.loc[4, "quality_flags"])

    def test_all_zero_provider_block_is_missing_not_zero(self):
        cfi = "Lưu chuyển tiền thuần từ hoạt động đầu tư"
        rows = [raw_row(value="100", quarter=1), raw_row(value="0", quarter=2), raw_row(value="900", quarter=3),
                raw_row(code="HDDT_29", name=cfi, value="0", quarter=2),     # same filing: placeholder too
                raw_row(code="HDDT_29", name=cfi, value="0", quarter=3)]     # real HDKD → genuine zero
        observed = self.normalize(rows)
        cfo = observed.query("metric_id=='operating_cash_flow_ytd'").set_index("provider_quarter")
        self.assertIsNone(cfo.loc[2, "value_vnd"])
        self.assertIn("provider_zero_placeholder", cfo.loc[2, "quality_flags"])
        self.assertEqual(cfo.loc[3, "value_vnd"], Decimal(900))
        investing = observed.query("metric_id=='investing_cash_flow_ytd'").set_index("provider_quarter")
        self.assertIsNone(investing.loc[2, "value_vnd"])
        self.assertEqual(investing.loc[3, "value_vnd"], Decimal(0))
        derived = quarterize_cashflows(observed).query(
            "metric_id=='operating_cash_flow_quarter'").set_index("provider_quarter")
        self.assertEqual(derived.loc[1, "value_vnd"], Decimal(100))
        self.assertNotIn(2, derived.index)                     # nothing derived from a missing YTD
        self.assertIsNone(derived.loc[3, "value_vnd"])          # Q3 YTD minus a missing Q2 YTD
        self.assertIn("missing_previous_ytd", derived.loc[3, "quality_flags"])

    def test_zero_cash_flow_total_beside_nonzero_lines_is_missing(self):
        rows = [raw_row(value="0", quarter=2),
                raw_row(code="HDKD_11", name="- Tăng, giảm các khoản phải thu", value="-50", quarter=2),
                raw_row(value="0", quarter=3)]                                   # whole block empty
        observed = self.normalize(rows)
        cfo = observed.query("metric_id=='operating_cash_flow_ytd'").set_index("provider_quarter")
        self.assertIsNone(cfo.loc[2, "value_vnd"])
        self.assertIn("provider_zero_total", cfo.loc[2, "quality_flags"])
        self.assertIn("provider_zero_placeholder", cfo.loc[3, "quality_flags"])

    def test_q4_is_full_year_minus_nine_months_not_q3_quarter(self):
        frame = quarterize_cashflows(self.normalize([
            raw_row(value="800", quarter=3), raw_row(value="1200", quarter=4)]))
        q4 = frame.query("metric_id=='operating_cash_flow_quarter' and provider_quarter==4").iloc[0]
        self.assertEqual(q4.value_vnd, Decimal(400))

    def test_income_explicitly_reviewed_as_ytd_is_quarterized_not_exposed_as_quarter(self):
        config = deepcopy(self.config)
        config.update(income_basis="year_to_date", reviews=[])
        frame, _, _ = normalize_observations(pd.DataFrame([
            raw_row("KQKD_2", "Doanh thu thuần", "100", 1),
            raw_row("KQKD_2", "Doanh thu thuần", "350", 2),
        ]), config)
        result = build_financials(quarterize_cashflows(frame)).set_index("provider_quarter")
        self.assertEqual(result.loc[2, "revenue"], Decimal(250))

    def test_known_revision_timestamps_allow_asof_without_picking_late_correction(self):
        old = raw_row(value="100", source="a")
        new = raw_row(value="120", source="b")
        old["available_at"] = "2025-05-01T00:00:00+07:00"
        new["available_at"] = "2025-07-01T00:00:00+07:00"
        frame = self.normalize([old, new])
        self.assertFalse(frame.quarantined.any())
        self.assertEqual(frame.loc[frame.selected].iloc[0].value_vnd, Decimal(120))
        prior = select_as_of(frame, "2025-06-01T00:00:00+07:00")
        self.assertEqual(prior.iloc[0].value_vnd, Decimal(100))
        new["available_at"] = old["available_at"]
        ambiguous = self.normalize([old, new])
        with self.assertRaisesRegex(ValueError, "Conflicting observations"):
            select_as_of(ambiguous, "2025-06-01T00:00:00+07:00")

    def test_asof_rejects_unknown_availability_and_does_not_use_future_revision(self):
        frame = self.normalize([raw_row(source="a"), raw_row(source="b")])
        with self.assertRaisesRegex(ValueError, "proven available_at"):
            select_as_of(frame, "2025-06-01T00:00:00+07:00")
        frame["available_at"] = ["2025-05-01T00:00:00+07:00", "2025-07-01T00:00:00+07:00"]
        frame["value_vnd"] = [Decimal(10), Decimal(20)]
        result = select_as_of(frame, "2025-06-01T00:00:00+07:00")
        self.assertEqual(result.iloc[0].value_vnd, Decimal(10))
        with self.assertRaisesRegex(ValueError, "timezone"):
            select_as_of(frame, "2025-06-01")

    def test_offline_export_decimal_roundtrip_integrity_and_changed_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "data/metadata/test"
            meta.mkdir(parents=True)
            rawpath = root / "data/raw/test/source.json"
            rawpath.parent.mkdir(parents=True)
            rawpath.write_text('{"synthetic":true}', encoding="utf-8")
            digest = sha256(rawpath.read_bytes())
            rows = []
            for q in (1, 2):
                for code, name, value in (
                    ("KQKD_2", "Doanh thu thuần", "9007199254740993"),
                    ("KQKD_13", "Lợi nhuận sau thuế", "10"),
                    ("CDKT_27", "Tổng cộng tài sản", "1000"),
                    ("CDKT_28", "Nợ phải trả", "600"),
                    ("CDKT_31", "Vốn chủ sở hữu", "400"),
                    ("HDKD_20", "Lưu chuyển tiền thuần từ hoạt động kinh doanh", str(100*q)),
                ): rows.append(raw_row(code, name, value, q, source=digest))
            pd.DataFrame(rows).to_parquet(meta / "source_inventory.parquet", index=False)
            pd.DataFrame([dict(ticker="HPG", company_name="Synthetic", industry_id="steel",
                               industry_name="Steel")]).to_parquet(meta / "companies.parquet", index=False)
            pd.DataFrame([dict(source_document_id=digest, request_url="https://example.invalid")]).to_parquet(meta / "sources.parquet", index=False)
            pd.DataFrame([dict(ticker="HPG", year=2025, quarter=1, metric_code="KQKD_2",
                               expected_value=9007199254740993, passed=True)]).to_csv(meta / "spot_checks.csv", index=False)
            source_manifest = root / "artifacts/manifests/test/collection_manifest.json"
            source_manifest.parent.mkdir(parents=True)
            source_manifest.write_text(json.dumps({"dataset_version":"test", "requested_years":[2025,2025],
                "source_files":[{"raw_file":"data/raw/test/source.json", "sha256":digest}],
                "outputs":[{"path":str(p.relative_to(root)).replace('\\','/'), "sha256":sha256(p.read_bytes())}
                           for p in meta.iterdir()]}), encoding="utf-8")
            config = deepcopy(self.config)
            config.update(input_dataset_version="test", dataset_version="clean_test", reviews=[])
            path = root / "normalization.yaml"
            path.write_text(yaml.safe_dump(config,allow_unicode=True), encoding="utf-8")
            first = normalize_dataset(root, path)
            saved = pd.read_parquet(first["output_root"] / "financials.parquet")
            self.assertEqual(saved.iloc[0].revenue, Decimal("9007199254740993"))
            self.assertEqual(saved.iloc[1].operating_cash_flow_quarter, Decimal(100))
            self.assertTrue(first["quality_report"]["ready_for_step03_exploration"])
            self.assertFalse(first["quality_report"]["point_in_time_eligible"])
            replay = normalize_dataset(root, path)
            self.assertEqual(first["financials"].financial_record_id.tolist(), replay["financials"].financial_record_id.tolist())
            self.assertEqual(verify_normalized_snapshot(root, first["manifest_path"])["status"], "verified")
            config["default_unit_multiplier"] = "1000000"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new normalization dataset_version"):
                normalize_dataset(root, path)
            (first["output_root"] / "financials.parquet").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "modified normalized"):
                verify_normalized_snapshot(root, first["manifest_path"])


if __name__ == "__main__":
    unittest.main()
