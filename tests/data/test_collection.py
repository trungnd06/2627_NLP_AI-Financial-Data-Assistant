"""Offline collection contracts; all numbers/documents here are synthetic."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlparse, parse_qs

import pandas as pd
import yaml

from financial_assistant.data.adapters.cafef import inspect_financial_page
from financial_assistant.data.collect import (
    collect_pilot, metric_coverage, verify_collection_snapshot, INVENTORY_COLUMNS,
)
from financial_assistant.data.collection_config import load_collection_config
from financial_assistant.data.storage import SnapshotClient, SourceError
from financial_assistant.utils.paths import get_project_root

ROOT = get_project_root(Path(__file__))


def fixture_page(resource):
    codes = {
        "summary": {"KQKD": {"KQKD_2": 1000, "KQKD_13": 100},
                    "CDKT": {"CDKT_27": 10000, "CDKT_28": 5000, "CDKT_31": 5000}},
        "cashflow": {"HDKD": {"HDKD_20": 200}},
    }[resource]
    return {
        "isSuccess": True,
        "value": {
            "templace": [{"code": block, "data": [
                {"code": code, "name": code} for code in metrics
            ]} for block, metrics in codes.items()],
            "unit": None,
            "data": [{"code": block, "data": [
                {"symbol": "HPG", "year": 2025, "quater": quarter, "type": "H",
                 "time": f"Q{quarter}-2025", "data": [
                     {"code": code, "value": value + quarter} for code, value in metrics.items()
                 ]} for quarter in range(1, 5)
            ]} for block, metrics in codes.items()],
        },
    }


class FakeSession:
    def __init__(self, status=200):
        self.calls = []
        self.status = status

    def get(self, url, timeout):
        self.calls.append(url)
        path = urlparse(url).path
        if path.endswith(".pdf"):
            body = b"%PDF-1.4\nsynthetic test document\n"
        elif path.endswith("GetReportSummary"):
            body = json.dumps(fixture_page("summary")).encode()
        elif path.endswith("GetReportLCTT"):
            body = json.dumps(fixture_page("cashflow")).encode()
        elif path.endswith("CompanyIntro.ashx"):
            body = json.dumps({"Success": True, "Data": {"Symbol": "HPG", "Name": "Test issuer"}}).encode()
        else:
            body = b"<html>Synthetic issuer reference listing</html>"
        return SimpleNamespace(content=body, status_code=self.status, url=url, headers={})


class ExpandedSession(FakeSession):
    """Synthetic multi-company provider; one unavailable issuer does not stop the run."""

    def get(self, url, timeout):
        response = super().get(url, timeout)
        query = parse_qs(urlparse(url).query)
        ticker = query.get("symbol", query.get("Symbol", ["HPG"]))[0]
        if ticker == "KLF":
            response.status_code = 404
        elif urlparse(url).path.endswith("CompanyIntro.ashx"):
            response.content = json.dumps({"Success": True, "Data": {
                "Symbol": ticker, "Name": "Synthetic " + ticker,
            }}).encode()
        elif "/BCTC/" in url:
            page = json.loads(response.content)
            for block in page["value"]["data"]:
                for period in block["data"]:
                    period["symbol"] = ticker
            response.content = json.dumps(page).encode()
        return response


def fixture_config(root):
    config = load_collection_config(ROOT / "configs" / "data_market.yaml")
    for key in ("collection_mode", "universe_manifest", "universe_sha256", "additional_universes"):
        config.pop(key, None)
    config["dataset_version"] = "test_pilot"
    config["companies"] = [config["companies"][0]]
    config["start_year"] = config["end_year"] = 2025
    config["minimum_pilot_companies"] = 1
    config["request_interval_seconds"] = 0.2
    config["max_attempts"] = 1
    expected = {"CDKT_27": 10003, "KQKD_2": 1003, "HDKD_20": 203}
    for check in config["spot_checks"]:
        check["expected_value"] = expected[check["metric_code"]]
    path = root / "configs" / "data.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path, config


class CollectionTests(unittest.TestCase):
    def test_market_universe_loads_519_companies_and_keeps_candidates_unverified(self):
        config = load_collection_config(ROOT / "configs/data_market.yaml")
        self.assertEqual(len(config["companies"]), 519)
        self.assertEqual(len({c["ticker"] for c in config["companies"]}), 519)
        self.assertTrue(all(c["industry_id"] == "unverified" for c in config["companies"][6:106]))

    def test_expansion_rejects_changed_candidate_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            config = yaml.safe_load((ROOT / "configs/data_market.yaml").read_text(encoding="utf-8"))
            config["universe_manifest"] = "candidates.json"
            config.pop("additional_universes", None)
            (folder / "candidates.json").write_text('{"companies": []}', encoding="utf-8")
            path = folder / "data.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_collection_config(path)

    def test_expanded_partial_run_continues_and_resumes_all_cached_successes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, config = fixture_config(root)
            expanded = load_collection_config(ROOT / "configs/data_market.yaml")
            config["collection_mode"] = "expanded"
            config["companies"] = expanded["companies"][:106]  # 6 pilot + 100 risk candidates
            config["minimum_pilot_companies"] = 100
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            progress = []
            with patch("financial_assistant.data.storage.time.sleep"):
                result = collect_pilot(root, path, allow_network=True,
                                       session=ExpandedSession(), progress=progress.append)
            self.assertEqual(len(progress), 106)
            self.assertEqual(progress[-1]["completed"], 106)
            self.assertEqual(len(result["summary"]), 106)
            self.assertEqual(result["feasibility"]["status"], "expanded_partial")
            self.assertFalse(result["feasibility"]["all_configured_companies_complete"])
            self.assertEqual(result["feasibility"]["companies_without_financial_data"], 1)
            self.assertTrue(result["feasibility"]["ready_for_step02"])
            self.assertEqual(result["summary"].set_index("ticker").loc["KLF", "collection_status"],
                             "no_financial_data")
            self.assertEqual(verify_collection_snapshot(root, result["manifest_path"])["status"], "verified")
            retry = ExpandedSession()
            with patch("financial_assistant.data.storage.time.sleep"):
                resumed = collect_pilot(root, path, allow_network=True, session=retry)
            self.assertEqual(len(retry.calls), 3)  # Only the missing KLF resources, not 105 successes.
            self.assertEqual(resumed["network_requests"], 3)
            self.assertEqual(len(resumed["inventory"]), len(result["inventory"]))

    def test_configuration_rejects_duplicate_tickers_and_unsafe_version(self):
        with tempfile.TemporaryDirectory() as temp:
            path, valid = fixture_config(Path(temp))
            for field, value in (
                ("companies", valid["companies"] * 2),
                ("dataset_version", "../outside"), ("page_size", 100000),
            ):
                with self.subTest(field=field):
                    invalid = deepcopy(valid)
                    invalid[field] = value
                    path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_collection_config(path)

    def test_adapter_preserves_large_integer_precision(self):
        page = fixture_page("summary")
        page["value"]["data"][0]["data"][0]["data"][0]["value"] = 9007199254740993
        rows, _ = inspect_financial_page(page, "HPG", "summary")
        self.assertEqual(rows[0]["raw_value_text"], "9007199254740993")
        self.assertIsNone(rows[0]["published_at"])
        self.assertIsNone(rows[0]["available_at"])

    def test_schema_and_wrong_ticker_fail_explicitly(self):
        with self.assertRaises(SourceError):
            inspect_financial_page({"isSuccess": True}, "HPG", "summary")
        with self.assertRaises(SourceError):
            inspect_financial_page(fixture_page("summary"), "FPT", "summary")

    def test_zero_is_present_but_missing_is_not(self):
        with tempfile.TemporaryDirectory() as temp:
            _, config = fixture_config(Path(temp))
            page = fixture_page("summary")
            page["value"]["data"][0]["data"][0]["data"][0]["value"] = 0
            page["value"]["data"][0]["data"][1]["data"][0]["value"] = None
            rows, _ = inspect_financial_page(page, "HPG", "summary")
            coverage = metric_coverage(pd.DataFrame(rows), config)
            revenue = coverage.query("metric == 'revenue'").set_index("provider_quarter")
            self.assertTrue(revenue.loc[1, "present"])
            self.assertFalse(revenue.loc[2, "present"])

    def test_client_constructor_does_not_create_session_or_directories(self):
        with tempfile.TemporaryDirectory() as temp, patch("requests.Session", side_effect=AssertionError):
            root = Path(temp) / "not_created"
            SnapshotClient(root, allow_network=True)
            self.assertFalse(root.exists())

    def test_snapshot_replays_offline_and_preserves_collection_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession()
            first = SnapshotClient(root, allow_network=True, session=session, interval=0)
            _, saved = first.get("summary.json", "https://example.invalid/GetReportSummary")
            replay = SnapshotClient(root, allow_network=False)
            _, cached = replay.get("summary.json", "https://example.invalid/GetReportSummary")
            self.assertEqual(len(session.calls), 1)
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(saved["collected_at"], cached["collected_at"])
            self.assertEqual(saved["sha256"], cached["sha256"])

    def test_corrupt_cache_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession()
            client = SnapshotClient(root, allow_network=True, session=session, interval=0)
            client.get("summary.json", "https://example.invalid/GetReportSummary")
            file = root / "summary.json"
            file.write_bytes(b"modified")
            with self.assertRaises(SourceError):
                client.get("summary.json", "https://example.invalid/GetReportSummary")
            self.assertEqual(file.read_bytes(), b"modified")
            self.assertEqual(len(session.calls), 1)

    def test_403_is_not_retried_or_cached(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession(status=403)
            client = SnapshotClient(root, allow_network=True, session=session, max_attempts=3, interval=0)
            with self.assertRaisesRegex(SourceError, "403"):
                client.get("summary.json", "https://example.invalid/GetReportSummary")
            self.assertEqual(len(session.calls), 1)
            self.assertFalse((root / "summary.json").exists())

    def test_different_provider_content_does_not_replace_recorded_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = SnapshotClient(
                root, allow_network=True, session=FakeSession(), interval=0,
                expected_checksums={"summary.json": "0" * 64},
            )
            with self.assertRaisesRegex(SourceError, "recorded snapshot"):
                client.get("summary.json", "https://example.invalid/GetReportSummary")
            self.assertFalse((root / "summary.json").exists())

    def test_full_pilot_replays_without_network_and_preserves_unknown_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path, _ = fixture_config(root)
            session = FakeSession()
            result = collect_pilot(root, config_path, allow_network=True, session=session)
            self.assertTrue(result["feasibility"]["ready_for_step02"])
            self.assertFalse(result["feasibility"]["point_in_time_eligible"])
            self.assertTrue(result["inventory"]["available_at"].isna().all())
            self.assertTrue(result["inventory"]["published_at"].isna().all())
            self.assertEqual(len(session.calls), 5)
            pinned = {p: p.read_bytes() for p in (result["manifest_path"], result["metadata_root"] / "sources.parquet",
                                                 result["metadata_root"] / "collection_log.csv")}
            replay = collect_pilot(root, config_path, allow_network=False)
            self.assertTrue(replay["replayed"])
            # A replay verifies the snapshot but never rewrites it (downstream manifests pin these bytes).
            self.assertTrue(all(p.read_bytes() == b for p, b in pinned.items()))
            self.assertEqual(replay["network_requests"], 0)
            self.assertEqual(len(result["inventory"]), len(replay["inventory"]))
            self.assertTrue(replay["sources"]["cache_hit"].all())
            checked = verify_collection_snapshot(root, replay["manifest_path"])
            self.assertEqual(checked["status"], "verified")
            file = replay["metadata_root"] / "companies.parquet"
            file.write_bytes(b"tampered")
            with self.assertRaises(SourceError):
                verify_collection_snapshot(root, replay["manifest_path"])

    def test_changed_config_requires_new_snapshot_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, config = fixture_config(root)
            collect_pilot(root, path, allow_network=True, session=FakeSession())
            config["end_year"] = 2026
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset_version"):
                collect_pilot(root, path, allow_network=False)

    def test_missing_offline_snapshot_never_claims_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture_config(root)
            result = collect_pilot(root, path, allow_network=False)
            self.assertFalse(result["feasibility"]["ready_for_step02"])
            self.assertEqual(result["network_requests"], 0)
            self.assertTrue(result["collection_log"]["status"].eq("failed").all())
            self.assertTrue(result["inventory"].empty)

    def test_collection_canonicalizes_root_and_config_paths(self):
        # project_path() resolves output directories. The caller's root/config
        # must use the same spelling before paths are stored in the manifest.
        for mode in ("relative_root", "relative_config", "dot_root", "dot_config"):
            for allow_network in (False, True):
                with self.subTest(mode=mode, online=allow_network), tempfile.TemporaryDirectory() as temp:
                    project = Path(temp).resolve()
                    config_path, _ = fixture_config(project)
                    root_arg, config_arg = project, config_path
                    if mode == "relative_root":
                        root_arg = Path(".")
                    elif mode == "relative_config":
                        config_arg = Path("configs/data.yaml")
                    elif mode == "dot_root":
                        root_arg = project / "configs" / ".."
                    else:
                        config_arg = project / "configs" / ".." / "configs" / "data.yaml"
                    previous_cwd = Path.cwd()
                    try:
                        os.chdir(project)
                        with patch("financial_assistant.data.storage.time.sleep"):
                            result = collect_pilot(
                                root_arg, config_arg, allow_network=allow_network, session=FakeSession()
                            )
                            checked = verify_collection_snapshot(root_arg, result["manifest_path"])
                    finally:
                        os.chdir(previous_cwd)
                    self.assertEqual(checked["status"], "verified")
                    manifest = json.loads(result["manifest_path"].read_text(encoding="utf-8"))
                    self.assertEqual(manifest["config_file"], "configs/data.yaml")
                    self.assertEqual(result["manifest_path"].parent.parent.parent.parent, project)
                    for record in manifest["outputs"]:
                        self.assertFalse(Path(record["path"]).is_absolute())
                        self.assertNotIn("\\", record["path"])
                        self.assertNotIn("..", Path(record["path"]).parts)
                    self.assertEqual(result["feasibility"]["ready_for_step02"], allow_network)

    @unittest.skipUnless(os.name == "nt", "Windows 8.3 path aliases only")
    def test_collection_accepts_windows_short_path_alias_and_replays_long_path(self):
        import ctypes
        from ctypes import wintypes

        # Force a long leaf name instead of relying on this runner's TEMP spelling.
        with tempfile.TemporaryDirectory(prefix="financial-collection-path-") as temp:
            project = Path(temp).resolve() / "financial project with a long directory name"
            project.mkdir()
            config_path, _ = fixture_config(project)
            short_name = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
            short_name.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
            short_name.restype = wintypes.DWORD
            buffer = ctypes.create_unicode_buffer(32768)
            length = short_name(str(project), buffer, len(buffer))
            if not length:
                self.skipTest("8.3 path lookup is unavailable on this filesystem")
            self.assertLess(length, len(buffer))
            alias = Path(buffer.value)
            if alias == project:
                self.skipTest("8.3 name generation is disabled on this filesystem")
            self.assertTrue(alias.samefile(project))
            self.assertEqual(alias.resolve(), project)
            # Both arguments use the short spelling, exactly as on Windows CI.
            with patch("financial_assistant.data.storage.time.sleep"):
                result = collect_pilot(
                    alias, alias / "configs/data.yaml", allow_network=True, session=FakeSession()
                )
            manifest_path = result["manifest_path"]
            original_bytes = manifest_path.read_bytes()
            manifest = json.loads(original_bytes)
            self.assertEqual(manifest["config_file"], "configs/data.yaml")
            self.assertEqual(verify_collection_snapshot(alias, manifest_path)["status"], "verified")
            replay = collect_pilot(project, config_path, allow_network=False)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["network_requests"], 0)
            self.assertEqual(manifest_path.read_bytes(), original_bytes)

    def test_html_error_page_is_not_cached_as_json_or_pdf(self):
        for kind in ("json", "pdf"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                response = SimpleNamespace(
                    content=b"<html>Please sign in</html>",
                    status_code=200, url="https://example.invalid/source", headers={},
                )
                session = SimpleNamespace(get=lambda *args, **kwargs: response)
                client = SnapshotClient(root, allow_network=True, session=session, interval=0)
                with self.assertRaises(SourceError):
                    client.get("source.bin", response.url, kind=kind)
                self.assertFalse((root / "source.bin").exists())


if __name__ == "__main__":
    unittest.main()
