"""Step 02: explicit, offline normalization with exact amounts and retained lineage."""

from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .collect import verify_collection_snapshot
from .preprocessing.numbers import parse_money, decimal_text
from .preprocessing.periods import fiscal_period
from .quality import CORE_COLUMNS, check_balances, quality_report
from .storage import sha256, utc_now
from ..utils.paths import project_path
from ..utils.reproducibility import config_fingerprint


def stable_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True,
                                    default=str).encode("utf-8")).hexdigest()


def plain_label(text):
    text = unicodedata.normalize("NFKD", str(text)).lower().replace("đ", "d")
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def load_normalization_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    for key in ("dataset_version", "input_dataset_version"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(config.get(key, ""))):
            raise ValueError(f"Invalid {key}.")
    if config["dataset_version"] == config["input_dataset_version"]:
        raise ValueError("Use a separate version for processed data.")
    if config.get("schema_version") != 1 or config.get("research_mode") != "retrospective_provisional":
        raise ValueError("Unsupported normalization schema or research mode.")
    for key in ("default_unit_multiplier", "maximum_absolute_vnd"):
        value = Decimal(str(config[key]))
        if not value.is_finite() or value <= 0:
            raise ValueError(f"Invalid {key}.")
    for key in ("balance_absolute_tolerance_vnd", "balance_relative_tolerance"):
        value = Decimal(str(config[key]))
        if not value.is_finite() or value < 0:
            raise ValueError(f"Invalid {key}.")
    if config.get("conflicting_duplicate_policy") != "quarantine_all":
        raise ValueError("Conflicting values must be quarantined.")
    if config.get("equal_duplicate_policy") != "lowest_observation_id_keep_all_lineage":
        raise ValueError("Unsupported duplicate selection policy.")
    if not isinstance(config.get("metrics"), list) or not config["metrics"]:
        raise ValueError("An explicit metric dictionary is required.")
    if len({m["id"] for m in config["metrics"]}) != len(config["metrics"]):
        raise ValueError("Duplicate metric IDs.")
    for review in config.get("reviews", []):
        if not review.get("evidence_url", "").startswith("https://"):
            raise ValueError("Reviewed metadata needs an evidence URL.")
        if "unit_multiplier" in review and Decimal(str(review["unit_multiplier"])) <= 0:
            raise ValueError("Review unit multiplier must be positive.")
    return config


def review_for(row, config):
    matches = [r for r in config.get("reviews", []) if all(
        row[k] == r[k] for k in ("ticker", "provider_year", "provider_quarter", "provider_report_type")
        if k in r)]
    if len(matches) > 1:
        raise ValueError("Overlapping metadata reviews; resolve explicitly.")
    return matches[0] if matches else {}


def flag_text(flags):
    return "|".join(sorted(set(filter(None, flags))))


def add_flag(row, flag):
    row["quality_flags"] = flag_text(row["quality_flags"].split("|") + [flag])


def normalize_observations(inventory, config):
    """Pure transformation: return all mapped observations, numeric issues and excluded metric summary."""
    from .annual import cashflow_totals, placeholder_keys, zero_total_keys

    dictionary = {(m["block"], code): m for m in config["metrics"] for code in m["codes"]}
    observations, issues, unmapped = [], [], Counter()
    period_cols = ["ticker", "provider_year", "provider_quarter", "provider_report_type"]
    # Statements the provider did not have are served as all-zero blocks: treat them as missing.
    # A cash-flow total of exactly 0 next to non-zero lines of its block was not filled in either.
    keyed = inventory.assign(ticker=inventory.ticker.astype(str).str.strip().str.upper())
    zero_totals = zero_total_keys(keyed, period_cols, cashflow_totals(config))
    placeholders = placeholder_keys(keyed, period_cols, zero_totals)
    for raw in inventory.to_dict("records"):
        raw = dict(raw)
        raw["ticker"] = str(raw["ticker"]).strip().upper()
        period_key = tuple(raw[c] for c in period_cols)
        placeholder = period_key + (raw["provider_block"],) in placeholders
        zero_total = period_key + (raw["provider_block"], raw["metric_code"]) in zero_totals
        review = review_for(raw, config)
        multiplier = str(review.get("unit_multiplier", config["default_unit_multiplier"]))
        unit_status = review.get("unit_status", config["default_unit_status"])
        unit_problem = None
        if raw["provider_unit"] is not None and "unit_multiplier" not in review:
            known = config.get("provider_unit_multipliers", {}).get(str(raw["provider_unit"]))
            if known is None:
                unit_problem = "unsupported_provider_unit"
            else:
                multiplier, unit_status = str(known), "provider_declared"
        amount, problem = parse_money(raw["raw_value_text"], multiplier, config["maximum_absolute_vnd"])
        if placeholder or zero_total:
            amount, problem = None, "missing_value"
        if problem and problem != "missing_value":
            issues.append({k: raw[k] for k in (
                "ticker", "provider_year", "provider_quarter", "provider_report_type",
                "metric_code", "raw_value_text", "raw_file", "source_sha256")} | {"issue": problem})
        key = (raw["provider_block"], raw["metric_code"])
        spec = dictionary.get(key)
        if spec is None:
            unmapped[(raw["provider_block"], raw["metric_code"], raw["metric_name"])] += 1
            continue
        flags = [problem, unit_problem, "provider_zero_placeholder" if placeholder else None,
                 "provider_zero_total" if zero_total else None]
        if plain_label(spec["label"]) not in plain_label(raw["metric_name"]):
            flags.append("metric_label_mismatch")
        report_type = config["report_types"].get(raw["provider_report_type"], "unknown")
        if report_type == "unknown":
            flags.append("unknown_report_type")
        type_status = review.get("report_type_status", config["default_report_type_status"])
        basis_status = review.get("basis_status", config["default_basis_status"])
        if unit_status != "verified": flags.append("unit_unverified")
        if type_status != "verified": flags.append("report_type_unverified")
        statement = spec["statement"]
        basis = "point_in_time" if statement == "balance" else review.get(
            "income_basis" if statement == "income" else "cashflow_basis",
            config["income_basis" if statement == "income" else "cashflow_basis"])
        if basis not in ("point_in_time", "quarter", "year_to_date"):
            raise ValueError("Unsupported period basis; use an explicit reviewed convention.")
        if statement != "balance" and basis_status != "verified": flags.append("basis_unverified")
        year, quarter = int(raw["provider_year"]), int(raw["provider_quarter"])
        period = fiscal_period(year, quarter, review)
        if period["calendar_status"] != "verified": flags.append("fiscal_calendar_unverified")
        if raw["provider_period_label"] != f"Q{quarter}-{year}": flags.append("period_label_mismatch")
        metric_id = spec["id"]
        if statement == "cashflow": metric_id += "_ytd" if basis == "year_to_date" else "_quarter"
        elif statement == "income" and basis == "year_to_date": metric_id += "_ytd"
        logical = stable_id(raw["ticker"], period["fiscal_period_id"], report_type,
                            raw["provider_report_type"], statement, metric_id)
        observation_id = stable_id(logical, raw["source_sha256"], raw["metric_code"],
                                   raw["raw_value_text"], config_fingerprint(config))
        quarantined = bool(problem not in (None, "missing_value") or any(f in flags for f in (
            "metric_label_mismatch", "unknown_report_type", "period_label_mismatch", "unsupported_provider_unit")))
        observations.append({
            "observation_id": observation_id, "logical_key": logical,
            "ticker": raw["ticker"], **period,
            "provider_year": year, "provider_quarter": quarter,
            "provider_period_label": raw["provider_period_label"],
            "provider_report_type": raw["provider_report_type"], "report_type": report_type,
            "report_type_status": type_status, "statement_type": statement,
            "metric_id": metric_id, "provider_block": raw["provider_block"],
            "provider_metric_code": raw["metric_code"], "provider_metric_name": raw["metric_name"],
            "raw_value_text": raw["raw_value_text"], "original_unit": raw["provider_unit"],
            "value_vnd": amount, "unit": "VND", "unit_multiplier": multiplier,
            "unit_status": unit_status, "period_basis": basis,
            "basis_status": "verified" if statement == "balance" else basis_status,
            "published_at": raw["published_at"], "available_at": raw["available_at"],
            "collected_at": raw["collected_at"], "source_document_id": raw["source_document_id"],
            "source_id": raw["source_sha256"], "revision_id": raw["historical_revision_id"],
            "revision_status": "provider_snapshot_not_filing_history", "raw_file": raw["raw_file"],
            "evidence_url": review.get("evidence_url"), "transformation": "source_value_scaled",
            "input_observation_ids": "[]", "quality_flags": flag_text(flags),
            "quarantined": quarantined, "selected": False,
        })
    if not observations:
        raise ValueError("No configured metrics found; inspect the source schema and dictionary.")
    frame = pd.DataFrame(observations).drop_duplicates("observation_id").reset_index(drop=True)
    # Preserve all source observations. Equal copies may share a selected representative;
    # differing values are not silently resolved with last(), mean() or collection time.
    for _, group in frame.groupby("logical_key", sort=False):
        eligible = group.loc[~group.quarantined & group.value_vnd.notna()]
        # Reused slots with the wrong label are already quarantined, not competing
        # revisions of the correctly identified metric. Nulls are not revised values.
        values = {decimal_text(v) for v in eligible.value_vnd}
        if len(values) > 1:
            times = pd.to_datetime(eligible.available_at, utc=True, errors="coerce")
            if times.notna().all():
                # Proven different availability dates are revisions, not ambiguous duplicates.
                candidates = []
                for _, version in eligible.groupby(times):
                    if len({decimal_text(v) for v in version.value_vnd}) == 1:
                        candidates.append(version.sort_values("observation_id").index[0])
                    else:
                        for idx in version.index:
                            frame.at[idx, "quarantined"] = True
                            frame.at[idx, "quality_flags"] = flag_text(
                                frame.at[idx, "quality_flags"].split("|") + ["conflicting_values"])
                if candidates:
                    newest = max(candidates, key=lambda idx: times.loc[idx])
                    if times.loc[newest] == times.max():
                        frame.at[newest, "selected"] = True
            else:
                for idx in eligible.index:
                    frame.at[idx, "quarantined"] = True
                    frame.at[idx, "quality_flags"] = flag_text(
                        frame.at[idx, "quality_flags"].split("|") + ["conflicting_values"])
        else:
            if len(eligible): frame.at[eligible.sort_values("observation_id").index[0], "selected"] = True
            if len(eligible) > 1:
                for idx in eligible.index:
                    frame.at[idx, "quality_flags"] = flag_text(
                        frame.at[idx, "quality_flags"].split("|") + ["equal_duplicate"])
    unmapped_frame = pd.DataFrame([dict(provider_block=b, metric_code=c, metric_name=n, rows=count)
                                  for (b, c, n), count in sorted(unmapped.items())])
    issues_frame = pd.DataFrame(issues, columns=["ticker", "provider_year", "provider_quarter",
        "provider_report_type", "metric_code", "raw_value_text", "raw_file", "source_sha256", "issue"])
    return frame.sort_values("observation_id").reset_index(drop=True), issues_frame, unmapped_frame


def quarterize_cashflows(observations):
    """Quarterize YTD cash flows or explicitly configured YTD income, retaining lineage."""
    derived = []
    selected = observations.loc[observations.selected].to_dict("records")
    index = {(r["ticker"], r["provider_year"], r["provider_quarter"], r["provider_report_type"],
              r["metric_id"]): r for r in selected}
    for current in selected:
        if current["statement_type"] not in ("cashflow", "income") or current["period_basis"] != "year_to_date": continue
        row = dict(current)
        row["metric_id"] = current["metric_id"].removesuffix("_ytd")
        if current["statement_type"] == "cashflow": row["metric_id"] += "_quarter"
        row["period_basis"] = "quarter"
        row["logical_key"] = stable_id(current["logical_key"], "quarter")
        inputs = [current]
        q = current["provider_quarter"]
        previous = index.get((current["ticker"], current["provider_year"], q - 1,
                              current["provider_report_type"], current["metric_id"]))
        problem = None
        if q == 1:
            row["value_vnd"] = current["value_vnd"]
        elif previous is None:
            row["value_vnd"] = None
            problem = "missing_previous_ytd"
        elif (previous["unit_multiplier"] != current["unit_multiplier"]
              or previous["period_basis"] != current["period_basis"]
              or (previous["calendar_status"] == current["calendar_status"] == "verified"
                  and pd.Timestamp(previous["period_end"]) + pd.Timedelta(days=1)
                  != pd.Timestamp(current["period_start"]))):
            row["value_vnd"] = None
            problem = "incompatible_ytd_inputs"
        else:
            inputs.append(previous)
            row["value_vnd"] = current["value_vnd"] - previous["value_vnd"]
        ids = [r["observation_id"] for r in inputs]
        row["observation_id"] = stable_id(row["logical_key"], ids)
        row["input_observation_ids"] = json.dumps(ids)
        row["transformation"] = "ytd_q1_identity" if q == 1 else "current_ytd_minus_previous_ytd"
        row["source_id"] = stable_id(sorted({r["source_id"] for r in inputs}))
        row["raw_value_text"] = None
        row["quality_flags"] = flag_text([f for r in inputs for f in r["quality_flags"].split("|")] + [problem])
        # Unknown availability in ANY input keeps the derived observation unavailable.
        for timefield in ("published_at", "available_at", "collected_at"):
            times = [r[timefield] for r in inputs]
            row[timefield] = max(times, key=lambda t: pd.Timestamp(t)) if all(t is not None for t in times) else None
        if any(r["calendar_status"] != "verified" for r in inputs): add_flag(row, "quarterization_provisional")
        if any(r["unit_status"] != "verified" or r["basis_status"] != "verified" for r in inputs):
            add_flag(row, "provisional_dependencies")
        row["selected"] = row["value_vnd"] is not None
        row["quarantined"] = False
        derived.append(row)
    return pd.concat([observations, pd.DataFrame(derived)], ignore_index=True).sort_values("observation_id").reset_index(drop=True)


def build_financials(observations):
    records = []
    columns = ["ticker", "provider_year", "provider_quarter", "provider_report_type", "report_type"]
    # Include periods with quarantined/missing inputs as visible rows with null metrics.
    for key, group in observations.groupby(columns, sort=True):
        row = dict(zip(columns, key))
        for field in ("fiscal_period_id", "fiscal_year", "fiscal_quarter", "period_start", "period_end", "calendar_status"):
            row[field] = group.iloc[0][field]
        usable = group.loc[group.selected & ~group.quarantined]
        for metric in CORE_COLUMNS + ["net_income_parent", "operating_cash_flow_ytd",
                                     "investing_cash_flow_ytd", "financing_cash_flow_ytd"]:
            values = usable.loc[usable.metric_id.eq(metric), "value_vnd"]
            row[metric] = values.iloc[0] if len(values) == 1 else None
        row["financial_record_id"] = stable_id(key, sorted(group.observation_id))
        row["source_observation_ids"] = json.dumps(sorted(usable.observation_id))
        row["quality_flags"] = flag_text([f for text in group.quality_flags for f in text.split("|")])
        row["unit"] = "VND"
        row["research_mode"] = "retrospective_provisional"
        times = usable.available_at.tolist()
        row["available_at"] = max(times, key=lambda t: pd.Timestamp(t)) if times and all(t is not None for t in times) else None
        records.append(row)
    return pd.DataFrame(records)


def write_parquet(frame, path, money_columns=()):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    for column in money_columns:
        values = pa.array(frame[column].tolist(), type=pa.decimal128(38, 6))
        table = table.set_column(table.schema.get_field_index(column), column, values)
    pq.write_table(table, path)


def normalize_dataset(root, config_path):
    """Verify input snapshot, normalize locally, save versioned outputs and checksums."""
    root, config_path = Path(root).resolve(), Path(config_path).resolve()
    config = load_normalization_config(config_path)
    source_version = config["input_dataset_version"]
    source_manifest = project_path(root, f"artifacts/manifests/{source_version}/collection_manifest.json")
    verification = verify_collection_snapshot(root, source_manifest)
    source_info = json.loads(source_manifest.read_text(encoding="utf-8"))
    metadata_root = project_path(root, f"data/metadata/{source_version}")
    inventory_path, companies_path = metadata_root / "source_inventory.parquet", metadata_root / "companies.parquet"
    input_hashes = {str(p.relative_to(root)).replace("\\", "/"): sha256(p.read_bytes())
                    for p in (inventory_path, companies_path, metadata_root / "sources.parquet")}
    implementation_files = [Path(__file__), Path(__file__).with_name("quality.py"),
                            Path(__file__).parent / "preprocessing/numbers.py",
                            Path(__file__).parent / "preprocessing/periods.py"]
    code_hashes = {str(p.relative_to(root)).replace("\\", "/"): sha256(p.read_bytes())
                   for p in implementation_files if p.is_relative_to(root)}
    # In test roots the installed module can live outside the data root; retain its identity too.
    implementation_sha256 = stable_id([sha256(p.read_bytes()) for p in implementation_files])
    identity = stable_id(config, input_hashes, implementation_sha256)
    output = project_path(root, f"data/processed/{config['dataset_version']}")
    manifest_path = project_path(root, f"artifacts/manifests/{config['dataset_version']}/normalization_manifest.json")
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["run_identity"] != identity:
            raise ValueError("Input or policy changed. Set a new normalization dataset_version.")
    inventory = pd.read_parquet(inventory_path)
    companies = pd.read_parquet(companies_path)
    companies["industry_standard"] = "project_grouping_not_ICB"
    companies["industry_status"] = "unverified"
    companies["industry_valid_from"] = None
    companies["industry_valid_to"] = None
    observations, issues, unmapped = normalize_observations(inventory, config)
    base_count = len(observations)
    observations = quarterize_cashflows(observations)
    financials = build_financials(observations)
    for frame in (observations, financials):
        for column in ("fiscal_year", "fiscal_quarter"):
            frame[column] = frame[column].astype("Int64")
    balances = check_balances(financials, config)
    financials = financials.merge(balances[["financial_record_id", "balance_status"]],
                                  on="financial_record_id", validate="one_to_one")
    financials["core_metrics_complete"] = financials[CORE_COLUMNS].notna().all(axis=1)
    financials["exploration_eligible"] = (financials.core_metrics_complete
        & financials.balance_status.eq("passed") & financials.report_type.ne("unknown"))
    # Direct raw observation -> source records, plus explicit links for all derived inputs.
    provenance = observations.drop(columns=["value_vnd"]).copy()
    sources = pd.read_parquet(metadata_root / "sources.parquet")
    source_urls = sources.drop_duplicates("source_document_id").set_index("source_document_id").request_url.to_dict()
    provenance["source_url"] = provenance.source_document_id.map(source_urls)
    checks = []
    old_checks = pd.read_csv(metadata_root / "spot_checks.csv")
    for check in old_checks.to_dict("records"):
        found = observations.loc[
            observations.ticker.eq(check["ticker"]) & observations.provider_year.eq(check["year"])
            & observations.provider_quarter.eq(check["quarter"])
            & observations.provider_metric_code.eq(check["metric_code"])
            & observations.transformation.eq("source_value_scaled") & observations.selected]
        expected = Decimal(str(check["expected_value"]))
        passed = len(found) == 1 and found.iloc[0].value_vnd == expected and bool(check["passed"])
        checks.append({"ticker": check["ticker"], "metric_code": check["metric_code"],
                       "expected_vnd": str(expected), "passed": passed,
                       "observed_vnd": decimal_text(found.iloc[0].value_vnd) if len(found) == 1 else None})
    checks = pd.DataFrame(checks)
    report = quality_report(observations, financials, companies, issues, balances, {
        "input_inventory_rows": len(inventory), "mapped_source_observations": base_count,
        "unmapped_rows": int(unmapped.rows.sum()) if len(unmapped) else 0,
        "derived_observations": len(observations) - base_count,
        "spot_checks_passed": int(checks.passed.sum()), "spot_checks_total": len(checks),
        "exploration_eligible_records": int(financials.exploration_eligible.sum()),
        "input_snapshot_verified_files": verification["verified_files"],
    })
    report["ready_for_step03_exploration"] = bool(financials.exploration_eligible.any() and checks.passed.all())
    report["dataset_version"] = config["dataset_version"]
    review_queue = financials.groupby("ticker", as_index=False).agg(
        periods=("financial_record_id", "count"), complete_core_periods=("core_metrics_complete", "sum"),
        exploration_eligible_periods=("exploration_eligible", "sum"),
        quality_flags=("quality_flags", lambda texts: flag_text([f for text in texts for f in text.split("|")])))
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(observations, output / "observations.parquet", ["value_vnd"])
    money_columns = CORE_COLUMNS + ["net_income_parent", "operating_cash_flow_ytd", "investing_cash_flow_ytd", "financing_cash_flow_ytd"]
    write_parquet(financials, output / "financials.parquet", money_columns)
    write_parquet(companies, output / "companies.parquet")
    write_parquet(provenance, output / "provenance.parquet")
    write_parquet(observations.loc[observations.quarantined], output / "quarantine.parquet", ["value_vnd"])
    for name, frame in (("raw_numeric_issues.csv", issues), ("unmapped_metrics.csv", unmapped),
                        ("balance_checks.csv", balances), ("normalization_spot_checks.csv", checks),
                        ("review_queue.csv", review_queue)):
        frame.to_csv(output / name, index=False, encoding="utf-8-sig")
    (output / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs = [{"path": str(p.relative_to(root)).replace("\\", "/"), "sha256": sha256(p.read_bytes())}
               for p in sorted(output.iterdir()) if p.is_file()]
    manifest = {"schema_version": 1, "dataset_version": config["dataset_version"],
                "input_dataset_version": source_version, "run_identity": identity,
                "config_sha256": config_fingerprint(config), "input_hashes": input_hashes,
                "implementation_sha256": implementation_sha256, "code_hashes": code_hashes,
                "input_manifest_sha256": sha256(source_manifest.read_bytes()),
                "input_requested_years": source_info["requested_years"],
                "created_at": utc_now(), "outputs": outputs, "network_requests": 0,
                "research_mode": config["research_mode"], "point_in_time_eligible": report["point_in_time_eligible"]}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"config": config, "output_root": output, "manifest_path": manifest_path,
            "observations": observations, "financials": financials, "companies": companies,
            "provenance": provenance, "quality_report": report, "issues": issues,
            "balances": balances, "spot_checks": checks, "review_queue": review_queue}


def verify_normalized_snapshot(root, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for item in manifest["outputs"]:
        path = project_path(root, item["path"])
        if not path.is_file() or sha256(path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Missing/modified normalized output: {item['path']}")
    return {"status": "verified", "verified_files": len(manifest["outputs"]), "network_requests": 0}
