"""Annual statements (audited where available) for the annual analytics table ``dfy``.

Why: the quarterly feed misses whole quarters for many issuers (e.g. 2024Q2 for 268/519), so
summing four quarters leaves most firms without annual figures. The provider's annual feed is
the audited statement (type ``HK``/``K``) and is the official annual number.

Provider quirk handled here and in :mod:`normalize`: a statement that was not filed is returned as
a block whose items are all ``0``/``null``. Such placeholder blocks are treated as *missing*, never
as genuine zeros (an operating cash-flow block cannot be all zero for an operating company).
"""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import pandas as pd
import yaml

from .adapters.cafef import ANNUAL_REPORT_TYPES, financial_request, inspect_annual_page
from .collection_config import load_collection_config
from .storage import SnapshotClient, SourceError, sha256, utc_now
from ..utils.paths import project_path

OUTPUT_COLUMNS = ["revenue", "net_income", "net_income_parent", "total_assets", "total_liabilities", "equity",
                  "cfo", "cfi", "cff"]
METRIC_TARGETS = {"revenue": "revenue", "net_income": "net_income", "net_income_parent": "net_income_parent",
                  "total_assets": "total_assets", "total_liabilities": "total_liabilities", "equity": "equity",
                  "operating_cash_flow": "cfo", "investing_cash_flow": "cfi", "financing_cash_flow": "cff"}


def is_zero_text(text) -> bool:
    if text is None:
        return True
    try:
        return Decimal(str(json.loads(text))) == 0
    except (InvalidOperation, ValueError, TypeError):
        return False


def cashflow_totals(norm_config: dict) -> dict:
    """``{(block, code): label}`` of the configured cash-flow totals (CFO, CFI, CFF)."""
    return {(m["block"], code): m["label"] for m in norm_config["metrics"] if m.get("statement") == "cashflow"
            for code in m["codes"]}


def zero_total_keys(rows: pd.DataFrame, period_cols: list[str], totals: dict) -> set:
    """Keys ``(*period, block, code)`` of a statement total reported as exactly 0 while the same block has
    non-zero lines (e.g. HAG 2024: working-capital lines filled, "Lưu chuyển tiền thuần" = 0). Such a
    total was not filled in by the provider; it is missing, not zero. The template label must match,
    because a reused slot can carry another item."""
    from .normalize import plain_label

    if rows.empty or not totals:
        return set()
    zero = rows.raw_value_text.map(is_zero_text)
    nonzero_block = (~zero).groupby([rows[c] for c in period_cols + ["provider_block"]]).any()
    is_total = pd.Series([pair in totals for pair in zip(rows.provider_block, rows.metric_code)], index=rows.index)
    keys, label_ok = set(), {}
    for r in rows.loc[is_total & zero, period_cols + ["provider_block", "metric_code", "metric_name"]].to_dict("records"):
        period = tuple(r[c] for c in period_cols)
        if not nonzero_block.get(period + (r["provider_block"],), False):
            continue                                    # whole block empty: handled by placeholder_keys
        pair = (r["provider_block"], r["metric_code"])
        name = (pair, r["metric_name"])
        if name not in label_ok:
            label_ok[name] = plain_label(totals[pair]) in plain_label(r["metric_name"] or "")
        if label_ok[name]:
            keys.add(period + pair)
    return keys


def placeholder_keys(rows: pd.DataFrame, period_cols: list[str], zero_totals: set = frozenset()) -> set:
    """Keys ``(*period, block)`` whose statement is an all-zero/null placeholder.

    Cash-flow blocks are judged together: an all-zero investing/financing block (HDDT/HDTC) is a
    placeholder when the operating cash flow of the same period is missing (all-zero HDKD block or a
    zero CFO total in ``zero_totals``); next to a real CFO it is a genuine "no activity" period and is
    kept. Non-zero blocks are never discarded.
    """
    if rows.empty:
        return set()
    zero = rows.assign(_z=rows.raw_value_text.map(is_zero_text))
    blocks = zero.groupby(period_cols + ["provider_block"])._z.all()
    keys, cfo_missing = set(), {k[:-2] for k in zero_totals if k[-2] == "HDKD"}
    for key, all_zero in blocks.items():
        *period, block = key
        if all_zero and block not in ("HDDT", "HDTC"):
            keys.add(tuple(period) + (block,))
            if block == "HDKD":
                cfo_missing.add(tuple(period))
    for key, all_zero in blocks.items():
        *period, block = key
        if all_zero and block in ("HDDT", "HDTC") and tuple(period) in cfo_missing:
            keys.add(tuple(period) + (block,))
    return keys


def load_annual_config(path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if config.get("provider") != "cafef":
        raise ValueError("Annual collection supports the CafeF adapter only.")
    return config


def collect_annual(root, config_path, *, allow_network=False, session=None, progress=None) -> dict:
    root = Path(root).resolve()
    config = load_annual_config(project_path(root, config_path))
    version = config["dataset_version"]
    universe = load_collection_config(project_path(root, config["companies_from"]))["companies"]
    tickers = [c["ticker"] if isinstance(c, dict) else str(c) for c in universe]
    raw_root = project_path(root, f"data/raw/{version}")
    meta_root = project_path(root, f"data/metadata/{version}")
    manifest_root = project_path(root, f"artifacts/manifests/{version}")
    for p in (meta_root, manifest_root):
        p.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_root / "collection_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    client = SnapshotClient(raw_root, allow_network=allow_network, timeout=config["timeout_seconds"],
                            max_attempts=config["max_attempts"], interval=config["request_interval_seconds"],
                            session=session,
                            expected_checksums={s["relative"]: s["sha256"] for s in previous.get("source_files", [])})
    rows, sources, failures = [], [], []
    for i, ticker in enumerate(tickers, 1):
        for resource in ("summary", "cashflow"):
            relative = f"{ticker}/{resource}_annual.json"
            try:
                url, params = financial_request(ticker, resource, 1, config["page_size"], type_time="NAM")
                payload, record = client.get(relative, url, params=params)
                found = [r for r in inspect_annual_page(payload, ticker, resource)
                         if config["start_year"] <= r["provider_year"] <= config["end_year"]]
                for r in found:
                    r.update(source_sha256=record["sha256"], raw_file=f"data/raw/{version}/{relative}",
                             collected_at=record["collected_at"])
                rows += found
                sources.append({"relative": relative, "sha256": record["sha256"], "request_url": record["request_url"],
                                "collected_at": record["collected_at"], "ticker": ticker, "resource": resource})
            except SourceError as exc:
                failures.append({"ticker": ticker, "resource": resource, "error": str(exc)[:200]})
        if progress:
            progress({"completed": i, "total": len(tickers), "ticker": ticker, "failures": len(failures),
                      "network_requests": client.network_requests})
    inventory = pd.DataFrame(rows)
    inventory.to_parquet(meta_root / "annual_inventory.parquet", index=False)
    manifest = {"dataset_version": version, "created_at": previous.get("created_at", utc_now()), "updated_at": utc_now(),
                "config": config, "companies": len(tickers), "source_files": sources, "failures": failures,
                "inventory_sha256": sha256((meta_root / "annual_inventory.parquet").read_bytes()),
                "network_requests": client.network_requests}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"inventory": inventory, "failures": failures, "manifest_path": manifest_path}


def normalize_annual(inventory: pd.DataFrame, norm_config: dict) -> pd.DataFrame:
    """One row per ticker × year × provider report type, money in VND (float), with provenance flags."""
    from .normalize import plain_label

    if inventory.empty:
        return pd.DataFrame(columns=["ticker", "year", "provider_report_type"] + OUTPUT_COLUMNS)
    period_cols = ["ticker", "provider_year", "provider_report_type"]
    zero_totals = zero_total_keys(inventory, period_cols, cashflow_totals(norm_config))
    placeholders = placeholder_keys(inventory, period_cols, zero_totals)
    specs = {}
    for m in norm_config["metrics"]:
        base = m["id"]
        if base in METRIC_TARGETS:
            for code in m["codes"]:
                specs[(m["block"], code)] = (METRIC_TARGETS[base], m["label"])
    multipliers = norm_config.get("provider_unit_multipliers", {})
    values, flags = defaultdict(dict), defaultdict(set)
    for r in inventory.to_dict("records"):
        key = (r["ticker"], r["provider_year"], r["provider_report_type"])
        spec = specs.get((r["provider_block"], r["metric_code"]))
        if spec is None:
            continue
        target, label = spec
        if plain_label(label) not in plain_label(r["metric_name"]):
            continue                                   # reused template slot with another meaning
        if key + (r["provider_block"],) in placeholders:
            flags[key].add(f"placeholder_{r['provider_block'].lower()}")
            continue
        if key + (r["provider_block"], r["metric_code"]) in zero_totals:
            flags[key].add(f"zero_total_{r['provider_block'].lower()}")
            continue
        if r["raw_value_text"] is None:
            continue
        multiplier = float(multipliers.get(str(r["provider_unit"]), norm_config["default_unit_multiplier"])) \
            if r["provider_unit"] is not None else float(norm_config["default_unit_multiplier"])
        values[key][target] = float(json.loads(r["raw_value_text"])) * multiplier
    out = []
    for key in sorted(set(values) | set(flags)):
        ticker, year, ptype = key
        basis, audited = ANNUAL_REPORT_TYPES.get(ptype, ("unknown", False))
        row = {"ticker": ticker, "year": int(year), "provider_report_type": ptype, "basis": basis,
               "audited": audited, **{c: values[key].get(c) for c in OUTPUT_COLUMNS},
               "quality_flags": "|".join(sorted(flags[key]))}
        a, l, e = row["total_assets"], row["total_liabilities"], row["equity"]
        row["balance_status"] = ("not_testable" if None in (a, l, e)
                                 else "passed" if abs(a - l - e) <= max(1.0, abs(a) * 1e-6) else "failed")
        out.append(row)
    return pd.DataFrame(out)


def run_annual_normalization(root, config_path) -> dict:
    """Offline: collected annual inventory → ``data/processed/<processed_version>/annual_statements.parquet``."""
    from .normalize import load_normalization_config

    root = Path(root).resolve()
    config = load_annual_config(project_path(root, config_path))
    inventory_path = project_path(root, f"data/metadata/{config['dataset_version']}/annual_inventory.parquet")
    collection_manifest = project_path(root, f"artifacts/manifests/{config['dataset_version']}/collection_manifest.json")
    if not inventory_path.is_file():
        raise FileNotFoundError(f"Thiếu {inventory_path} — chạy scripts/collect_annual.py.")
    recorded = json.loads(collection_manifest.read_text(encoding="utf-8"))["inventory_sha256"]
    if sha256(inventory_path.read_bytes()) != recorded:
        raise ValueError("annual_inventory.parquet does not match its collection manifest checksum.")
    norm_config = load_normalization_config(project_path(root, config["normalization_config"]))
    statements = normalize_annual(pd.read_parquet(inventory_path), norm_config)
    out = project_path(root, f"data/processed/{config['processed_version']}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "annual_statements.parquet"
    statements.to_parquet(path, index=False)
    flags = statements.quality_flags.str.split("|").explode()
    summary = {
        "statements": len(statements), "companies": int(statements.ticker.nunique()),
        "by_report_type": statements.provider_report_type.value_counts().to_dict(),
        "net_income_by_year": statements.loc[statements.net_income.notna()].groupby("year").ticker.nunique().to_dict(),
        "cfo_by_year": statements.loc[statements.cfo.notna()].groupby("year").ticker.nunique().to_dict(),
        "balance_status": statements.balance_status.value_counts().to_dict(),
        "placeholder_flags": flags[flags.ne("")].value_counts().to_dict(),
    }
    manifest = {"schema_version": 1, "processed_version": config["processed_version"], "created_at": utc_now(),
                "inputs": {"collection_manifest": str(collection_manifest.relative_to(root)).replace("\\", "/"),
                           "inventory_sha256": recorded,
                           "normalization_config": config["normalization_config"]},
                "outputs": [{"path": str(path.relative_to(root)).replace("\\", "/"), "sha256": sha256(path.read_bytes())}],
                "summary": summary,
                "policy": "all-zero/null statement blocks and cash-flow totals of exactly 0 next to non-zero lines are "
                          "provider placeholders (missing), not zeros; "
                          "the basis (consolidated/standalone) is chosen downstream to match the quarterly table"}
    manifest_path = project_path(root, f"artifacts/manifests/{config['processed_version']}/annual_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return {"statements": statements, "summary": summary, "manifest_path": manifest_path}
