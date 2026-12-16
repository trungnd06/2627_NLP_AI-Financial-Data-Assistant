"""Orchestration for steps 06 (dataset), 07 (mining artifacts), 08 (selection), 09 (final test).

Step 09 only loads frozen bundles, transforms and scores. It never fits, mines or tunes.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from ..data.features import load_analytics
from ..data.storage import sha256, utc_now
from ..evaluation.risk import bootstrap_ci, by_group, paired_delta, point_metrics
from ..mining.encode import StateEncoder, encoder_bits, token_meaning
from ..mining.miner import emerging_patterns, frequent_patterns, pattern_table
from ..utils.paths import project_path
from .dataset import assign_splits, build_samples, protocol_checks, split_summary
from .models import METHOD_SPECS, PatternBlock, RiskMethod, candidate_params, select_method

SPLIT_NAMES = ("train", "validation", "test", "inference")


def load_risk_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def _dirs(root, config):
    data = project_path(root, f"data/features/{config['feature_version']}/risk/{config['risk_version']}")
    return {"data": data, "manifest": project_path(root, f"artifacts/manifests/{config['risk_version']}"),
            "patterns": project_path(root, f"artifacts/patterns/{config['risk_version']}"),
            "models": project_path(root, f"artifacts/models/{config['risk_version']}"),
            "results": project_path(root, f"evaluation/results/{config['risk_version']}"),
            "splits": project_path(root, f"splits/{config['risk_version']}")}


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- step 06
def run_dataset(root, config_path) -> dict:
    config = load_risk_config(config_path)
    d = _dirs(root, config)
    df = load_analytics(root, config["feature_version"])["df"]
    samples = assign_splits(build_samples(df, config), config)
    checks = protocol_checks(samples, config)
    if not checks["all_passed"]:
        raise AssertionError(f"Protocol checks failed: {checks}")
    d["data"].mkdir(parents=True, exist_ok=True)
    samples.to_parquet(d["data"] / "all_samples.parquet", index=False)
    for name in SPLIT_NAMES:
        samples.loc[samples.split.eq(name)].to_parquet(d["data"] / f"{name}.parquet", index=False)
    samples.loc[samples.split.eq("excluded")].to_parquet(d["data"] / "excluded_samples.parquet", index=False)
    d["splits"].mkdir(parents=True, exist_ok=True)
    ids = samples[["sample_id", "ticker", "window_end_period", "target_period", "split", "exclusion_reason"]]
    ids.to_csv(d["splits"] / "sample_ids.csv", index=False)
    summary = split_summary(samples)
    exclusions = (samples.loc[samples.split.eq("excluded")].groupby(["exclusion_reason"]).size()
                  .rename("samples").reset_index())
    excl_by_industry = (samples.assign(excluded=samples.split.eq("excluded"))
                        .groupby("industry").excluded.agg(["sum", "size"]).reset_index()
                        .rename(columns={"sum": "excluded", "size": "candidates"}))
    _write_json(d["manifest"] / "split.json", {
        "risk_version": config["risk_version"], "created_at": utc_now(), "protocol": config["protocol"],
        "research_mode": config["research_mode"], "label": config["label"], "cutoffs": config["splits"],
        "protocol_checks": checks, "summary": summary.to_dict("records"),
        "exclusions": exclusions.to_dict("records"),
        "sample_ids_sha256": sha256((d["splits"] / "sample_ids.csv").read_bytes()),
        "point_in_time_eligible": False,
        "note": "decision_at uses a statutory-deadline proxy; results are a retrospective backtest.",
    })
    return {"samples": samples, "summary": summary, "checks": checks, "exclusions": exclusions,
            "exclusions_by_industry": excl_by_industry}


def load_split(root, config, name) -> pd.DataFrame:
    path = _dirs(root, config)["data"] / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path.name}; chạy bước 06 trước.")
    return pd.read_parquet(path)


# ---------------------------------------------------------------- step 07
def run_mining(root, config_path, display_params=None) -> dict:
    """Fit global/industry encoders on train and export inspectable pattern tables."""
    config = load_risk_config(config_path)
    if config["encoder"].get("type") == "itemset":
        return _run_mining_itemset(root, config, display_params)
    d = _dirs(root, config)
    train = load_split(root, config, "train")
    p = display_params or {"min_windows": 5, "min_companies": 3, "min_growth_rate": 2.0}
    enc_kw = {k: config["encoder"][k] for k in ("q_high", "q_low", "min_industry_companies")}
    outputs = {}
    for mode in ("global", "industry"):
        encoder = StateEncoder(mode, **enc_kw).fit(train)
        seqs = encoder.transform(train)
        y = train.y.astype(int).tolist()
        stats = pattern_table(seqs.tolist(), train.ticker.tolist(), y)
        rows = [s.to_dict() for s in stats.values()]
        pooled_emerging = emerging_patterns(stats, p["min_windows"], p["min_companies"], p["min_growth_rate"], 40)
        frequent = frequent_patterns(stats, p["min_windows"], p["min_companies"], 40)
        per_industry = {}
        if mode == "industry":
            for industry, idx in train.groupby("industry").groups.items():
                sub = train.loc[idx]
                st = pattern_table(seqs.loc[idx].tolist(), sub.ticker.tolist(), sub.y.astype(int).tolist(), industry)
                per_industry[industry] = {
                    "windows": int(len(sub)), "risk_windows": int(sub.y.sum()), "companies": int(sub.ticker.nunique()),
                    "emerging": [s.to_dict() for s in emerging_patterns(st, p["min_windows"], p["min_companies"],
                                                                        p["min_growth_rate"], 15)]}
        token_dist = pd.Series([t for s in seqs for t in s]).value_counts().rename_axis("token").reset_index(name="count")
        token_dist["meaning"] = token_dist.token.map(token_meaning)
        out = d["patterns"] / mode
        _write_json(out / "encoder.json", encoder.to_dict())
        _write_json(out / "patterns.json", {"params": p, "frequent": [s.to_dict() for s in frequent],
                                            "emerging": [s.to_dict() for s in pooled_emerging],
                                            "per_industry": per_industry})
        _write_json(out / "matching_config.json", {"min_length": 2, "max_length": 3, "max_gap": 1,
                                                   "support": "one count per window", "matcher": "matches_pattern"})
        pd.DataFrame(rows).to_csv(out / "all_candidates.csv", index=False, encoding="utf-8-sig")
        token_dist.to_csv(out / "token_distribution.csv", index=False, encoding="utf-8-sig")
        outputs[mode] = {"encoder": encoder, "frequent": frequent, "emerging": pooled_emerging,
                         "per_industry": per_industry, "tokens": token_dist, "candidates": pd.DataFrame(rows)}
    return outputs


def _run_mining_itemset(root, config, display_params=None) -> dict:
    """v3: itemset sequences with missing values, smoothed GR + Fisher screen, back-off per industry."""
    d = _dirs(root, config)
    train = load_split(root, config, "train")
    grid = config["mining"]["grid"]
    base = {"min_windows": grid["min_windows"][0], "min_companies": grid["min_companies"][0],
            "min_growth_rate": grid["min_growth_rate"][0]}
    p = {**candidate_params("B4", config)[0]["mining"], **base, **(display_params or {})}
    y = train.y.astype(int)
    outputs = {}
    for mode, method_id in (("global", "B3"), ("industry", "C1")):
        method = RiskMethod(method_id, config["history_features"], candidate_params(method_id, config)[0])
        encoder = method._make_encoder().fit(train)
        seqs = encoder.transform(train)
        bits = encoder_bits(encoder)
        pooled = PatternBlock("emerging_pooled", encoder, p)
        stats = pooled._table(seqs.tolist(), train.ticker.tolist(), y.tolist(), "all")
        pooled_emerging = pooled._emerging(stats, 40, seqs.tolist(), "all")
        frequent = frequent_patterns(stats, p["min_windows"], p["min_companies"], 40)
        per_industry = {}
        if mode == "industry":
            block = PatternBlock("emerging_industry", encoder, p).fit(train, seqs, 15)
            for industry, sub in train.groupby("industry"):
                group = block.group_map.get(industry, "all")
                per_industry[industry] = {
                    "windows": int(len(sub)), "risk_windows": int(sub.y.sum()), "companies": int(sub.ticker.nunique()),
                    "mined_in": group, "emerging": [x.to_dict() for x in block.patterns.get(group, [])]}
        token_dist = pd.Series([t for s in seqs for t in s]).value_counts().rename_axis("token").reset_index(name="count")
        token_dist["meaning"] = token_dist.token.map(lambda t: token_meaning(t, bits))
        rows = [x.to_dict() for x in stats.values() if x.count >= p["min_windows"]]
        out = d["patterns"] / mode
        _write_json(out / "encoder.json", encoder.to_dict())
        _write_json(out / "patterns.json", {"params": p, "frequent": [x.to_dict() for x in frequent],
                                            "emerging": [x.to_dict() for x in pooled_emerging],
                                            "per_industry": per_industry})
        _write_json(out / "matching_config.json", {
            "min_length": p.get("min_length", 2), "max_length": p.get("max_length", 3), "max_gap": p.get("max_gap", 1),
            "max_element_size": p.get("max_element_size", 2), "sequence_quarters": encoder.sequence_quarters,
            "support": "one count per window", "matcher": "matches_itemset_pattern",
            "element": "string over {1,.}: 1 = signal required, . = any; x (missing) never satisfies 1"})
        pd.DataFrame(rows).to_csv(out / "all_candidates.csv", index=False, encoding="utf-8-sig")
        token_dist.to_csv(out / "token_distribution.csv", index=False, encoding="utf-8-sig")
        outputs[mode] = {"encoder": encoder, "frequent": frequent, "emerging": pooled_emerging,
                         "per_industry": per_industry, "tokens": token_dist, "candidates": pd.DataFrame(rows)}
    return outputs


# ---------------------------------------------------------------- step 08
def run_training(root, config_path) -> dict:
    config = load_risk_config(config_path)
    d = _dirs(root, config)
    train, validation = load_split(root, config, "train"), load_split(root, config, "validation")
    if set(train.sample_id) & set(validation.sample_id):
        raise AssertionError("Train and validation overlap.")
    registry, trials, val_scores = [], [], validation[["sample_id", "ticker", "industry", "y"]].copy()
    for method_id in config["methods"]:
        method, method_trials = select_method(method_id, train, validation, config)
        trials += method_trials
        val_scores[method_id] = method.score(validation)
        bundle_dir = d["models"] / "methods" / method_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(method, bundle_dir / "bundle.joblib")
        info = {"method_id": method_id, "label": METHOD_SPECS[method_id]["label"], "params": method.params,
                "threshold": method.threshold, "validation": method.validation,
                "n_features": len(method.feature_names), "feature_names": method.feature_names,
                "trained_on": {"split": "train", "samples": int(len(train)),
                               "cutoff": config["splits"]["train_fit_cutoff"]},
                "bundle_sha256": sha256((bundle_dir / "bundle.joblib").read_bytes())}
        if method.pattern_block is not None:
            info["encoder"] = method.pattern_block.encoder.to_dict()
            info["patterns"] = {g: [p.to_dict() for p in ps] for g, ps in method.pattern_block.patterns.items()}
        _write_json(bundle_dir / "method.json", info)
        registry.append({k: info[k] for k in ("method_id", "label", "threshold", "validation", "n_features",
                                              "bundle_sha256")})
    selectable = [r for r in registry if r["method_id"] != "P0"]
    best = max(selectable, key=lambda r: (round(r["validation"]["pr_auc"], 6), -r["n_features"]))
    _write_json(d["manifest"] / "comparison_registry.json", {
        "risk_version": config["risk_version"], "created_at": utc_now(), "methods": registry,
        "selection_metric": config["model"]["selection_metric"], "selection_cutoff": config["splits"]["selection_cutoff"]})
    _write_json(d["manifest"] / "selected_model.json", {
        "method_id": best["method_id"], "reason": "highest validation PR-AUC among model-based methods",
        "validation": best["validation"], "threshold": best["threshold"]})
    d["results"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(d["results"] / "risk_validation.csv", index=False)
    val_scores.to_parquet(d["results"] / "validation_scores.parquet", index=False)
    return {"registry": registry, "trials": pd.DataFrame(trials), "selected": best["method_id"],
            "validation_scores": val_scores}


def load_method(root, config, method_id):
    path = _dirs(root, config)["models"] / "methods" / method_id / "bundle.joblib"
    info = json.loads((path.parent / "method.json").read_text(encoding="utf-8"))
    if sha256(path.read_bytes()) != info["bundle_sha256"]:
        raise ValueError(f"Bundle {method_id} changed after training.")
    return joblib.load(path)


# ---------------------------------------------------------------- step 09
def run_evaluation(root, config_path) -> dict:
    config = load_risk_config(config_path)
    d = _dirs(root, config)
    registry = json.loads((d["manifest"] / "comparison_registry.json").read_text(encoding="utf-8"))
    selected = json.loads((d["manifest"] / "selected_model.json").read_text(encoding="utf-8"))["method_id"]
    test = load_split(root, config, "test")
    frame = test[["sample_id", "ticker", "industry", "sample_role", "y", "lead_days_to_target_end",
                  "window_end_period", "target_period"]].copy()
    thresholds = {}
    for entry in registry["methods"]:
        method = load_method(root, config, entry["method_id"])
        frame[entry["method_id"]] = method.score(test)
        thresholds[entry["method_id"]] = method.threshold
    B = config["bootstrap"]["resamples"]
    rows = []
    for mid, thr in thresholds.items():
        pm = point_metrics(frame.y, frame[mid], thr)
        ci = bootstrap_ci(frame, mid, thr, resamples=B, seed=config["seed"])
        rows.append({"method_id": mid, "label": METHOD_SPECS[mid]["label"], "threshold": thr, **pm,
                     **{f"{m}_{side}": ci[m][k] for m in ("pr_auc", "roc_auc", "f1")
                        for k, side in ((0, "lo"), (1, "hi"))}})
    metrics = pd.DataFrame(rows)
    comparisons = []
    for a, b, question in (("B1", "P0", "Lịch sử 4 quý so với persistence"), ("B1", "B0", "Lịch sử 4 quý so với quý gần nhất"),
                           ("B2", "B1", "Giá trị của mẫu phổ biến"), ("B3", "B1", "Giá trị của mẫu emerging"),
                           ("C1", "B3", "Ngưỡng theo ngành"), ("B4", "C1", "Khai phá riêng theo ngành"),
                           ("B4", "B1", "Toàn bộ cơ chế industry-aware so với H"),
                           ("B1X", "B1", "Thêm số quý và tín hiệu thô (không mẫu)"),
                           ("C1", "B1X", "Mẫu theo ngành so với H mở rộng cùng thông tin thô"),
                           ("B4", "B1X", "Khai phá theo ngành (lùi cấp) so với H mở rộng")):
        if a in frame and b in frame:
            comparisons.append({"comparison": f"{a} − {b}", "question": question,
                                **paired_delta(frame, a, b, resamples=B, seed=config["seed"])})
    comparisons = pd.DataFrame(comparisons)
    per_industry = by_group(frame, selected, thresholds[selected], "industry", min_n=25)
    per_role = by_group(frame, selected, thresholds[selected], "sample_role", min_n=10)
    per_period = by_group(frame, selected, thresholds[selected], "target_period", min_n=10)
    out = d["results"] / "final"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "test_predictions.parquet", index=False)
    metrics.to_csv(out / "risk_metrics.csv", index=False)
    comparisons.to_csv(out / "ablation_deltas.csv", index=False)
    per_industry.to_csv(out / "by_industry.csv", index=False, encoding="utf-8-sig")
    per_role.to_csv(out / "by_sample_role.csv", index=False)
    per_period.to_csv(out / "by_target_period.csv", index=False)
    _write_json(out / "manifest.json", {
        "risk_version": config["risk_version"], "evaluated_at": utc_now(), "registry": registry,
        "selected": selected, "test_samples": int(len(frame)), "test_companies": int(frame.ticker.nunique()),
        "positives": int(frame.y.sum()), "lead_days_median": float(frame.lead_days_to_target_end.median()),
        "fit_calls": 0, "note": "Bundles loaded and scored only; no fitting, mining or threshold tuning."})
    return {"metrics": metrics, "comparisons": comparisons, "per_industry": per_industry, "per_role": per_role,
            "per_period": per_period, "predictions": frame, "selected": selected}


def run_scoring(root, config_path) -> pd.DataFrame:
    """Score every sample (all splits) with the selected bundle, with explanations, for the app."""
    config = load_risk_config(config_path)
    d = _dirs(root, config)
    selected = json.loads((d["manifest"] / "selected_model.json").read_text(encoding="utf-8"))["method_id"]
    all_samples = pd.read_parquet(d["data"] / "all_samples.parquet")
    samples = all_samples.loc[all_samples.split.isin(SPLIT_NAMES)].reset_index(drop=True)
    method = load_method(root, config, selected)
    out = samples[["sample_id", "ticker", "industry", "sample_role", "split", "window_end_period", "target_period",
                   "decision_at", "target_period_end", "label_available_at", "lead_days_to_target_end", "y"]].copy()
    out["score"] = method.score(samples)
    out["alert"] = out.score >= method.threshold
    out["threshold"] = method.threshold
    out["method_id"] = selected
    contributions = method.contributions(samples)
    out["top_factors"] = [json.dumps(c, ensure_ascii=False) for c in contributions]
    # Sequences under the method's encoder (or the industry encoder for display if none).
    encoder = method.pattern_block.encoder if method.pattern_block else _display_encoder(root, config)
    seqs = encoder.transform(samples)
    out["tokens"] = [json.dumps(s) for s in seqs]
    out["matched_patterns"] = [json.dumps(method.pattern_block.matched(ind, s), ensure_ascii=False)
                               if method.pattern_block else "[]" for ind, s in zip(samples.industry, seqs)]
    out["score_basis"] = np.where(out.split.isin(["train", "validation"]), "in_sample_or_selection", "out_of_sample")
    out["status"] = "scored"
    if (config["label"].get("population") == "not_distressed") and "distressed_now" in all_samples:
        # Firms already in distress at the latest quarter are not scored for onset; they are shown as such.
        latest = all_samples.window_end_index.max()
        dist = all_samples.loc[all_samples.window_end_index.eq(latest) & all_samples.distressed_now.eq(1)]
        dist = dist.loc[~dist.ticker.isin(out.loc[out.split.eq("inference"), "ticker"])].reset_index(drop=True)
        if len(dist):
            extra = dist[["sample_id", "ticker", "industry", "sample_role", "window_end_period", "target_period",
                          "decision_at", "target_period_end", "label_available_at", "lead_days_to_target_end",
                          "y"]].copy()
            extra["split"] = "distressed"
            extra["score"], extra["alert"], extra["threshold"] = np.nan, True, method.threshold
            extra["method_id"] = selected
            extra["top_factors"] = [json.dumps([{"feature": "ttm_net_income_lag0", "contribution": float(v)}])
                                    for v in dist.ttm_net_income_lag0]
            extra["tokens"] = [json.dumps(t) for t in encoder.transform(dist)]
            extra["matched_patterns"] = "[]"
            extra["score_basis"] = "already_distressed"
            extra["status"] = "distressed"
            out = pd.concat([out, extra], ignore_index=True)
    out.to_parquet(d["data"] / "scores.parquet", index=False)
    return out


def _display_encoder(root, config):
    train = load_split(root, config, "train")
    if config["encoder"].get("type") == "itemset":
        method = RiskMethod("C1", config["history_features"], candidate_params("C1", config)[0])
        return method._make_encoder().fit(train)
    return StateEncoder("industry", **{k: config["encoder"][k] for k in ("q_high", "q_low", "min_industry_companies")}
                        ).fit(train)
