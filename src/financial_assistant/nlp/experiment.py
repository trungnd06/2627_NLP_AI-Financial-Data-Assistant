"""Steps 04/05/09 (NLP): build the benchmark, run methods on a split, score and save.

Development (step 05) may only use ``examples`` and ``dev``; ``test`` is scored in step 09.
"""

from collections import Counter
import json
from pathlib import Path

import pandas as pd
import yaml

from ..data.features import load_analytics
from ..data.storage import sha256, utc_now
from ..evaluation.nlp import score_answer, summarize
from ..execution.runner import SandboxRunner, run_inline
from ..utils.paths import project_path
from .benchmark import build_questions, compute_gold, finalize_actions
from .generator import TextToPandas
from .llm import FATAL_MARKERS, llm_settings, load_local_env, make_llm
from .schema_linking.catalog import Catalog


def _plain(o):
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Not JSON serializable: {type(o).__name__}")


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_plain)


def _frames(data):
    return {"df": data["df"].drop(columns=["available_at", "period_end"], errors="ignore"), "dfy": data["dfy"]}


def build_benchmark(root, app_config: dict, eval_config: dict) -> dict:
    data = load_analytics(root, app_config["feature_version"])
    industry_map = pd.read_parquet(project_path(
        root, "data/metadata/vndirect_icb_20261204_v1/industry_map.parquet"))
    outside = industry_map.loc[industry_map.floor.isin(["HOSE"]) & ~industry_map.ticker.isin(data["df"].ticker)
                               & industry_map.ticker.str.fullmatch(r"[A-Z]{3}")].ticker.tolist()
    questions = build_questions(data["df"], data["dfy"], outside, seed=eval_config["seed"],
                                per_family=eval_config["per_family"])
    frames = _frames(data)
    truths = compute_gold(questions, frames, run_inline)
    finalize_actions(questions, truths)
    version = eval_config["benchmark_version"]
    qdir = project_path(root, f"evaluation/questions/{version}")
    gdir = project_path(root, f"evaluation/ground_truth/{version}")
    qdir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    for split in ("examples", "dev", "test"):
        rows = [q for q in questions if q["split"] == split]
        (qdir / f"{split}.jsonl").write_text("".join(_dumps(r) + "\n" for r in rows),
                                            encoding="utf-8")
    (gdir / "ground_truth.jsonl").write_text("".join(_dumps(t) + "\n" for t in truths),
                                             encoding="utf-8")
    families = {}
    for q in questions:
        families.setdefault(q["template_family_id"], set()).add(q["split"])
    leak = [f for f, s in families.items() if len(s) > 1]
    if leak:
        raise AssertionError(f"Template families split across sets: {leak}")
    manifest = {
        "benchmark_version": version, "created_at": utc_now(), "feature_version": app_config["feature_version"],
        "questions": len(questions), "by_split": dict(Counter(q["split"] for q in questions)),
        "by_action": dict(Counter(q["expected_action"] for q in questions)),
        "by_query_type": dict(Counter(q["query_type"] for q in questions)),
        "family_split": {f: sorted(s)[0] for f, s in families.items()},
        "files": {p.name: sha256(p.read_bytes()) for p in sorted(qdir.glob("*.jsonl"))},
        "ground_truth_sha256": sha256((gdir / "ground_truth.jsonl").read_bytes()),
        "contract": "configs/evaluation.yaml",
        "authoring_note": "Questions are generated from 60 hand-written template families; gold code is "
                          "independent from the parser's code generator and was executed on the frozen snapshot.",
    }
    (qdir / "benchmark_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return {"questions": questions, "truths": truths, "manifest": manifest}


def load_benchmark(root, version: str):
    qdir = project_path(root, f"evaluation/questions/{version}")
    gdir = project_path(root, f"evaluation/ground_truth/{version}")
    read = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = {s: read(qdir / f"{s}.jsonl") for s in ("examples", "dev", "test")}
    truths = {t["question_id"]: t for t in read(gdir / "ground_truth.jsonl")}
    return questions, truths


def run_methods(root, app_config: dict, eval_config: dict, split: str, methods: list[str], run_id: str,
                allow_test: bool = False) -> dict:
    if split == "test" and not allow_test:
        raise PermissionError("Test split is reserved for step 09 (pass allow_test=True there).")
    data = load_analytics(root, app_config["feature_version"])
    frames = _frames(data)
    catalog = Catalog.from_frames(data["df"], data["companies"])
    questions, truths = load_benchmark(root, eval_config["benchmark_version"])
    dictionary = json.loads(project_path(root, f"data/features/{app_config['feature_version']}/data_dictionary.json")
                            .read_text(encoding="utf-8"))["columns"]
    llm = None
    load_local_env(root)
    provider, model = llm_settings(app_config["nlp"])
    if any(m != "rule_based" for m in methods):
        cache = app_config["nlp"].get("llm_cache_dir")
        llm = make_llm(app_config["nlp"], cache_dir=project_path(root, cache) if cache else None)
    out_dir = project_path(root, f"evaluation/results/{run_id}/nlp_{split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries, all_rows = {}, []
    with SandboxRunner(frames, timeout=app_config["nlp"]["sandbox_timeout_seconds"]) as runner:
        t2p = TextToPandas(frames, catalog, runner, dictionary=dictionary, examples=questions["examples"], llm=llm,
                           max_repairs=app_config["nlp"]["max_repairs"])
        for method in methods:
            rows = []
            for q in questions[split]:
                answer = t2p.answer(q["question"], method)
                row = score_answer(q, truths[q["question_id"]], answer, eval_config)
                row.update(method=method, question=q["question"])
                rows.append(row)
                if method != "rule_based" and any(k in (answer.error or "") for k in FATAL_MARKERS):
                    print(f"  {method}: dừng – {answer.error}")
                    break
            frame = pd.DataFrame(rows)
            frame.to_csv(out_dir / f"{method}.csv", index=False, encoding="utf-8-sig")
            summaries[method] = summarize(frame)
            summaries[method]["completed"] = len(frame) == len(questions[split])
            if method != "rule_based":
                summaries[method]["llm"] = {"provider": provider, "model": model}
            all_rows.append(frame)
    combined = pd.concat(all_rows, ignore_index=True)
    # Merge with methods scored earlier in this directory (e.g. the LLM methods when only the rules are re-run),
    # so a partial re-run never drops results; methods run now replace their previous entry.
    summary_path = out_dir / "summary.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    merged = {m: v for m, v in previous.get("methods", {}).items()
              if m not in summaries and (out_dir / f"{m}.csv").is_file()}
    merged.update(summaries)
    every = pd.concat([pd.read_csv(out_dir / f"{m}.csv", encoding="utf-8-sig") for m in merged], ignore_index=True)
    by_type = (every.groupby(["method", "query_type"]).correct.mean().unstack(0).round(3))
    by_type.to_csv(out_dir / "accuracy_by_query_type.csv", encoding="utf-8-sig")
    summaries = merged
    (out_dir / "summary.json").write_text(json.dumps({"split": split, "run_id": run_id, "created_at": utc_now(),
                                                      "methods": summaries}, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return {"summaries": summaries, "rows": combined, "by_type": by_type, "out_dir": out_dir}


def load_configs(root):
    app = yaml.safe_load(Path(project_path(root, "configs/app.yaml")).read_text(encoding="utf-8"))
    ev = yaml.safe_load(Path(project_path(root, "configs/evaluation.yaml")).read_text(encoding="utf-8"))
    return app, ev
