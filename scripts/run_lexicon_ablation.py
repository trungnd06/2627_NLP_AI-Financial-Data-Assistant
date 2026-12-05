"""Lexicon ablation of the rule-based parser (no LLM needed).

    python scripts/run_lexicon_ablation.py

Runs ``rule_based`` under each variant of :mod:`financial_assistant.nlp.ablation` on the dev and
test splits of the template benchmark and on the hand-written stress set, with the same scoring
contract. This is a post-hoc analysis: nothing is tuned on its results. Paired differences
against the full lexicon are tested with an exact McNemar test.
"""

import json
from pathlib import Path
import sys

import pandas as pd
from scipy.stats import binomtest

from financial_assistant.data.features import load_analytics
from financial_assistant.data.storage import utc_now
from financial_assistant.evaluation.nlp import score_answer, summarize
from financial_assistant.execution.runner import SandboxRunner
from financial_assistant.nlp.ablation import VARIANTS, lexicon_size, lexicon_variant
from financial_assistant.nlp.experiment import load_benchmark, load_configs
from financial_assistant.nlp.generator import TextToPandas
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.utils.paths import get_project_root, project_path


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def mcnemar(base: pd.Series, other: pd.Series) -> dict:
    lost, gained = int((base & ~other).sum()), int((~base & other).sum())
    p = binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0
    return {"lost": lost, "gained": gained, "p_value": round(float(p), 4)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    app, ev = load_configs(root)
    data = load_analytics(root, app["feature_version"])
    frames = {"df": data["df"].drop(columns=["available_at", "period_end"], errors="ignore"), "dfy": data["dfy"]}
    questions, truths = load_benchmark(root, ev["benchmark_version"])
    sets = {"dev": questions["dev"], "test": questions["test"],
            "stress": read_jsonl(project_path(root, "evaluation/questions/nlp_stress_v1/stress.jsonl")),
            "stress_v2": read_jsonl(project_path(root, "evaluation/questions/nlp_stress_v2/stress.jsonl"))}
    for version in ("nlp_stress_v1", "nlp_stress_v2"):
        truths.update({t["question_id"]: t for t in
                       read_jsonl(project_path(root, f"evaluation/questions/{version}/ground_truth.jsonl"))})
    rows = []
    with SandboxRunner(frames, timeout=app["nlp"]["sandbox_timeout_seconds"]) as runner:
        for variant in VARIANTS:
            with lexicon_variant(variant):
                catalog = Catalog.from_frames(data["df"], data["companies"])
                t2p = TextToPandas(frames, catalog, runner, llm=None)
                for split, qs in sets.items():
                    for q in qs:
                        row = score_answer(q, truths[q["question_id"]], t2p.answer(q["question"], "rule_based"), ev)
                        row.update(variant=variant, split=split, question=q["question"])
                        rows.append(row)
            print(f"  {variant}: done")
    frame = pd.DataFrame(rows)
    frame["correct"] = frame.correct.astype("boolean").fillna(False).astype(bool)
    out = project_path(root, f"evaluation/results/{ev['benchmark_version']}/nlp_ablation")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
    summary = {}
    for split in sets:
        part = frame[frame.split == split]
        base = part[part.variant == "full"].set_index("question_id").correct
        summary[split] = {}
        for variant, group in part.groupby("variant", sort=False):
            other = group.set_index("question_id").correct.reindex(base.index)
            summary[split][variant] = {**summarize(group), "vs_full": mcnemar(base, other)}
    table = pd.DataFrame({(s, v): {"accuracy": summary[s][v]["overall_accuracy"]} for s in summary for v in summary[s]}).T
    table.to_csv(out / "accuracy.csv", encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps({
        "created_at": utc_now(), "method": "rule_based", "variants": VARIANTS, "lexicon_size": lexicon_size(),
        "note": "Post-hoc analysis; no component was tuned on these numbers. McNemar exact test vs full.",
        "splits": summary}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in summary:
        print(split, {v: (round(s["overall_accuracy"], 3), s["vs_full"]["lost"], s["vs_full"]["p_value"])
                      for v, s in summary[split].items()})


if __name__ == "__main__":
    main()
