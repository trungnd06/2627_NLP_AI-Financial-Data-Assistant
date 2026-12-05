"""Robustness of Text-to-Pandas to meaning-preserving input noise (post-hoc; nothing is tuned on it).

  python scripts/run_robustness.py                                  # rule_based, all perturbations, dev+test
  python scripts/run_robustness.py --methods llm_full hybrid --sample 40 \
      --perturbations original no_diacritics chat_style_typo        # LLM on a fixed seeded subsample

Each question of the template benchmark (dev and test) is rewritten by every perturbation of
financial_assistant.evaluation.perturb and scored against the unchanged gold answer. Paired drops
against the original wording are tested with the exact McNemar test (Holm-adjusted per method).
Writes evaluation/results/<benchmark_version>/nlp_robustness/.
"""

import argparse
import json
from pathlib import Path
import random
import sys

import pandas as pd

from financial_assistant.data.features import load_analytics
from financial_assistant.data.storage import utc_now
from financial_assistant.evaluation.compare import holm, mcnemar_exact, wilson
from financial_assistant.evaluation.nlp import score_answer
from financial_assistant.evaluation.perturb import PERTURBATIONS, perturb
from financial_assistant.execution.runner import SandboxRunner
from financial_assistant.nlp.experiment import load_benchmark, load_configs
from financial_assistant.nlp.generator import METHODS, TextToPandas
from financial_assistant.nlp.llm import FATAL_MARKERS, load_local_env, make_llm
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.utils.paths import get_project_root, project_path


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="*", choices=list(METHODS), default=["rule_based"])
    parser.add_argument("--perturbations", nargs="*", choices=list(PERTURBATIONS), default=list(PERTURBATIONS))
    parser.add_argument("--splits", nargs="*", choices=["dev", "test"], default=["dev", "test"])
    parser.add_argument("--sample", type=int, default=0, help="fixed seeded subsample per split (0 = all)")
    parser.add_argument("--salt", default="v1", help="perturbation draw: v1 = frozen pre-fix draw; any other "
                        "value gives fresh perturbations never seen while improving the parser")
    args = parser.parse_args()
    perturbations = ["original"] + [p for p in args.perturbations if p != "original"]
    root = get_project_root(Path(__file__))
    app, ev = load_configs(root)
    data = load_analytics(root, app["feature_version"])
    frames = {"df": data["df"].drop(columns=["available_at", "period_end"], errors="ignore"), "dfy": data["dfy"]}
    questions, truths = load_benchmark(root, ev["benchmark_version"])
    catalog = Catalog.from_frames(data["df"], data["companies"])
    dictionary = json.loads(project_path(root, f"data/features/{app['feature_version']}/data_dictionary.json")
                            .read_text(encoding="utf-8"))["columns"]
    llm = None
    if any(m != "rule_based" for m in args.methods):
        load_local_env(root)
        cache = app["nlp"].get("llm_cache_dir")
        llm = make_llm(app["nlp"], cache_dir=project_path(root, cache) if cache else None)
        if llm is None:
            raise SystemExit("No LLM credentials for the requested methods.")
    rows = []
    with SandboxRunner(frames, timeout=app["nlp"]["sandbox_timeout_seconds"]) as runner:
        t2p = TextToPandas(frames, catalog, runner, dictionary=dictionary, examples=questions["examples"], llm=llm,
                           max_repairs=app["nlp"]["max_repairs"])
        for split in args.splits:
            qs = questions[split]
            if args.sample and args.sample < len(qs):
                qs = random.Random(f"robustness|{split}").sample(qs, args.sample)
            for method in args.methods:
                for name in perturbations:
                    for q in qs:
                        text = perturb(q, name, args.salt)
                        answer = t2p.answer(text, method)
                        row = score_answer(q, truths[q["question_id"]], answer, ev)
                        row.update(method=method, perturbation=name, question=text, split=split)
                        rows.append(row)
                        if method != "rule_based" and any(k in (answer.error or "") for k in FATAL_MARKERS):
                            raise SystemExit(f"{method}: dừng – {answer.error} (chạy lại sau; đã lưu đệm)")
                print(f"  {split}/{method}: done")
    frame = pd.DataFrame(rows)
    frame["correct"] = frame.correct.astype(bool)
    out = project_path(root, f"evaluation/results/{ev['benchmark_version']}/nlp_robustness")
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.methods == ["rule_based"] and not args.sample else "_" + "_".join(args.methods) + (
        f"_n{args.sample}" if args.sample else "")
    tag += "" if args.salt == "v1" else f"_salt-{args.salt}"
    frame.to_csv(out / f"results{tag}.csv", index=False, encoding="utf-8-sig")
    table = []
    for method, g in frame.groupby("method", sort=False):
        block = []
        both = g.assign(qkey=g.split + "/" + g.question_id)
        base = both[both.perturbation == "original"].set_index("qkey").correct
        for name, part in both.groupby("perturbation", sort=False):
            k, n = int(part.correct.sum()), len(part)
            lo, hi = wilson(k, n)
            test = mcnemar_exact(base, part.set_index("qkey").correct)
            block.append({"method": method, "perturbation": name, "n": n, "accuracy": k / n, "ci_low": lo,
                          "ci_high": hi, "drop_vs_original": float(base.mean()) - k / n,
                          "lost": test["only_a"], "gained": test["only_b"], "p_value": test["p_value"]})
        for row, adj in zip(block, holm([b["p_value"] for b in block])):
            row["p_holm"] = adj
        table += block
    table = pd.DataFrame(table)
    table.round(6).to_csv(out / f"accuracy{tag}.csv", index=False, encoding="utf-8-sig")
    examples = {name: perturb(questions["dev"][0], name, args.salt) for name in perturbations}
    (out / f"summary{tag}.json").write_text(json.dumps({
        "created_at": utc_now(), "salt": args.salt, "methods": args.methods, "splits": args.splits, "sample": args.sample,
        "perturbations": perturbations, "example": examples, "results": table.round(4).to_dict("records"),
        "note": "Post-hoc robustness test; perturbations keep tickers, numbers and periods, so the gold answer "
                "is unchanged. Seeded per (question, perturbation). McNemar exact vs original, Holm per method."},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 200):
        print(table.round(3).to_string(index=False))
    print("saved to", out)


if __name__ == "__main__":
    main()
