"""Paired analysis of all scored Text-to-Pandas runs (dev, test, both stress sets).

  python scripts/analyze_nlp.py                 # reads evaluation/results/<benchmark_version>/nlp_*
  python scripts/analyze_nlp.py --run-id nlp_bench_v2

Writes evaluation/results/<run>/nlp_analysis/: accuracy.csv (Wilson 95% CI), pairwise.csv (exact McNemar,
Holm-adjusted per split), errors.csv (error taxonomy), cost.csv (latency, tokens, LLM share, self-repair),
oracle.csv (rules vs. each LLM method), by_query_type.csv and summary.json. Uses only stored results:
no LLM call is made here.
"""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from financial_assistant.data.storage import utc_now
from financial_assistant.evaluation.compare import (ERROR_LABELS, accuracy_table, by_type_table, cost_table,
                                                    error_table, load_split, oracle_table, pairwise_table)
from financial_assistant.nlp.experiment import load_configs
from financial_assistant.utils.paths import get_project_root, project_path

# Result directory -> split label. The *_prefix directories are the frozen pre-fix stress runs.
SPLITS = {"nlp_dev": "dev", "nlp_test": "test", "nlp_stress": "stress_v1", "nlp_stress_v2": "stress_v2",
          "nlp_stress_v3": "stress_v3"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    root = get_project_root(Path(__file__))
    _, ev = load_configs(root)
    run_id = args.run_id or ev["benchmark_version"]
    base = project_path(root, f"evaluation/results/{run_id}")
    frames = [load_split(base / d, s) for d, s in SPLITS.items() if (base / d).is_dir()]
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
    out = base / "nlp_analysis"
    out.mkdir(parents=True, exist_ok=True)
    tables = {"accuracy": accuracy_table(frame), "pairwise": pairwise_table(frame), "errors": error_table(frame),
              "cost": cost_table(frame), "oracle": oracle_table(frame), "by_query_type": by_type_table(frame)}
    for name, table in tables.items():
        table.round(6).to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    significant = tables["pairwise"].query("p_holm < 0.05") if len(tables["pairwise"]) else tables["pairwise"]
    summary = {
        "run_id": run_id, "created_at": utc_now(),
        "splits": {s: sorted(frame.loc[frame.split.eq(s), "method"].unique()) for s in frame.split.unique()},
        "accuracy": tables["accuracy"].round(4).to_dict("records"),
        "significant_pairs": significant.round(4).to_dict("records"),
        "error_labels": ERROR_LABELS,
        "notes": ["McNemar exact test on paired questions, Holm correction within each split.",
                  "llm_full retrieves few-shot examples from the benchmark examples split, which shares template "
                  "families with dev/test; the hand-written stress sets are the cleaner out-of-template test.",
                  "nlp_stress_v2 was frozen before the parser fixes; rule-based results on it after the fixes are "
                  "no longer held out (see nlp_stress_v2_prefix), LLM results on it are."],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
                                      encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tables["accuracy"].round(3).to_string(index=False))
        print(tables["pairwise"].round(4).to_string(index=False))
        print(tables["errors"].to_string(index=False))
        print(tables["cost"].round(2).to_string(index=False))
    print("saved to", out)


if __name__ == "__main__":
    main()
