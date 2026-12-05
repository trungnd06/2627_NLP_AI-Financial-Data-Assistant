"""Steps 06-09 (risk) from the terminal: dataset -> mining -> selection -> frozen test -> app scores.

  python scripts/run_risk_pipeline.py                 # all steps
  python scripts/run_risk_pipeline.py --steps 06 07   # a subset
"""

import argparse
from pathlib import Path
import sys

from financial_assistant.risk.pipeline import (run_dataset, run_evaluation, run_mining, run_scoring,
                                               run_training)
from financial_assistant.utils.paths import get_project_root, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/risk.yaml")
    parser.add_argument("--steps", nargs="*", default=["06", "07", "08", "09", "score"])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    cfg = project_path(root, args.config)
    if "06" in args.steps:
        out = run_dataset(root, cfg)
        print("[06] split summary\n", out["summary"].to_string(index=False))
    if "07" in args.steps:
        out = run_mining(root, cfg)
        for mode, o in out.items():
            print(f"[07] {mode}: {len(o['emerging'])} pooled emerging, {len(o['frequent'])} frequent patterns")
    if "08" in args.steps:
        out = run_training(root, cfg)
        for r in out["registry"]:
            print(f"[08] {r['method_id']:3s} val PR-AUC={r['validation']['pr_auc']:.4f} thr={r['threshold']:.3f}")
        print("[08] selected:", out["selected"])
    if "09" in args.steps:
        out = run_evaluation(root, cfg)
        cols = ["method_id", "pr_auc", "roc_auc", "f1", "precision", "recall", "brier"]
        print("[09] test metrics\n", out["metrics"][[c for c in cols if c in out["metrics"]]].round(4).to_string(index=False))
        print(out["comparisons"].to_string(index=False))
    if "score" in args.steps:
        scores = run_scoring(root, cfg)
        print("[score]", len(scores), "scored samples;", int(scores.alert.sum()), "alerts")


if __name__ == "__main__":
    main()
