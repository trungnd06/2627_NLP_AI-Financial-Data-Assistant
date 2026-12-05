"""Post-hoc diagnostic for the risk ablation: pattern methods forced to keep at least one pattern.

Under the frozen protocol (configs/risk.yaml) the validation grid may select a configuration that keeps no
emerging pattern; this happened for C1 and B4, which then coincide with B1. This script answers the obvious
follow-up question — how would the industry-aware patterns have done if they had to be used? — without
changing the reported results:

* same train/validation/test splits, same grid, same selection rule (validation PR-AUC, then fewer features,
  then smaller C) and the same validation F1 threshold, restricted to candidates with >= 1 mined pattern;
* the test set is only scored, never used to choose anything;
* the output is written to a separate folder and labelled post-hoc in the report.

  python scripts/run_risk_sensitivity.py
"""

from pathlib import Path
import json
import sys

import pandas as pd
from sklearn.metrics import average_precision_score

from financial_assistant.evaluation.risk import bootstrap_ci, paired_delta, point_metrics
from financial_assistant.risk.models import RiskMethod, best_f1_threshold, candidate_params
from financial_assistant.risk.pipeline import load_method, load_risk_config, load_split
from financial_assistant.data.storage import utc_now
from financial_assistant.utils.paths import get_project_root, project_path

METHODS = ("B3", "C1", "B4")


def n_patterns(method: RiskMethod) -> int:
    return sum(len(v) for v in method.pattern_block.patterns.values()) if method.pattern_block else 0


def select_with_patterns(method_id, train, validation, config):
    yv = validation.y.astype(int).to_numpy()
    best, best_key = None, None
    for params in candidate_params(method_id, config):
        method = RiskMethod(method_id, config["history_features"], params)
        method.fit(train, tuple(config["model"]["clip_quantiles"]), config["mining"]["max_patterns"], config["seed"])
        if n_patterns(method) == 0:
            continue
        ap = float(average_precision_score(yv, method.score(validation)))
        key = (round(ap, 6), -len(method.feature_names), -params["model"]["C"])
        if best is None or key > best_key:
            best, best_key = method, key
    if best is None:
        return None
    best.threshold, f1 = best_f1_threshold(yv, best.score(validation))
    best.validation = {"pr_auc": best_key[0], "f1_at_threshold": f1}
    return best


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    config_path = project_path(root, "configs/risk.yaml")
    config = load_risk_config(config_path)
    train, validation, test = (load_split(root, config, s) for s in ("train", "validation", "test"))
    frame = test[["sample_id", "ticker", "y"]].copy()
    reference = load_method(root, config, "B1")
    frame["B1"] = reference.score(test)
    B, seed = config["bootstrap"]["resamples"], config["seed"]
    rows = []
    for method_id in METHODS:
        method = select_with_patterns(method_id, train, validation, config)
        if method is None:
            print(f"{method_id}: no candidate keeps a pattern")
            continue
        col = f"{method_id}_forced"
        frame[col] = method.score(test)
        pm = point_metrics(frame.y, frame[col], method.threshold)
        ci = bootstrap_ci(frame, col, method.threshold, resamples=B, seed=seed)
        delta = paired_delta(frame, col, "B1", resamples=B, seed=seed)
        rows.append({"method_id": method_id, "n_patterns": n_patterns(method),
                     "mining": json.dumps(method.params["mining"]), "model_C": method.params["model"]["C"],
                     "class_weight": method.params["model"]["class_weight"],
                     "val_pr_auc": method.validation["pr_auc"], "test_pr_auc": pm["pr_auc"],
                     "test_pr_auc_lo": ci["pr_auc"][0], "test_pr_auc_hi": ci["pr_auc"][1],
                     "test_roc_auc": pm["roc_auc"], "delta_vs_B1": delta["delta_pr_auc"],
                     "delta_lo": delta["ci_low"], "delta_hi": delta["ci_high"],
                     "p_delta_le_0": delta["p_delta_le_0"]})
        print(f"{method_id}: {n_patterns(method)} patterns, val {method.validation['pr_auc']:.3f}, "
              f"test {pm['pr_auc']:.3f} [{ci['pr_auc'][0]:.3f}, {ci['pr_auc'][1]:.3f}], "
              f"Δ vs B1 {delta['delta_pr_auc']:+.3f} [{delta['ci_low']:+.3f}, {delta['ci_high']:+.3f}]")
    out = project_path(root, f"evaluation/results/{config['risk_version']}/sensitivity")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "forced_patterns.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "risk_version": config["risk_version"], "created_at": utc_now(), "kind": "post_hoc_diagnostic",
        "rule": "frozen grid and selection rule restricted to candidates with >= 1 mined pattern",
        "test_used_for_selection": False, "test_samples": int(len(frame)), "positives": int(frame.y.sum()),
        "B1_test_pr_auc": float(average_precision_score(frame.y, frame.B1)),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out.relative_to(root)}")


if __name__ == "__main__":
    main()
