"""How much of each pattern feature is already in the numeric history H?

For every pattern feature of a trained pattern method, fit a logistic regression that predicts the
pattern indicator from H (the B1 features) on train windows and score it on validation windows.
ROC-AUC near 1 means the pattern is (almost) a function of H, so it cannot add information to a
linear model on H; lower values mean the pattern carries information H does not have.

  python scripts/analyze_pattern_redundancy.py --config configs/risk.yaml      # v2
  python scripts/analyze_pattern_redundancy.py --config configs/risk_v3.yaml   # v3
"""

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from financial_assistant.risk.models import history_columns
from financial_assistant.risk.pipeline import _dirs, load_method, load_risk_config, load_split
from financial_assistant.utils.paths import get_project_root, project_path


def redundancy(root, config, method_ids) -> pd.DataFrame:
    train, validation = load_split(root, config, "train"), load_split(root, config, "validation")
    h_cols = history_columns(config["history_features"], 4)
    rows = []
    for mid in method_ids:
        method = load_method(root, config, mid)
        if method.pattern_block is None:
            continue
        Xtr_p = method.pattern_block.transform(train, method.sequences(train))
        Xva_p = method.pattern_block.transform(validation, method.sequences(validation))
        for name in Xtr_p.columns:
            if not name.startswith("pat"):
                continue
            if name in ("pat_n_matched", "pat_max_log_gr"):
                continue
            ytr, yva = Xtr_p[name].to_numpy(), Xva_p[name].to_numpy()
            if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                                  StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train[h_cols].to_numpy(dtype=float), ytr)
                p = model.predict_proba(validation[h_cols].to_numpy(dtype=float))[:, 1]
            rows.append({"method_id": mid, "feature": name, "train_rate": float(ytr.mean()),
                         "validation_rate": float(yva.mean()), "auc_from_H": float(roc_auc_score(yva, p))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/risk.yaml")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    config = load_risk_config(project_path(root, args.config))
    methods = [m for m in config["methods"] if m in ("B2", "B3", "C1", "B4")]
    table = redundancy(root, config, methods)
    out = _dirs(root, config)["results"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "pattern_redundancy.csv", index=False, encoding="utf-8-sig")
    summary = (table.groupby("method_id").auc_from_H
               .agg(patterns="size", median="median", share_ge_095=lambda s: float((s >= 0.95).mean()))
               .reset_index())
    (out / "pattern_redundancy_summary.json").write_text(
        json.dumps({"risk_version": config["risk_version"], "summary": summary.to_dict("records"),
                    "note": "ROC-AUC on validation of predicting each pattern indicator from H (B1 features)."},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(config["risk_version"])
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
