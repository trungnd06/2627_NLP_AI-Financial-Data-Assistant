"""Step 08: the comparison registry (P0, B0–B4, C1) behind one fit/score interface.

| ID | Features                                   | Encoder  | Patterns                     |
|----|--------------------------------------------|----------|------------------------------|
| P0 | persistence of the adverse state at t      | –        | –                            |
| B0 | latest quarter ratios (lag 0)              | –        | –                            |
| B1 | H = 4-quarter history                      | –        | –                            |
| B2 | H + frequent patterns                      | global   | frequent (pooled train)      |
| B3 | H + emerging patterns                      | global   | emerging (pooled train)      |
| C1 | H + emerging patterns                      | industry | emerging (pooled train)      |
| B4 | H + industry-specific emerging patterns    | industry | emerging mined per industry  |

B3→C1 isolates industry thresholds; C1→B4 isolates per-industry mining.
"""

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..mining.encode import StateEncoder
from ..mining.miner import emerging_patterns, frequent_patterns, matches_pattern, pattern_table, pattern_text

LAGS = 4
METHOD_SPECS = {
    "P0": {"kind": "persistence", "label": "Persistence (trạng thái quý gần nhất)"},
    "B0": {"kind": "model", "lags": 1, "patterns": None, "label": "LR – chỉ tiêu quý gần nhất"},
    "B1": {"kind": "model", "lags": 4, "patterns": None, "label": "LR – lịch sử 4 quý (H)"},
    "B2": {"kind": "model", "lags": 4, "patterns": "frequent", "encoder": "global", "label": "H + mẫu phổ biến"},
    "B3": {"kind": "model", "lags": 4, "patterns": "emerging_pooled", "encoder": "global", "label": "H + mẫu emerging chung"},
    "C1": {"kind": "model", "lags": 4, "patterns": "emerging_pooled", "encoder": "industry", "label": "H + ngưỡng theo ngành"},
    "B4": {"kind": "model", "lags": 4, "patterns": "emerging_industry", "encoder": "industry",
           "label": "H + emerging khai phá theo ngành"},
}


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, low=0.01, high=0.99):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.low, axis=0)
        self.hi_ = np.nanquantile(X, self.high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def history_columns(features: list[str], lags: int) -> list[str]:
    return [f"{f}_lag{lag}" for lag in range(lags) for f in features]


@dataclass
class PatternBlock:
    mode: str                               # frequent | emerging_pooled | emerging_industry
    encoder: StateEncoder
    params: dict
    patterns: dict = field(default_factory=dict)    # group -> list[PatternStats]

    def fit(self, train: pd.DataFrame, sequences: pd.Series, max_patterns: int):
        y = train.y.astype(int).tolist()
        if self.mode == "emerging_industry":
            for industry, idx in train.groupby("industry").groups.items():
                sub = train.loc[idx]
                stats = pattern_table(sequences.loc[idx].tolist(), sub.ticker.tolist(), sub.y.astype(int).tolist(),
                                      group=industry)
                found = emerging_patterns(stats, self.params["min_windows"], self.params["min_companies"],
                                          self.params["min_growth_rate"], max_patterns)
                if found:
                    self.patterns[industry] = found
        else:
            stats = pattern_table(sequences.tolist(), train.ticker.tolist(), y)
            if self.mode == "frequent":
                found = frequent_patterns(stats, self.params["min_windows"], self.params["min_companies"], max_patterns)
            else:
                found = emerging_patterns(stats, self.params["min_windows"], self.params["min_companies"],
                                          self.params["min_growth_rate"], max_patterns)
            self.patterns["all"] = found
        return self

    def feature_names(self) -> list[str]:
        names = []
        for group, plist in sorted(self.patterns.items()):
            prefix = "pat" if group == "all" else f"pat[{group}]"
            names += [f"{prefix}:{pattern_text(p.pattern)}" for p in plist]
        return names + ["pat_n_matched", "pat_max_log_gr"]

    def transform(self, samples: pd.DataFrame, sequences: pd.Series) -> pd.DataFrame:
        names = self.feature_names()
        out = np.zeros((len(samples), len(names)))
        col = {n: i for i, n in enumerate(names)}
        for r, (industry, seq) in enumerate(zip(samples.industry, sequences)):
            n_matched, max_gr = 0, 0.0
            groups = ["all"] if "all" in self.patterns else ([industry] if industry in self.patterns else [])
            for group in groups:
                prefix = "pat" if group == "all" else f"pat[{group}]"
                for p in self.patterns[group]:
                    if matches_pattern(seq, p.pattern):
                        out[r, col[f"{prefix}:{pattern_text(p.pattern)}"]] = 1.0
                        n_matched += 1
                        max_gr = max(max_gr, p.log_gr if self.mode != "frequent" else 0.0)
            out[r, col["pat_n_matched"]] = n_matched
            out[r, col["pat_max_log_gr"]] = max_gr
        return pd.DataFrame(out, columns=names, index=samples.index)

    def matched(self, industry: str, seq: list[str]) -> list[dict]:
        groups = ["all"] if "all" in self.patterns else ([industry] if industry in self.patterns else [])
        return [p.to_dict() for g in groups for p in self.patterns[g] if matches_pattern(seq, p.pattern)]


@dataclass
class RiskMethod:
    method_id: str
    history_features: list
    params: dict = field(default_factory=dict)
    pattern_block: PatternBlock | None = None
    pipeline: Pipeline | None = None
    feature_names: list = field(default_factory=list)
    threshold: float = 0.5
    validation: dict = field(default_factory=dict)

    @property
    def spec(self) -> dict:
        return METHOD_SPECS[self.method_id]

    def sequences(self, samples: pd.DataFrame) -> pd.Series | None:
        if self.pattern_block is None:
            return None
        return self.pattern_block.encoder.transform(samples)

    def design(self, samples: pd.DataFrame) -> pd.DataFrame:
        X = samples[history_columns(self.history_features, self.spec["lags"])].astype(float)
        if self.pattern_block is not None:
            X = pd.concat([X, self.pattern_block.transform(samples, self.sequences(samples))], axis=1)
        return X

    def fit(self, train: pd.DataFrame, clip=(0.01, 0.99), max_patterns=40, seed=0):
        if self.spec["kind"] == "persistence":
            return self
        if self.spec.get("patterns"):
            encoder = StateEncoder(self.spec["encoder"], **self.params["encoder"]).fit(train)
            block = PatternBlock(self.spec["patterns"], encoder, self.params["mining"])
            self.pattern_block = block.fit(train, encoder.transform(train), max_patterns)
        X = self.design(train)
        self.feature_names = list(X.columns)
        self.pipeline = Pipeline([
            ("clip", QuantileClipper(*clip)), ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=self.params["model"]["C"], class_weight=self.params["model"]["class_weight"],
                                      max_iter=5000, random_state=seed)),
        ])
        self.pipeline.fit(X.to_numpy(), train.y.astype(int).to_numpy())
        return self

    def score(self, samples: pd.DataFrame) -> np.ndarray:
        if self.spec["kind"] == "persistence":
            return ((samples.is_loss_lag0 == 1) & (samples.negative_cfo_lag0 == 1)).astype(float).to_numpy()
        return self.pipeline.predict_proba(self.design(samples).to_numpy())[:, 1]

    def contributions(self, samples: pd.DataFrame, top: int = 6) -> list[list[dict]]:
        """Per-sample linear contributions (coef × standardized value), largest first."""
        if self.spec["kind"] == "persistence":
            return [[{"feature": "Quý gần nhất: LNST âm và CFO âm", "contribution": float(s)}]
                    for s in self.score(samples)]
        X = self.design(samples).to_numpy()
        steps = self.pipeline.named_steps
        Z = steps["scale"].transform(steps["impute"].transform(steps["clip"].transform(X)))
        coef = steps["lr"].coef_[0]
        result = []
        for row in Z * coef:
            order = np.argsort(-np.abs(row))[:top]
            result.append([{"feature": self.feature_names[i], "contribution": float(row[i])} for i in order])
        return result


def best_f1_threshold(y, scores) -> tuple[float, float]:
    best = (0.5, -1.0)
    for t in np.unique(scores):
        f1 = f1_score(y, scores >= t, zero_division=0)
        if f1 > best[1] + 1e-12 or (abs(f1 - best[1]) <= 1e-12 and t > best[0]):
            best = (float(t), float(f1))
    return best


def candidate_params(method_id: str, config: dict) -> list[dict]:
    spec = METHOD_SPECS[method_id]
    if spec["kind"] == "persistence":
        return [{}]
    enc = {"q_high": config["encoder"]["q_high"], "q_low": config["encoder"]["q_low"],
           "min_industry_companies": config["encoder"]["min_industry_companies"]}
    models = [{"C": c, "class_weight": w} for c, w in itertools.product(config["model"]["grid"]["C"],
                                                                         config["model"]["grid"]["class_weight"])]
    if not spec.get("patterns"):
        return [{"model": m} for m in models]
    g = config["mining"]["grid"]
    minings = [{"min_windows": a, "min_companies": b, "min_growth_rate": c}
               for a, b, c in itertools.product(g["min_windows"], g["min_companies"], g["min_growth_rate"])]
    if spec["patterns"] == "frequent":   # GR is not used by frequent mining; deduplicate the grid
        minings = [dict(t) for t in {tuple(sorted({**m, "min_growth_rate": None}.items())) for m in minings}]
    return [{"model": m, "mining": mi, "encoder": enc} for m in models for mi in sorted(minings, key=str)]


def select_method(method_id: str, train: pd.DataFrame, validation: pd.DataFrame, config: dict) -> tuple[RiskMethod, list]:
    """Fit every candidate on train, pick by validation PR-AUC, set the F1 threshold on validation."""
    trials, best, best_key = [], None, None
    yv = validation.y.astype(int).to_numpy()
    for params in candidate_params(method_id, config):
        method = RiskMethod(method_id, config["history_features"], params)
        method.fit(train, tuple(config["model"]["clip_quantiles"]), config["mining"]["max_patterns"], config["seed"])
        scores = method.score(validation)
        ap = float(average_precision_score(yv, scores)) if yv.sum() else math.nan
        n_features = len(method.feature_names)
        trials.append({"method_id": method_id, **{f"model_{k}": v for k, v in params.get("model", {}).items()},
                       **{f"mining_{k}": v for k, v in params.get("mining", {}).items()},
                       "n_features": n_features, "val_pr_auc": ap,
                       "n_patterns": (sum(len(v) for v in method.pattern_block.patterns.values())
                                      if method.pattern_block else 0)})
        key = (round(ap, 6), -n_features, -(params.get("model", {}).get("C") or 0))
        if best is None or key > best_key:
            best, best_key = method, key
    scores = best.score(validation)
    best.threshold, f1 = best_f1_threshold(yv, scores) if method_id != "P0" else (0.5, f1_score(yv, scores >= 0.5))
    best.validation = {"pr_auc": float(average_precision_score(yv, scores)), "f1_at_threshold": float(f1),
                       "threshold": best.threshold, "n": int(len(yv)), "positives": int(yv.sum())}
    return best, trials
