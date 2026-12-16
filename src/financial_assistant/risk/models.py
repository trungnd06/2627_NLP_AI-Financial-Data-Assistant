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

Risk v3 (configs with ``encoder.type: itemset``) adds B1X = H over all ``sequence_quarters`` lags plus the
raw signal columns: the same raw information the patterns see, in linear form. Any gain of the
pattern methods over B1X is therefore not explained by "more history" alone. In v3 the pattern
methods encode quarters as itemset tokens with missing values, B4 mines an industry only when it has
enough risk windows and otherwise backs off to its ICB level-1 sector, then to the pooled market.
"""

from dataclasses import dataclass, field
import itertools
import warnings
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..mining.encode import ItemsetEncoder, StateEncoder
from ..mining.miner import (emerging_patterns, frequent_patterns, itemset_candidates, matches_itemset_pattern,
                            matches_pattern, pattern_table, pattern_text, prune_redundant)

LAGS = 4
METHOD_SPECS = {
    "P0": {"kind": "persistence", "label": "Persistence (trạng thái quý gần nhất)"},
    "B0": {"kind": "model", "lags": 1, "patterns": None, "label": "LR – chỉ tiêu quý gần nhất"},
    "B1": {"kind": "model", "lags": 4, "patterns": None, "label": "LR – lịch sử 4 quý (H)"},
    "B1X": {"kind": "model", "lags": "sequence", "patterns": None, "raw_signals": True,
            "label": "LR – H mở rộng (đủ số quý và tín hiệu thô của chuỗi mẫu)"},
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
        with warnings.catch_warnings():          # an all-missing train column has no quantile: do not clip it
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo_ = np.nan_to_num(np.nanquantile(X, self.low, axis=0), nan=-np.inf)
            self.hi_ = np.nan_to_num(np.nanquantile(X, self.high, axis=0), nan=np.inf)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def history_columns(features: list[str], lags: int) -> list[str]:
    return [f"{f}_lag{lag}" for lag in range(lags) for f in features]


@dataclass
class PatternBlock:
    mode: str                               # frequent | emerging_pooled | emerging_industry
    encoder: StateEncoder | ItemsetEncoder
    params: dict
    patterns: dict = field(default_factory=dict)    # group -> list[PatternStats]
    group_map: dict | None = None                   # v3 B4: industry -> mined group (industry/sector/all)

    # ---- helpers shared by the legacy 3-bit and the v3 itemset encoders
    @property
    def itemset(self) -> bool:
        return getattr(self.encoder, "kind", None) == "itemset"

    def _matches(self, seq, pattern) -> bool:
        if self.itemset:
            return matches_itemset_pattern(seq, pattern, self.params.get("max_gap", 1))
        return matches_pattern(seq, pattern)

    def _table(self, seqs, tickers, ys, group, cache=None):
        key = (group, len(seqs))
        if cache is not None and key in cache:
            return cache[key]
        if self.itemset:
            p = self.params
            fn = lambda seq: itemset_candidates(seq, p.get("min_length", 2), p.get("max_length", 3),
                                                p.get("max_gap", 1), p.get("max_element_size", 2))
            stats = pattern_table(seqs, tickers, ys, group=group, candidate_fn=fn,
                                  smoothing_alpha=p.get("smoothing_alpha"))
        else:
            stats = pattern_table(seqs, tickers, ys, group=group)
        if cache is not None:
            cache[key] = stats
        return stats

    def _emerging(self, stats, max_patterns, seqs=None, group="all", cache=None):
        p = self.params
        overlap = p.get("max_overlap")
        found = emerging_patterns(stats, p["min_windows"], p["min_companies"], p["min_growth_rate"],
                                  max_patterns if overlap is None or seqs is None else 10 ** 9,
                                  p.get("max_p_value"), p.get("rank_by", "growth_rate"))
        if overlap is None or seqs is None:
            return found
        cache = {} if cache is None else cache

        def coverage(pattern):
            key = ("coverage", group, len(seqs), pattern)
            if key not in cache:
                cache[key] = frozenset(i for i, seq in enumerate(seqs) if self._matches(seq, pattern))
            return cache[key]
        return prune_redundant(found, coverage, float(overlap), max_patterns)

    def _groups_for(self, industry: str) -> list[str]:
        mapping = getattr(self, "group_map", None)
        if mapping is not None:
            group = mapping.get(industry, "all")
            return [group] if group in self.patterns else []
        return ["all"] if "all" in self.patterns else ([industry] if industry in self.patterns else [])

    @staticmethod
    def _prefix(group: str) -> str:
        return "pat" if group == "all" else f"pat[{group}]"

    def fit(self, train: pd.DataFrame, sequences: pd.Series, max_patterns: int, cache: dict | None = None):
        y = train.y.astype(int).tolist()
        if self.mode == "emerging_industry" and self.params.get("min_group_positives") is not None:
            # v3: hierarchical back-off industry -> ICB level-1 sector -> pooled market.
            need = int(self.params["min_group_positives"])
            pos_ind = train.groupby("industry").y.sum()
            pos_sec = train.groupby("sector_l1").y.sum()
            sector_of = train.groupby("industry").sector_l1.first()
            self.group_map = {}
            for industry in sorted(train.industry.unique()):
                sector = sector_of[industry]
                if pos_ind.get(industry, 0) >= need:
                    self.group_map[industry] = f"industry:{industry}"
                elif pos_sec.get(sector, 0) >= need:
                    self.group_map[industry] = f"sector:{sector}"
                else:
                    self.group_map[industry] = "all"
            for group in sorted(set(self.group_map.values())):
                if group == "all":
                    idx = train.index
                else:
                    level, name = group.split(":", 1)
                    idx = train.index[train["industry" if level == "industry" else "sector_l1"].eq(name)]
                sub = train.loc[idx]
                seqs = sequences.loc[idx].tolist()
                stats = self._table(seqs, sub.ticker.tolist(), sub.y.astype(int).tolist(), group, cache)
                found = self._emerging(stats, max_patterns, seqs, group, cache)
                if found:
                    self.patterns[group] = found
        elif self.mode == "emerging_industry":
            for industry, idx in train.groupby("industry").groups.items():
                sub = train.loc[idx]
                stats = self._table(sequences.loc[idx].tolist(), sub.ticker.tolist(), sub.y.astype(int).tolist(),
                                    industry, cache)
                found = self._emerging(stats, max_patterns)
                if found:
                    self.patterns[industry] = found
        else:
            seqs = sequences.tolist()
            stats = self._table(seqs, train.ticker.tolist(), y, "all", cache)
            if self.mode == "frequent":
                found = frequent_patterns(stats, self.params["min_windows"], self.params["min_companies"], max_patterns)
            else:
                found = self._emerging(stats, max_patterns, seqs if self.itemset else None, "all", cache)
            self.patterns["all"] = found
        return self

    def feature_names(self) -> list[str]:
        names = []
        for group, plist in sorted(self.patterns.items()):
            names += [f"{self._prefix(group)}:{pattern_text(p.pattern)}" for p in plist]
        return names + ["pat_n_matched", "pat_max_log_gr"]

    def transform(self, samples: pd.DataFrame, sequences: pd.Series) -> pd.DataFrame:
        names = self.feature_names()
        out = np.zeros((len(samples), len(names)))
        col = {n: i for i, n in enumerate(names)}
        for r, (industry, seq) in enumerate(zip(samples.industry, sequences)):
            n_matched, max_gr = 0, 0.0
            for group in self._groups_for(industry):
                for p in self.patterns[group]:
                    if self._matches(seq, p.pattern):
                        out[r, col[f"{self._prefix(group)}:{pattern_text(p.pattern)}"]] = 1.0
                        n_matched += 1
                        max_gr = max(max_gr, p.log_gr if self.mode != "frequent" else 0.0)
            out[r, col["pat_n_matched"]] = n_matched
            out[r, col["pat_max_log_gr"]] = max_gr
        return pd.DataFrame(out, columns=names, index=samples.index)

    def matched(self, industry: str, seq: list[str]) -> list[dict]:
        return [p.to_dict() for g in self._groups_for(industry) for p in self.patterns[g] if self._matches(seq, p.pattern)]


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
    sequence_quarters: int = 4               # v3: lags available for B1X and the pattern sequence
    signal_columns: list = field(default_factory=list)

    @property
    def spec(self) -> dict:
        return METHOD_SPECS[self.method_id]

    def _lags(self) -> int:
        lags = self.spec["lags"]
        return int(getattr(self, "sequence_quarters", 4)) if lags == "sequence" else int(lags)

    def _columns(self) -> list[str]:
        features = list(self.history_features)
        if self.spec.get("raw_signals"):
            features = list(dict.fromkeys(features + list(getattr(self, "signal_columns", []) or [])))
        return history_columns(features, self._lags())

    def sequences(self, samples: pd.DataFrame) -> pd.Series | None:
        if self.pattern_block is None:
            return None
        return self.pattern_block.encoder.transform(samples)

    def design(self, samples: pd.DataFrame) -> pd.DataFrame:
        cols = self._columns()
        X = samples.reindex(columns=cols).astype(float)
        if self.pattern_block is not None:
            X = pd.concat([X, self.pattern_block.transform(samples, self.sequences(samples))], axis=1)
        return X

    def _make_encoder(self):
        enc = self.params["encoder"]
        if enc.get("type") == "itemset":
            return ItemsetEncoder(self.spec["encoder"], enc["signals"], enc["sequence_quarters"], enc["q_high"],
                                  enc["q_low"], enc["min_group_companies"])
        return StateEncoder(self.spec["encoder"], **{k: enc[k] for k in ("q_high", "q_low", "min_industry_companies")})

    def fit(self, train: pd.DataFrame, clip=(0.01, 0.99), max_patterns=40, seed=0, shared: dict | None = None):
        if self.spec["kind"] == "persistence":
            return self
        if self.spec.get("patterns"):
            shared = {} if shared is None else shared
            if "encoder" not in shared:
                encoder = self._make_encoder().fit(train)
                shared.update(encoder=encoder, sequences=encoder.transform(train), stats={})
            block = PatternBlock(self.spec["patterns"], shared["encoder"], self.params["mining"])
            k = int(self.params["mining"].get("max_patterns", max_patterns))
            self.pattern_block = block.fit(train, shared["sequences"], k, cache=shared["stats"])
        X = self.design(train)
        self.feature_names = list(X.columns)
        indicators = bool(self.params["model"].get("missing_indicators", False))
        self.pipeline = Pipeline([
            ("clip", QuantileClipper(*clip)),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=indicators)),
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=self.params["model"]["C"], class_weight=self.params["model"]["class_weight"],
                                      max_iter=5000, random_state=seed)),
        ])
        with np.errstate(all="ignore"):
            self.pipeline.fit(X.to_numpy(), train.y.astype(int).to_numpy())
        return self

    def score(self, samples: pd.DataFrame) -> np.ndarray:
        if self.spec["kind"] == "persistence":
            rule = self.params.get("persistence") or ["is_loss_lag0", "negative_cfo_lag0"]
            hit = np.ones(len(samples), dtype=bool)
            for col in rule:
                hit &= samples[col].eq(1).to_numpy()
            return hit.astype(float)
        with np.errstate(all="ignore"):
            return self.pipeline.predict_proba(self.design(samples).to_numpy())[:, 1]

    def model_feature_names(self) -> list[str]:
        """Names of the columns the logistic regression sees (missing indicators included)."""
        names = list(self.feature_names)
        indicator = getattr(self.pipeline.named_steps["impute"], "indicator_", None)
        if indicator is not None:
            names += [f"missing:{self.feature_names[i]}" for i in indicator.features_]
        return names

    def contributions(self, samples: pd.DataFrame, top: int = 6) -> list[list[dict]]:
        """Per-sample linear contributions (coef × standardized value), largest first."""
        if self.spec["kind"] == "persistence":
            return [[{"feature": "Quy tắc persistence: " + ", ".join(self.params.get("persistence") or
                                                                       ["is_loss_lag0", "negative_cfo_lag0"]),
                      "contribution": float(s)}] for s in self.score(samples)]
        X = self.design(samples).to_numpy()
        steps = self.pipeline.named_steps
        with np.errstate(all="ignore"):
            Z = steps["scale"].transform(steps["impute"].transform(steps["clip"].transform(X)))
        coef = steps["lr"].coef_[0]
        names = self.model_feature_names()
        n_raw = X.shape[1]
        with np.errstate(all="ignore"):
            imputed = steps["impute"].transform(steps["clip"].transform(X))
        result = []
        for r, row in enumerate(Z * coef):
            order = np.argsort(-np.abs(row))[:top]
            items = []
            for i in order:
                # value = the sample's own input (None if missing); indicators: 1 = missing, 0 = present
                raw = X[r, i] if i < n_raw else imputed[r, i]
                items.append({"feature": names[i], "contribution": float(row[i]),
                              "value": None if np.isnan(raw) else float(raw)})
            result.append(items)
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
        return [{"persistence": config["persistence"]}] if config.get("persistence") else [{}]
    e = config["encoder"]
    if e.get("type") == "itemset":
        enc = {"type": "itemset", "signals": e["signals"], "q_high": e["q_high"], "q_low": e["q_low"],
               "min_group_companies": e["min_group_companies"],
               "sequence_quarters": int(config.get("sequence_quarters", config["window_quarters"]))}
    else:
        enc = {"q_high": e["q_high"], "q_low": e["q_low"], "min_industry_companies": e["min_industry_companies"]}
    extra = {"missing_indicators": True} if config["model"].get("missing_indicators") else {}
    models = [{"C": c, "class_weight": w, **extra}
              for c, w in itertools.product(config["model"]["grid"]["C"], config["model"]["grid"]["class_weight"])]
    if not spec.get("patterns"):
        return [{"model": m} for m in models]
    g = config["mining"]["grid"]
    fixed = {k: config["mining"][k] for k in ("min_length", "max_length", "max_gap", "max_element_size",
                                              "smoothing_alpha", "max_p_value", "rank_by", "max_overlap")
             if k in config["mining"]}
    if spec["patterns"] == "emerging_industry" and "min_group_positives" in config["mining"]:
        fixed["min_group_positives"] = config["mining"]["min_group_positives"]
    if e.get("type") != "itemset":
        fixed = {}
    minings = [{"min_windows": a, "min_companies": b, "min_growth_rate": c, **fixed}
               for a, b, c in itertools.product(g["min_windows"], g["min_companies"], g["min_growth_rate"])]
    if "max_patterns" in g:      # v3: the number of kept patterns is tuned on validation like the other knobs
        minings = [{**m, "max_patterns": k} for m in minings for k in g["max_patterns"]]
    if spec["patterns"] == "frequent":   # GR is not used by frequent mining; deduplicate the grid
        minings = [dict(t) for t in {tuple(sorted({**m, "min_growth_rate": None}.items())) for m in minings}]
    return [{"model": m, "mining": mi, "encoder": enc} for m in models for mi in sorted(minings, key=str)]


def select_method(method_id: str, train: pd.DataFrame, validation: pd.DataFrame, config: dict) -> tuple[RiskMethod, list]:
    """Fit every candidate on train, pick by validation PR-AUC, set the F1 threshold on validation."""
    trials, best, best_key = [], None, None
    yv = validation.y.astype(int).to_numpy()
    shared = {}            # encoder, train sequences and candidate counts do not depend on the grid
    signal_columns = [s["column"] for s in config["encoder"].get("signals", [])]
    seq_q = int(config.get("sequence_quarters", config["window_quarters"]))
    for params in candidate_params(method_id, config):
        method = RiskMethod(method_id, config["history_features"], params, sequence_quarters=seq_q,
                            signal_columns=signal_columns)
        method.fit(train, tuple(config["model"]["clip_quantiles"]), config["mining"]["max_patterns"], config["seed"],
                   shared=shared)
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
