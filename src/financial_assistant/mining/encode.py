"""Step 07.1: encode each quarter as a 3-bit state token "abc".

a = CFO < 0; b = debt/assets > q_high threshold; c = net margin < q_low threshold.
Thresholds are fitted on *train* only, after de-duplicating overlapping windows so that a
company-quarter is counted once. Values exactly at a threshold do not switch a bit on.
Missing signals never become "0" – such windows are rejected before encoding.
"""

from dataclasses import dataclass, field
import json

import pandas as pd

LAGS = 4


class IncompleteSignalsError(ValueError):
    """A window with missing signals reached the encoder (data contract violation)."""


@dataclass
class StateEncoder:
    mode: str                               # global | industry
    q_high: float = 0.75
    q_low: float = 0.25
    min_industry_companies: int = 12
    global_thresholds: dict = field(default_factory=dict)
    industry_thresholds: dict = field(default_factory=dict)   # industry -> thresholds
    fallback_industries: list = field(default_factory=list)

    @staticmethod
    def _quarters(samples: pd.DataFrame) -> pd.DataFrame:
        """Unique company-quarters behind the windows (one row per ticker × period index)."""
        parts = []
        for lag in range(LAGS):
            parts.append(pd.DataFrame({
                "ticker": samples.ticker, "industry": samples.industry,
                "period_index": samples.window_end_index - lag,
                "debt_to_assets": samples[f"debt_to_assets_lag{lag}"],
                "net_margin": samples[f"net_margin_lag{lag}"]}))
        return pd.concat(parts).drop_duplicates(["ticker", "period_index"])

    def fit(self, train: pd.DataFrame) -> "StateEncoder":
        q = self._quarters(train)
        self.global_thresholds = {"debt_high": float(q.debt_to_assets.quantile(self.q_high)),
                                  "margin_low": float(q.net_margin.quantile(self.q_low)),
                                  "n_quarters": int(len(q)), "n_companies": int(q.ticker.nunique())}
        if self.mode == "industry":
            for industry, g in q.groupby("industry"):
                if g.ticker.nunique() < self.min_industry_companies:
                    self.fallback_industries.append(industry)
                    continue
                self.industry_thresholds[industry] = {
                    "debt_high": float(g.debt_to_assets.quantile(self.q_high)),
                    "margin_low": float(g.net_margin.quantile(self.q_low)),
                    "n_quarters": int(len(g)), "n_companies": int(g.ticker.nunique())}
        return self

    def thresholds_for(self, industry: str) -> dict:
        return self.industry_thresholds.get(industry, self.global_thresholds) if self.mode == "industry" \
            else self.global_thresholds

    def encode_row(self, row) -> list[str]:
        th = self.thresholds_for(row["industry"])
        tokens = []
        for lag in reversed(range(LAGS)):   # chronological order: t-3 ... t
            cfo, debt, margin = row[f"cfo_lag{lag}"], row[f"debt_to_assets_lag{lag}"], row[f"net_margin_lag{lag}"]
            if any(pd.isna(v) for v in (cfo, debt, margin)):
                raise IncompleteSignalsError(f"Missing signal in sample {row.get('sample_id')}")
            tokens.append(f"{int(cfo < 0)}{int(debt > th['debt_high'])}{int(margin < th['margin_low'])}")
        return tokens

    def transform(self, samples: pd.DataFrame) -> pd.Series:
        return pd.Series([self.encode_row(r) for r in samples.to_dict("records")], index=samples.index)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "q_high": self.q_high, "q_low": self.q_low,
                "min_industry_companies": self.min_industry_companies,
                "global_thresholds": self.global_thresholds, "industry_thresholds": self.industry_thresholds,
                "fallback_industries": self.fallback_industries,
                "bits": ["CFO < 0", "Nợ/Tài sản > ngưỡng cao", "Biên LN ròng < ngưỡng thấp"]}

    @classmethod
    def from_dict(cls, data: dict) -> "StateEncoder":
        return cls(**{k: data[k] for k in ("mode", "q_high", "q_low", "min_industry_companies",
                                            "global_thresholds", "industry_thresholds", "fallback_industries")})


LEGACY_BITS = [{"id": "C", "name": "CFO âm"}, {"id": "N", "name": "nợ cao"}, {"id": "B", "name": "biên LN thấp"}]


def token_meaning(token: str, bits: list | None = None) -> str:
    """Readable meaning of a quarter token ('0'/'1'/'x' per signal) or a pattern element ('1'/'.')."""
    bits = bits or LEGACY_BITS
    on = [b["name"] for c, b in zip(token, bits) if c == "1"]
    missing = [b["name"] for c, b in zip(token, bits) if c == "x"]
    text = ", ".join(on) if on else ("bình thường" if not missing else "không có tín hiệu bật")
    if missing and len(missing) == len(bits):
        return "thiếu dữ liệu quý"
    if missing:
        text += f" (thiếu: {', '.join(missing)})"
    return text


def element_text(element: str, bits: list | None = None) -> str:
    bits = bits or LEGACY_BITS
    on = [b["name"] for c, b in zip(element, bits) if c == "1"]
    return " + ".join(on) if on else "bất kỳ"


def dumps(encoder: StateEncoder) -> str:
    return json.dumps(encoder.to_dict(), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- v3: itemset states with missing values
class ItemsetEncoder:
    """Encode each quarter of an ``n``-quarter sequence as one character per signal: 1 / 0 / x (missing).

    Signals come from the risk config, e.g. ``{id: L, name: "Lỗ quý", column: net_income, rule: "< 0"}``
    or ``{..., column: debt_to_assets, rule: "> q_high"}``. Quantile thresholds are fitted on train
    company-quarters (deduplicated across overlapping windows). In ``industry`` mode a threshold comes
    from the company's ICB level-2 industry if it has at least ``min_group_companies`` train companies,
    else from its ICB level-1 sector, else from the whole market (hierarchical back-off).
    """

    kind = "itemset"

    def __init__(self, mode: str, signals: list, sequence_quarters: int, q_high=0.75, q_low=0.25,
                 min_group_companies: int = 12):
        self.mode, self.signals, self.sequence_quarters = mode, list(signals), int(sequence_quarters)
        self.q_high, self.q_low, self.min_group_companies = q_high, q_low, min_group_companies
        self.thresholds: dict = {}            # "global" | "industry:<name>" | "sector:<name>" -> {column: value}
        self.group_sizes: dict = {}

    @property
    def bits(self) -> list:
        return [{"id": s["id"], "name": s["name"]} for s in self.signals]

    def _quantile_signals(self):
        return [s for s in self.signals if "q_" in s["rule"]]

    def _quarters(self, samples: pd.DataFrame) -> pd.DataFrame:
        cols = sorted({s["column"] for s in self._quantile_signals()})
        parts = []
        for lag in range(self.sequence_quarters):
            part = {"ticker": samples.ticker, "industry": samples.industry, "sector_l1": samples.sector_l1,
                    "period_index": samples.window_end_index - lag}
            for c in cols:
                part[c] = samples.get(f"{c}_lag{lag}", pd.Series(float("nan"), index=samples.index))
            parts.append(pd.DataFrame(part))
        return pd.concat(parts).drop_duplicates(["ticker", "period_index"])

    def _fit_group(self, q: pd.DataFrame) -> dict:
        out = {}
        for s in self._quantile_signals():
            level = self.q_high if s["rule"].endswith("q_high") else self.q_low
            values = q[s["column"]].dropna()
            out[s["column"] + ("|high" if s["rule"].endswith("q_high") else "|low")] = (
                float(values.quantile(level)) if len(values) else float("nan"))
        return out

    def fit(self, train: pd.DataFrame) -> "ItemsetEncoder":
        q = self._quarters(train)
        self.thresholds = {"global": self._fit_group(q)}
        self.group_sizes = {"global": int(q.ticker.nunique())}
        if self.mode == "industry":
            for level in ("industry", "sector_l1"):
                prefix = "industry" if level == "industry" else "sector"
                for name, g in q.groupby(level):
                    n = int(g.ticker.nunique())
                    self.group_sizes[f"{prefix}:{name}"] = n
                    if n >= self.min_group_companies:
                        self.thresholds[f"{prefix}:{name}"] = self._fit_group(g)
        return self

    def threshold_group(self, industry: str, sector: str | None) -> str:
        if self.mode == "industry":
            if f"industry:{industry}" in self.thresholds:
                return f"industry:{industry}"
            if sector is not None and f"sector:{sector}" in self.thresholds:
                return f"sector:{sector}"
        return "global"

    def _bit(self, signal: dict, value, th: dict) -> str:
        if value is None or pd.isna(value):
            return "x"
        rule = signal["rule"].replace(" ", "")
        if rule.startswith("<") and "q_" not in rule:
            return "1" if value < float(rule[1:]) else "0"
        if rule.startswith(">") and "q_" not in rule:
            return "1" if value > float(rule[1:]) else "0"
        key = signal["column"] + ("|high" if rule.endswith("q_high") else "|low")
        limit = th.get(key)
        if limit is None or pd.isna(limit):
            return "x"
        return "1" if (value > limit if rule.startswith(">") else value < limit) else "0"

    def encode_row(self, row) -> list[str]:
        th = self.thresholds[self.threshold_group(row["industry"], row.get("sector_l1"))]
        tokens = []
        for lag in reversed(range(self.sequence_quarters)):   # chronological: t-(n-1) ... t
            tokens.append("".join(self._bit(s, row.get(f"{s['column']}_lag{lag}"), th) for s in self.signals))
        return tokens

    def transform(self, samples: pd.DataFrame) -> pd.Series:
        return pd.Series([self.encode_row(r) for r in samples.to_dict("records")], index=samples.index)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mode": self.mode, "signals": self.signals,
                "sequence_quarters": self.sequence_quarters, "q_high": self.q_high, "q_low": self.q_low,
                "min_group_companies": self.min_group_companies, "thresholds": self.thresholds,
                "group_sizes": self.group_sizes, "bits": [f"{b['id']} = {b['name']}" for b in self.bits]}

    @classmethod
    def from_dict(cls, data: dict) -> "ItemsetEncoder":
        enc = cls(data["mode"], data["signals"], data["sequence_quarters"], data["q_high"], data["q_low"],
                  data["min_group_companies"])
        enc.thresholds, enc.group_sizes = data["thresholds"], data.get("group_sizes", {})
        return enc


def encoder_bits(encoder) -> list:
    """Signal names behind an encoder's tokens (legacy 3-bit encoders included)."""
    return encoder.bits if getattr(encoder, "kind", None) == "itemset" else LEGACY_BITS


def encoder_from_dict(data: dict):
    return ItemsetEncoder.from_dict(data) if data.get("kind") == "itemset" else StateEncoder.from_dict(data)
