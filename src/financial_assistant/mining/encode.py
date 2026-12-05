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


def token_meaning(token: str) -> str:
    parts = []
    if token[0] == "1":
        parts.append("CFO âm")
    if token[1] == "1":
        parts.append("nợ cao")
    if token[2] == "1":
        parts.append("biên LN thấp")
    return ", ".join(parts) if parts else "bình thường"


def dumps(encoder: StateEncoder) -> str:
    return json.dumps(encoder.to_dict(), ensure_ascii=False, indent=2)
