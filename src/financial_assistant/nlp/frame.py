"""Structured meaning of a question: the contract between parsing, code generation and UI."""

from dataclasses import asdict, dataclass, field

ACTIONS = ("execute", "clarify", "no_data", "out_of_scope")
INTENTS = ("lookup", "compare", "rank", "filter", "count", "streak", "trend", "growth",
           "compare_periods", "industry_agg", "industry_rank", "vs_industry", "best_period", "company_count",
           "risk", "risk_explain", "none")


@dataclass
class Period:
    kind: str                      # quarter | year | range | latest | all
    year: int | None = None
    quarter: int | None = None
    end_year: int | None = None

    @property
    def label(self) -> str:
        if self.kind == "quarter":
            return f"quý {self.quarter}/{self.year}"
        if self.kind == "year":
            return f"năm {self.year}"
        if self.kind == "range":
            return f"giai đoạn {self.year}–{self.end_year}"
        if self.kind == "latest":
            return "kỳ gần nhất"
        return "toàn bộ các kỳ"

    @property
    def code(self) -> str | None:
        return f"{self.year}Q{self.quarter}" if self.kind == "quarter" else None


@dataclass
class Condition:
    metric: str
    op: str                        # < | > | <= | >=
    value: float
    other: str | None = None       # compare with another metric ("nợ phải trả lớn hơn vốn chủ") instead of value


@dataclass
class QueryFrame:
    question: str
    action: str = "execute"
    intent: str = "none"
    tickers: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    industry: tuple | None = None          # (field, value)
    period: Period | None = None
    periods: list = field(default_factory=list)  # for compare_periods
    k: int | None = None
    order: str = "desc"
    condition: Condition | None = None
    n_consecutive: int | None = None
    agg: str | None = None
    granularity: str = "quarter"           # trend: quarter (df) | year (dfy)
    message: str | None = None
    assumptions: list = field(default_factory=list)
    unknown_tickers: list = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.period is not None:
            data["period"]["label"] = self.period.label
        return data
