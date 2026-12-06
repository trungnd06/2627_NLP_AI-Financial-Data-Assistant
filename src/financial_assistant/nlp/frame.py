"""Structured meaning of a question: the contract between parsing, code generation and UI."""

from dataclasses import asdict, dataclass, field

ACTIONS = ("explain", "execute", "clarify", "no_data", "out_of_scope")
INTENTS = ("explain_metric", "lookup", "compare", "rank", "filter", "count", "streak", "trend", "growth",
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
    op: str                        # < | > | <= | >= | ==
    value: float
    other: str | None = None       # compare with another metric ("nợ phải trả lớn hơn vốn chủ") instead of value


@dataclass
class ConditionGroup:
    operator: str                  # and | or
    children: list                 # Condition | ConditionGroup


def condition_leaves(expression):
    if isinstance(expression, Condition):
        return [expression]
    if expression is None:
        return []
    return [leaf for child in expression.children for leaf in condition_leaves(child)]


def condition_text(expression, label=str):
    if isinstance(expression, Condition):
        rhs = label(expression.other) if expression.other else format(expression.value, "g")
        return f"{label(expression.metric)} {expression.op} {rhs}"
    connector = " VÀ " if expression.operator == "and" else " HOẶC "
    return "(" + connector.join(condition_text(c, label) for c in expression.children) + ")"


@dataclass
class QueryFrame:
    question: str
    action: str = "execute"
    intent: str = "none"
    tickers: list = field(default_factory=list)
    excluded_tickers: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    industry: tuple | None = None          # (field, value)
    period: Period | None = None
    periods: list = field(default_factory=list)  # for compare_periods
    k: int | None = None
    order: str = "desc"
    condition: Condition | None = None  # first leaf, retained for existing consumers
    condition_expression: Condition | ConditionGroup | None = None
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
