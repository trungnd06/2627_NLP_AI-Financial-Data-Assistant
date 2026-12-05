"""Step 07.2: contiguous sequential patterns, support and (industry-aware) emerging patterns.

Patterns are runs of 2–3 consecutive quarter tokens inside the 4-quarter window (gap = 1,
no skipped quarters). Because the windows are short, candidates are enumerated exhaustively,
which is exactly what a constrained miner (e.g. Seq2Pat with a gap constraint) returns; the
project-owned ``matches_pattern`` is the single definition used in mining, features, evaluation
and the demo.

support_D(p) = |{windows in D matching p at least once}| / |D| (repeat matches count once).
Emerging patterns (Dong & Li, 1999): GR(p) = support_risk(p) / support_normal(p).
Industry-aware: GR_g(p) uses risk and normal windows of industry g only.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math


def matches_pattern(sequence: list[str], pattern: tuple, max_gap: int = 1) -> bool:
    """True if ``pattern`` occurs as consecutive quarters (max_gap=1) in ``sequence``."""
    if max_gap != 1:
        raise NotImplementedError("MVP supports contiguous patterns only (max_gap=1).")
    n, m = len(sequence), len(pattern)
    return any(tuple(sequence[i:i + m]) == tuple(pattern) for i in range(n - m + 1))


def candidates(sequence: list[str], min_len=2, max_len=3) -> set:
    out = set()
    for m in range(min_len, max_len + 1):
        for i in range(len(sequence) - m + 1):
            out.add(tuple(sequence[i:i + m]))
    return out


@dataclass
class PatternStats:
    pattern: tuple
    group: str                 # "all" or an industry name
    count: int
    support: float
    companies: int
    count_risk: int = 0
    support_risk: float = 0.0
    companies_risk: int = 0
    count_normal: int = 0
    support_normal: float = 0.0
    growth_rate: float | None = None
    zero_normal_support: bool = False

    @property
    def log_gr(self) -> float:
        if self.zero_normal_support:
            return math.log(1 + self.support_risk * 100)   # bounded surrogate, documented
        return math.log(self.growth_rate) if self.growth_rate and self.growth_rate > 0 else 0.0

    def to_dict(self) -> dict:
        return {"pattern": list(self.pattern), "group": self.group, "count": self.count, "support": self.support,
                "companies": self.companies, "count_risk": self.count_risk, "support_risk": self.support_risk,
                "companies_risk": self.companies_risk, "count_normal": self.count_normal,
                "support_normal": self.support_normal, "growth_rate": self.growth_rate,
                "zero_normal_support": self.zero_normal_support, "log_gr": self.log_gr}


def pattern_table(sequences, tickers, labels, group="all", min_len=2, max_len=3) -> dict:
    """Exact counts for every candidate pattern of one group of windows."""
    count, comp, count_r, comp_r, count_n = Counter(), defaultdict(set), Counter(), defaultdict(set), Counter()
    n_risk = sum(1 for y in labels if y == 1)
    n_norm = sum(1 for y in labels if y == 0)
    for seq, ticker, y in zip(sequences, tickers, labels):
        for p in candidates(seq, min_len, max_len):
            count[p] += 1
            comp[p].add(ticker)
            if y == 1:
                count_r[p] += 1
                comp_r[p].add(ticker)
            elif y == 0:
                count_n[p] += 1
    n = len(sequences)
    stats = {}
    for p in count:
        s_r = count_r[p] / n_risk if n_risk else 0.0
        s_n = count_n[p] / n_norm if n_norm else 0.0
        zero = s_n == 0 and s_r > 0
        stats[p] = PatternStats(p, group, count[p], count[p] / n, len(comp[p]), count_r[p], s_r,
                                len(comp_r[p]), count_n[p], s_n,
                                None if (zero or not n_risk or not n_norm) else (s_r / s_n if s_n else None), zero)
    return stats


def frequent_patterns(stats: dict, min_windows: int, min_companies: int, max_patterns: int) -> list:
    keep = [s for s in stats.values() if s.count >= min_windows and s.companies >= min_companies]
    return sorted(keep, key=lambda s: (-s.support, s.pattern))[:max_patterns]


def emerging_patterns(stats: dict, min_windows: int, min_companies: int, min_gr: float, max_patterns: int) -> list:
    keep = []
    for s in stats.values():
        if s.count_risk < min_windows or s.companies_risk < min_companies:
            continue
        if s.zero_normal_support or (s.growth_rate is not None and s.growth_rate >= min_gr):
            keep.append(s)
    return sorted(keep, key=lambda s: (-s.log_gr, -s.support_risk, s.pattern))[:max_patterns]


def pattern_text(pattern) -> str:
    return " → ".join(pattern)
