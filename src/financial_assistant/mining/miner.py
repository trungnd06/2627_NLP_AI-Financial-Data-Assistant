"""Step 07.2: contiguous sequential patterns, support and (industry-aware) emerging patterns.

Patterns are runs of 2–3 consecutive quarter tokens inside the 4-quarter window (gap = 1,
no skipped quarters). Because the windows are short, candidates are enumerated exhaustively,
which is exactly what a constrained miner (e.g. Seq2Pat with a gap constraint) returns; the
project-owned ``matches_pattern`` is the single definition used in mining, features, evaluation
and the demo.

support_D(p) = |{windows in D matching p at least once}| / |D| (repeat matches count once).
Emerging patterns (Dong & Li, 1999): GR(p) = support_risk(p) / support_normal(p).
Industry-aware: GR_g(p) uses risk and normal windows of industry g only.

Itemset sequences (risk v3): each quarter is a token over {0, 1, x} (one character per signal,
``x`` = value missing). A pattern element is a string over {1, .}: ``1`` = signal must be on,
``.`` = don't care. An element matches a quarter when every required signal is ``1`` there
(a missing ``x`` never satisfies a requirement). Consecutive elements may be up to ``max_gap``
quarters apart. GR can be smoothed with a pseudo-count and screened with a one-sided Fisher test.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math

from scipy.stats import fisher_exact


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


# ---------------------------------------------------------------- itemset sequences (v3)
def element_matches(element: str, token: str) -> bool:
    """True if every signal required by ``element`` ('1') is on ('1') in quarter ``token``."""
    return all(t == "1" for e, t in zip(element, token) if e == "1")


def matches_itemset_pattern(sequence: list[str], pattern: tuple, max_gap: int = 1) -> bool:
    """True if the elements occur in order, consecutive elements at most ``max_gap`` quarters apart."""
    def search(start_positions, k):
        if k == len(pattern):
            return True
        for i in start_positions:
            if element_matches(pattern[k], sequence[i]):
                nxt = range(i + 1, min(i + max_gap, len(sequence) - 1) + 1)
                if search(nxt, k + 1):
                    return True
        return False
    return bool(pattern) and search(range(len(sequence)), 0)


def _elements(token: str, max_size: int) -> list[str]:
    on = [i for i, c in enumerate(token) if c == "1"]
    out = []
    for size in range(1, min(max_size, len(on)) + 1):
        for subset in combinations(on, size):
            out.append("".join("1" if i in subset else "." for i in range(len(token))))
    return out


def itemset_candidates(sequence: list[str], min_len=2, max_len=3, max_gap=1, max_element_size=2) -> set:
    """Every pattern (length min_len..max_len, gap ≤ max_gap) that the sequence matches."""
    elements = [_elements(t, max_element_size) for t in sequence]
    out = set()

    def extend(prefix, last):
        if len(prefix) >= min_len:
            out.add(tuple(prefix))
        if len(prefix) == max_len:
            return
        for j in range(last + 1, min(last + max_gap, len(sequence) - 1) + 1):
            for e in elements[j]:
                prefix.append(e)
                extend(prefix, j)
                prefix.pop()

    for i, elems in enumerate(elements):
        for e in elems:
            extend([e], i)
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
    n_risk: int = 0
    n_normal: int = 0
    smoothed_gr: float | None = None       # v3: (c_r+α)/(n_r+2α) ÷ (c_n+α)/(n_n+2α)
    p_value: float | None = None           # v3: one-sided Fisher exact test, risk > normal

    @property
    def log_gr(self) -> float:
        if self.smoothed_gr is not None:
            return math.log(self.smoothed_gr) if self.smoothed_gr > 0 else 0.0
        if self.zero_normal_support:
            return math.log(1 + self.support_risk * 100)   # bounded surrogate, documented
        return math.log(self.growth_rate) if self.growth_rate and self.growth_rate > 0 else 0.0

    def to_dict(self) -> dict:
        out = {"pattern": list(self.pattern), "group": self.group, "count": self.count, "support": self.support,
               "companies": self.companies, "count_risk": self.count_risk, "support_risk": self.support_risk,
               "companies_risk": self.companies_risk, "count_normal": self.count_normal,
               "support_normal": self.support_normal, "growth_rate": self.growth_rate,
               "zero_normal_support": self.zero_normal_support, "log_gr": self.log_gr}
        if self.smoothed_gr is not None:
            out.update({"smoothed_gr": self.smoothed_gr, "p_value": self.p_value})
        return out


def pattern_table(sequences, tickers, labels, group="all", min_len=2, max_len=3, candidate_fn=None,
                  smoothing_alpha: float | None = None) -> dict:
    """Exact counts for every candidate pattern of one group of windows.

    ``candidate_fn(sequence)`` returns the set of patterns a window matches (default: contiguous
    3-bit runs of length min_len..max_len). ``smoothing_alpha`` adds the smoothed growth rate.
    """
    candidate_fn = candidate_fn or (lambda seq: candidates(seq, min_len, max_len))
    count, comp, count_r, comp_r, count_n = Counter(), defaultdict(set), Counter(), defaultdict(set), Counter()
    n_risk = sum(1 for y in labels if y == 1)
    n_norm = sum(1 for y in labels if y == 0)
    for seq, ticker, y in zip(sequences, tickers, labels):
        for p in candidate_fn(seq):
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
                                None if (zero or not n_risk or not n_norm) else (s_r / s_n if s_n else None), zero,
                                n_risk, n_norm)
        if smoothing_alpha is not None and n_risk and n_norm:
            a = float(smoothing_alpha)
            stats[p].smoothed_gr = ((count_r[p] + a) / (n_risk + 2 * a)) / ((count_n[p] + a) / (n_norm + 2 * a))
    return stats


def fisher_p_value(s: PatternStats) -> float:
    """One-sided Fisher exact test that the pattern is more frequent in risk than in normal windows."""
    if s.p_value is None:
        table = [[s.count_risk, s.n_risk - s.count_risk], [s.count_normal, s.n_normal - s.count_normal]]
        s.p_value = float(fisher_exact(table, alternative="greater")[1])
    return s.p_value


def frequent_patterns(stats: dict, min_windows: int, min_companies: int, max_patterns: int) -> list:
    keep = [s for s in stats.values() if s.count >= min_windows and s.companies >= min_companies]
    return sorted(keep, key=lambda s: (-s.support, s.pattern))[:max_patterns]


def prune_redundant(patterns: list, coverage, max_overlap: float, max_patterns: int) -> list:
    """Greedy selection in rank order: skip a pattern whose matched windows overlap an already kept
    pattern's windows with Jaccard ≥ ``max_overlap`` (near-duplicate variants of the same windows)."""
    kept, kept_cov = [], []
    for p in patterns:
        cov = coverage(p.pattern)
        if any(len(cov & c) / max(1, len(cov | c)) >= max_overlap for c in kept_cov):
            continue
        kept.append(p)
        kept_cov.append(cov)
        if len(kept) == max_patterns:
            break
    return kept


def emerging_patterns(stats: dict, min_windows: int, min_companies: int, min_gr: float, max_patterns: int,
                      max_p_value: float | None = None, rank_by: str = "growth_rate") -> list:
    """Emerging patterns. With smoothed GR (v3) the threshold applies to it and, if ``max_p_value``
    is set, the pattern must also pass the one-sided Fisher test on the training counts.
    ``rank_by="p_value"`` orders by the strength of evidence (Fisher p), then by GR."""
    keep = []
    for s in stats.values():
        if s.count_risk < min_windows or s.companies_risk < min_companies:
            continue
        if s.smoothed_gr is not None:
            if s.smoothed_gr < min_gr:
                continue
            if max_p_value is not None and fisher_p_value(s) > max_p_value:
                continue
            keep.append(s)
        elif s.zero_normal_support or (s.growth_rate is not None and s.growth_rate >= min_gr):
            keep.append(s)
    if rank_by == "p_value":
        return sorted(keep, key=lambda s: (fisher_p_value(s), -s.log_gr, s.pattern))[:max_patterns]
    return sorted(keep, key=lambda s: (-s.log_gr, -s.support_risk, s.pattern))[:max_patterns]


def pattern_text(pattern) -> str:
    return " → ".join(pattern)
