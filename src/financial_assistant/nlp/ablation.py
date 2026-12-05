"""Lexicon ablation for the rule-based Text-to-Pandas parser.

The parser owes its robustness to two hand-built resources in :mod:`terms`:

* **metric synonyms / abbreviations** ("lnst", "lãi ròng", "dtt", "đòn bẩy", ...), and
* **company / industry aliases** ("Hòa Phát" -> HPG, "bđs" -> Bất động sản, ...).

``lexicon_variant`` temporarily replaces them so that their contribution can be measured on
the same questions, gold results and scoring contract. Defaults are restored on exit.
"""

from contextlib import contextmanager
import re

from . import semantic_parser
from .schema_linking import catalog as catalog_module
from .terms import COMPANY_ALIASES, INDUSTRY_ALIASES, METRICS, fold, metric_lexicon

VARIANTS = {
    "full": "Từ điển đầy đủ (đồng nghĩa + viết tắt + alias doanh nghiệp/ngành)",
    "no_synonyms": "Chỉ tên chỉ tiêu chuẩn, bỏ đồng nghĩa và viết tắt",
    "no_aliases": "Bỏ alias doanh nghiệp/ngành viết tay (giữ tên từ dữ liệu)",
    "no_lexicon": "Bỏ cả đồng nghĩa lẫn alias",
}


def canonical_lexicon():
    """Only the canonical Vietnamese label of each metric (parenthetical acronyms removed)."""
    items = {(fold(re.sub(r"\s*\(.*?\)", "", label)), mid) for mid, (label, *_rest) in METRICS.items()}
    return sorted(items, key=lambda x: (-len(x[0]), x[0]))


@contextmanager
def lexicon_variant(name: str):
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant {name!r}; choose from {sorted(VARIANTS)}")
    saved = (semantic_parser.LEXICON, catalog_module.COMPANY_ALIASES, catalog_module.INDUSTRY_ALIASES)
    try:
        if name in ("no_synonyms", "no_lexicon"):
            semantic_parser.LEXICON = canonical_lexicon()
        if name in ("no_aliases", "no_lexicon"):
            catalog_module.COMPANY_ALIASES, catalog_module.INDUSTRY_ALIASES = {}, {}
        yield
    finally:
        semantic_parser.LEXICON, catalog_module.COMPANY_ALIASES, catalog_module.INDUSTRY_ALIASES = saved


def lexicon_size() -> dict:
    return {"metric_entries_full": len(metric_lexicon()), "metric_entries_canonical": len(canonical_lexicon()),
            "company_aliases": len(COMPANY_ALIASES), "industry_aliases": len(INDUSTRY_ALIASES)}
