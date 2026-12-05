"""Entity catalog built from the analytics snapshot (tickers, names, industries, periods)."""

from dataclasses import dataclass, field
import re

import pandas as pd

from ..terms import COMPANY_ALIASES, INDUSTRY_ALIASES, METRICS, fold

NAME_NOISE = [
    "cong ty co phan", "tong cong ty", "cong ty", "ctcp", "tap doan", "co phan", "jsc", "tnhh",
]
# Folded three-letter syllables that are ordinary Vietnamese words, never treated as tickers
# unless typed in upper case.
COMMON_SYLLABLES = {
    "nam", "quy", "cua", "nao", "cao", "the", "sao", "hay", "cho", "voi", "bao", "lai", "von", "doi",
    "tai", "nhu", "ban", "mua", "gia", "lon", "hon", "tin", "con", "kem", "mot", "hai", "bon", "sau",
    "bay", "tam", "chi", "khi", "giu", "len", "xin", "vui", "loi", "duc", "tot", "xau", "lam", "noi",
    "top", "cac", "dan", "nhe", "roi", "thi", "neu", "vay", "den", "toi", "tim", "liu", "ngo", "lam",
    "vat", "kim", "sat", "dau", "khi", "may", "ban", "tra", "ten", "thu", "chu", "giu", "tuc", "dam",
    "ich", "cap", "may", "ton", "gas", "suc", "the", "phi", "thu", "tro", "anh", "chu", "dat", "cpi",
    # very frequent syllables that are also tickers once diacritics are dropped (cần, cơm, hạt, hôm, hụt,
    # mặc, nạp, sắm, Tết): lower-case they are read as words; upper-case CAN/COM/... still name the ticker.
    "can", "com", "hat", "hom", "hut", "mac", "nap", "sam", "tet",
}
# A folded Vietnamese syllable (onset + vowel nucleus + coda). Brand words such as "vinamilk", "sabeco" or
# "coteccons" are not syllables; ordinary words ("nguyen", "truong", "phuong") are and never become aliases.
VI_SYLLABLE = re.compile(r"^(ngh|ng|gh|gi|kh|nh|ph|qu|th|tr|ch|[bcdghklmnprstvx])?[aeiouy]{1,3}(ng|nh|ch|[cmnpt])?$")
GENERIC_BRAND_WORDS = {
    "group", "holding", "holdings", "corporation", "corp", "joint", "stock", "company", "vietnam", "invest",
    "investment", "development", "construction", "industrial", "industry", "trading", "service", "services",
    "international", "technology", "energy", "power", "petro", "petrolimex", "transport", "logistics",
    "import", "export", "imexco", "garment", "textile", "seafood", "foods", "pharma", "airlines", "airport",
    "automobile", "brothers", "create", "enterprise", "enterprises", "first", "hospitality", "industries",
    "mekong", "pacific", "retail", "victory", "capital", "global", "green", "royal", "golden", "smart",
}


def brand_tokens(name: str) -> set:
    """Distinctive non-Vietnamese words of a company name (candidates for one-word aliases)."""
    return {t for t in re.findall(r"[a-z][a-z0-9]+", fold(name or ""))
            if len(t) >= 5 and t.isalpha() and not VI_SYLLABLE.match(t) and t not in GENERIC_BRAND_WORDS}


ACRONYMS = {"LNST", "ROA", "ROE", "CFO", "CFI", "CFF", "VND", "DTT", "TTS", "NPAT", "OCF", "ICB", "BCTC",
            "USD", "TOP", "GDP", "VCSH", "HDKD", "EPS", "TB", "DN", "CTCP", "BDS", "CNTT", "CPI", "HOSE",
            "HNX", "UPCOM", "QIII", "QII", "QIV", "VS", "TTCK", "AI", "OK", "PE", "PB", "YOY", "QOQ"}


@dataclass
class Catalog:
    tickers: set
    aliases: dict                 # folded alias -> ticker
    industries: dict              # folded name -> ("industry" | "subindustry", stored value)
    years: list
    periods: list                 # sorted 'YYYYQn'
    latest_period: str
    period_index: dict            # 'YYYYQn' -> int
    names: dict = field(default_factory=dict)   # ticker -> short name
    ticker_industry: dict = field(default_factory=dict)

    @classmethod
    def from_frames(cls, df: pd.DataFrame, companies: pd.DataFrame, min_coverage: float = 0.6) -> "Catalog":
        tickers = set(df.ticker.unique())
        aliases = {}
        for row in companies.itertuples():
            if row.ticker not in tickers:
                continue
            for name in (row.short_name, row.company_name):
                alias = fold(name or "")
                for noise in NAME_NOISE:
                    alias = re.sub(rf"\b{noise}\b", " ", alias)
                alias = " ".join(alias.split())
                if len(alias) >= 6 and len(alias.split()) >= 2:
                    aliases.setdefault(alias, row.ticker)
        # One-word brand aliases ("Vinamilk", "Sabeco", "Coteccons"): a distinctive word owned by one company only.
        reserved = set(INDUSTRY_ALIASES) | {fold(w) for _, _, _, syns in METRICS.values() for w in syns}
        owners = {}
        for row in companies.itertuples():
            if row.ticker in tickers:
                for token in brand_tokens(row.short_name) | brand_tokens(row.company_name):
                    owners.setdefault(token, set()).add(row.ticker)
        for token, owner in owners.items():
            if len(owner) == 1 and token not in reserved and token.upper() not in ACRONYMS:
                aliases.setdefault(token, next(iter(owner)))
        aliases.update({k: v for k, v in COMPANY_ALIASES.items() if v in tickers})
        industries = {}

        def variants(value):
            base = fold(value)
            yield base
            yield " ".join(base.replace("&", " va ").split())
            yield " ".join(base.replace("&", " ").split())

        for value in df.industry.dropna().unique():
            for alias in variants(value):
                industries[alias] = ("industry", value)
        for value in df.subindustry.dropna().unique():
            for alias in variants(value):
                industries.setdefault(alias, ("subindustry", value))
        for alias, (fieldname, value) in INDUSTRY_ALIASES.items():
            if (df[fieldname] == value).any():
                industries[alias] = (fieldname, value)
        counts = df.groupby("period").ticker.nunique()
        total = df.ticker.nunique()
        covered = counts[counts >= min_coverage * total]
        periods = sorted(df.period.unique())
        index = df.drop_duplicates("period").set_index("period").period_index.astype(int).to_dict()
        names = companies.set_index("ticker").short_name.to_dict()
        return cls(tickers, aliases, industries, sorted(df.year.unique().tolist()), periods,
                   max(covered.index) if len(covered) else periods[-1], index, names,
                   df.drop_duplicates("ticker").set_index("ticker").industry.to_dict())

    def has_period(self, year, quarter=None) -> bool:
        if quarter is None:
            return year in self.years
        return f"{year}Q{quarter}" in self.period_index
