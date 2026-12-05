"""Step 04: Vietnamese Text-to-Pandas benchmark with gold code, gold results and family splits.

* 20 query types × 3 template families × 3 instantiations = 180 questions.
* A *template family* is one paraphrase style; all its instantiations (same wording with a
  different ticker/period) stay in the same split, so test wording is never seen in
  examples/dev (pipeline §04).
* Within each query type the three families go to examples / dev / test.
* Gold code is written here, independently from ``codegen.py``; gold results are produced by
  executing it on the frozen snapshot and stored with the scoring specification.
"""

from dataclasses import dataclass
import hashlib
import json
import random

import numpy as np
import pandas as pd

SPLITS = ("examples", "dev", "test")
INDUSTRY_TEXT = {
    "Xây dựng & Vật liệu": "xây dựng và vật liệu", "Bất động sản": "bất động sản",
    "Hàng hóa và dịch vụ công nghiệp": "hàng hóa và dịch vụ công nghiệp", "Tài nguyên": "tài nguyên",
    "Đồ dùng cá nhân và đồ gia dụng": "đồ dùng cá nhân và đồ gia dụng", "Công nghệ": "công nghệ",
    "Thép": "thép", "Hóa chất": "hóa chất", "Y tế": "y tế",
}
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV"}
METRIC_TEXT = {
    "revenue": ["doanh thu thuần", "doanh thu", "DT thuần"],
    "net_income": ["lợi nhuận sau thuế", "LNST", "lãi ròng"],
    "total_assets": ["tổng tài sản"], "total_liabilities": ["nợ phải trả", "tổng nợ phải trả"],
    "equity": ["vốn chủ sở hữu", "VCSH"], "cfo": ["dòng tiền kinh doanh", "dòng tiền từ hoạt động kinh doanh", "CFO"],
    "net_margin": ["biên lợi nhuận ròng", "biên lãi ròng"], "roe": ["ROE"], "roa": ["ROA"],
    "debt_to_assets": ["tỷ lệ nợ trên tổng tài sản", "nợ/tổng tài sản"],
}


@dataclass
class Family:
    family_id: str
    query_type: str
    templates: list
    metric_pool: tuple = ()


# Each query type has three families (examples, dev, test). Templates use str.format slots.
FAMILIES = [
    # 1. lookup one metric, one quarter
    Family("lookup_q_a", "lookup_quarter", ["{M} của {T} quý {q}/{y} là bao nhiêu?"], ("revenue", "net_income", "total_assets")),
    Family("lookup_q_b", "lookup_quarter", ["Cho mình biết {M} quý {qr} năm {y} của {T}"], ("total_liabilities", "cfo", "equity")),
    Family("lookup_q_c", "lookup_quarter", ["{T} Q{q} {y} {M} bao nhieu"], ("revenue", "net_income", "cfo")),
    # 2. lookup a ratio, one quarter
    Family("lookup_r_a", "lookup_ratio", ["{M} của {T} trong quý {q}/{y}?"], ("net_margin", "roe")),
    Family("lookup_r_b", "lookup_ratio", ["Quý {qr}/{y}, {T} có {M} là bao nhiêu phần trăm?"], ("debt_to_assets", "roa")),
    Family("lookup_r_c", "lookup_ratio", ["{M} {T} quy {q} nam {y}"], ("net_margin", "debt_to_assets")),
    # 3. lookup annual flow
    Family("lookup_y_a", "lookup_year", ["{M} cả năm {y} của {T} đạt bao nhiêu?"], ("revenue", "net_income")),
    Family("lookup_y_b", "lookup_year", ["Năm {y} {T} có {M} bao nhiêu tỷ đồng?"], ("net_income", "cfo")),
    Family("lookup_y_c", "lookup_year", ["tong {M} nam {y} cua {T}"], ("revenue", "cfo")),
    # 4. latest available period for one company
    Family("latest_a", "lookup_latest", ["{M} mới nhất của {T} là bao nhiêu?"], ("total_liabilities", "equity")),
    Family("latest_b", "lookup_latest", ["Kỳ gần nhất {T} báo cáo {M} bao nhiêu?"], ("revenue", "total_assets")),
    Family("latest_c", "lookup_latest", ["{T} hien tai co {M} la bao nhieu"], ("equity", "net_income")),
    # 5. compare two companies
    Family("cmp_a", "compare_two", ["So sánh {M} của {T} và {T2} quý {q}/{y}"], ("revenue", "net_income")),
    Family("cmp_b", "compare_two", ["{T} hay {T2} có {M} cao hơn trong năm {y}?"], ("revenue", "net_income")),
    Family("cmp_c", "compare_two", ["{M} {T} vs {T2} Q{q}/{y}"], ("total_assets", "cfo")),
    # 6. rank all companies in a quarter
    Family("rank_a", "rank_quarter", ["Top {k} doanh nghiệp có {M} cao nhất quý {q}/{y}"], ("revenue", "net_income")),
    Family("rank_b", "rank_quarter", ["{k} công ty nào có {M} lớn nhất trong quý {qr} năm {y}?"], ("total_assets", "cfo")),
    Family("rank_c", "rank_quarter", ["xep hang {k} ma co {M} cao nhat q{q} {y}"], ("revenue", "equity")),
    # 7. rank inside an industry (ascending or descending)
    Family("rank_ind_a", "rank_industry", ["Trong ngành {I}, {k} doanh nghiệp nào có {M} thấp nhất quý {q}/{y}?"], ("debt_to_assets",)),
    Family("rank_ind_b", "rank_industry", ["Top {k} công ty ngành {I} có {M} cao nhất năm {y}"], ("revenue", "net_income")),
    Family("rank_ind_c", "rank_industry", ["nganh {I}: {k} ma co {M} lon nhat quy {q}/{y}"], ("net_margin", "revenue")),
    # 8. filter by a negative state in a quarter
    Family("neg_a", "filter_negative", ["Những doanh nghiệp nào trong ngành {I} bị lỗ trong quý {q}/{y}?"], ("net_income",)),
    Family("neg_b", "filter_negative", ["Liệt kê các công ty ngành {I} có dòng tiền kinh doanh âm quý {qr}/{y}"], ("cfo",)),
    Family("neg_c", "filter_negative", ["cong ty nao nganh {I} co von chu so huu am quy {q} {y}"], ("equity",)),
    # 9. filter by a numeric threshold
    Family("thr_a", "filter_threshold", ["Doanh nghiệp nào có tỷ lệ nợ trên tổng tài sản trên {thr}% quý {q}/{y}?"], ("debt_to_assets",)),
    Family("thr_b", "filter_threshold", ["Liệt kê công ty có doanh thu quý {q}/{y} lớn hơn {thr} tỷ đồng"], ("revenue",)),
    Family("thr_c", "filter_threshold", ["nhung ma co ROE tren {thr}% trong quy {q} nam {y}"], ("roe",)),
    # 10. count companies meeting a condition
    Family("cnt_a", "count_condition", ["Có bao nhiêu doanh nghiệp bị lỗ trong quý {q}/{y}?"], ("net_income",)),
    Family("cnt_b", "count_condition", ["Số doanh nghiệp ngành {I} có dòng tiền kinh doanh âm trong quý {q}/{y} là bao nhiêu?"], ("cfo",)),
    Family("cnt_c", "count_condition", ["dem so cong ty co ty le no tren {thr}% quy {q} {y}"], ("debt_to_assets",)),
    # 11. quarterly trend of one company
    Family("trend_a", "trend", ["Diễn biến {M} theo quý của {T} trong năm {y}"], ("revenue", "net_income")),
    Family("trend_b", "trend", ["{M} của {T} qua các quý từ năm {y0} đến {y1}"], ("cfo", "net_income")),
    Family("trend_c", "trend", ["xu huong {M} {T} giai doan {y0}-{y1}"], ("revenue", "net_margin")),
    # 12. growth versus the same quarter last year
    Family("gr_a", "growth_yoy", ["{M} của {T} quý {q}/{y} tăng bao nhiêu % so với cùng kỳ?"], ("revenue", "net_income")),
    Family("gr_b", "growth_yoy", ["Tăng trưởng {M} năm {y} của {T} so với năm trước là bao nhiêu?"], ("revenue", "net_income")),
    Family("gr_c", "growth_yoy", ["{T} {M} Q{q}/{y} so voi cung ky tang bao nhieu phan tram"], ("revenue",)),
    # 13. N consecutive quarters with a negative state
    Family("str_a", "streak", ["Doanh nghiệp nào trong ngành {I} có dòng tiền kinh doanh âm {n} quý liên tiếp tính đến quý {q}/{y}?"], ("cfo",)),
    Family("str_b", "streak", ["Những công ty nào lỗ {n} quý liên tiếp đến hết quý {qr}/{y}?"], ("net_income",)),
    Family("str_c", "streak", ["ma nao co CFO am {n} quy lien tiep den q{q}/{y}"], ("cfo",)),
    # 14. industry aggregate
    Family("agg_a", "industry_agg", ["{M} trung bình của ngành {I} trong quý {q}/{y} là bao nhiêu?"], ("net_margin", "debt_to_assets")),
    Family("agg_b", "industry_agg", ["Tổng doanh thu toàn ngành {I} năm {y}?"], ("revenue",)),
    Family("agg_c", "industry_agg", ["trung vi {M} nganh {I} quy {q} {y}"], ("roe", "net_margin")),
    # 15. best/worst quarter of a company
    Family("best_a", "best_period", ["Quý nào {T} có {M} cao nhất trong giai đoạn {y0}–{y1}?"], ("net_income", "revenue")),
    Family("best_b", "best_period", ["Trong năm {y}, quý nào {T} đạt {M} thấp nhất?"], ("revenue", "net_income")),
    Family("best_c", "best_period", ["{T} ky nao co {M} lon nhat"], ("cfo", "revenue")),
    # 16. company versus industry average
    Family("vs_a", "vs_industry", ["{M} của {T} quý {q}/{y} so với trung bình ngành thế nào?"], ("net_margin", "debt_to_assets")),
    Family("vs_b", "vs_industry", ["So với bình quân ngành, ROE của {T} năm {y} ra sao?"], ("roe",)),
    Family("vs_c", "vs_industry", ["{M} {T} so voi nganh quy {q}/{y}"], ("debt_to_assets", "roa")),
    # 17. number of companies in an industry
    Family("cc_a", "company_count", ["Ngành {I} có bao nhiêu doanh nghiệp trong dữ liệu?"], ()),
    Family("cc_b", "company_count", ["Số lượng công ty thuộc ngành {I} là bao nhiêu?"], ()),
    Family("cc_c", "company_count", ["dem so doanh nghiep nganh {I}"], ()),
    # 18. clarification needed
    Family("clar_a", "clarify", ["Tình hình của {T} thế nào?", "Cho tôi xem số liệu của {T}", "{T} quý {q}/{y} ra sao?"], ()),
    Family("clar_b", "clarify", ["So sánh doanh thu giữa các công ty", "Doanh thu quý {q}/{y} là bao nhiêu?",
                                 "Lợi nhuận năm {y} bao nhiêu?"], ()),
    Family("clar_c", "clarify", ["xem giup minh bao cao", "phan tich giup toi", "cho xin du lieu tai chinh"], ()),
    # 19. no data in the snapshot
    Family("nod_a", "no_data", ["Doanh thu của {X} quý {q}/{y} là bao nhiêu?", "LNST của {X} năm {y}?",
                                "Tổng tài sản {X} quý {q}/{y}"], ()),
    Family("nod_b", "no_data", ["Lợi nhuận sau thuế của {T} năm 2019?", "Doanh thu {T} quý 2/2018",
                                "Nợ phải trả của {T} quý 1/2030"], ()),
    Family("nod_c", "no_data", ["doanh thu {X} nam {y}", "von chu so huu {T} nam 2017", "cfo cua {X} q{q}/{y}"], ()),
    # 20. out of scope
    Family("oos_a", "out_of_scope", ["Giá cổ phiếu {T} hôm nay bao nhiêu?", "Có nên mua cổ phiếu {T} không?",
                                     "Giá mục tiêu của {T} là bao nhiêu?"], ()),
    Family("oos_b", "out_of_scope", ["Tỷ giá USD hôm nay?", "Dự đoán giá vàng tuần tới", "Thời tiết Hà Nội ngày mai"], ()),
    Family("oos_c", "out_of_scope", ["nen mua hay ban {T}", "co tuc {T} nam nay bao nhieu", "khoi ngoai mua rong {T} khong"], ()),
]
ACTION_TYPES = {"clarify", "no_data", "out_of_scope"}


def split_of(family: Family) -> str:
    siblings = [f.family_id for f in FAMILIES if f.query_type == family.query_type]
    return SPLITS[siblings.index(family.family_id) % 3]


class SlotSampler:
    def __init__(self, df: pd.DataFrame, dfy: pd.DataFrame, outside_tickers: list[str], seed: int):
        self.df, self.dfy, self.outside, self.seed = df, dfy, sorted(outside_tickers), seed
        counts = df.groupby("period").ticker.nunique()
        self.periods = [p for p in sorted(counts.index) if counts[p] >= 0.6 * df.ticker.nunique() and p >= "2022Q1"]
        self.years = sorted(y for y in dfy.year.unique() if dfy.loc[dfy.year.eq(y), "net_income"].notna().sum() > 50)
        sizes = df.drop_duplicates("ticker").groupby("industry").ticker.count()
        self.industries = [i for i in sizes.index if sizes[i] >= 8 and i in INDUSTRY_TEXT]
        if (df.subindustry == "Thép").any():
            self.industries.append("Thép")

    def rng(self, *key):
        digest = hashlib.sha256(json.dumps([self.seed, *key]).encode()).hexdigest()
        return random.Random(int(digest[:12], 16))

    def ticker_with(self, rng, metric, period=None, year=None, exclude=()):
        if year is not None:
            pool = self.dfy.loc[self.dfy.year.eq(year) & self.dfy[metric].notna()].ticker
        else:
            pool = self.df.loc[self.df.period.eq(period) & self.df[metric].notna()].ticker
        pool = sorted(set(pool) - set(exclude))
        return rng.choice(pool)


def _industry_field(industry: str) -> str:
    return "subindustry" if industry == "Thép" else "industry"


def gold_code(qtype: str, s: dict) -> str:
    """Hand-written reference Pandas code (independent of nlp.codegen)."""
    m = s.get("metric")
    if qtype in ("lookup_quarter", "lookup_ratio"):
        return (f"row = df[(df.ticker == '{s['T']}') & (df.period == '{s['period']}')]\n"
                f"result = row[['ticker', 'period', '{m}']]")
    if qtype == "lookup_year":
        return f"result = dfy[(dfy.ticker == '{s['T']}') & (dfy.year == {s['y']})][['ticker', 'year', '{m}']]"
    if qtype == "lookup_latest":
        return (f"hist = df[(df.ticker == '{s['T']}') & df['{m}'].notna()]\n"
                f"result = hist[hist.period_index == hist.period_index.max()][['ticker', 'period', '{m}']]")
    if qtype == "compare_two":
        if s.get("period"):
            return (f"result = df[df.ticker.isin(['{s['T']}', '{s['T2']}']) & (df.period == '{s['period']}')]"
                    f"[['ticker', 'period', '{m}']].sort_values('{m}', ascending=False)")
        return (f"result = dfy[dfy.ticker.isin(['{s['T']}', '{s['T2']}']) & (dfy.year == {s['y']})]"
                f"[['ticker', 'year', '{m}']].sort_values('{m}', ascending=False)")
    if qtype in ("rank_quarter", "rank_industry"):
        src, key = ("dfy", f"year == {s['y']}") if s.get("annual") else ("df", f"period == '{s['period']}'")
        ind = f" & ({src}.{_industry_field(s['industry'])} == '{s['industry']}')" if s.get("industry") else ""
        return (f"pool = {src}[({src}.{key}){ind}].dropna(subset=['{m}'])\n"
                f"pool = pool.sort_values(['{m}', 'ticker'], ascending=[{s.get('asc', False)}, True])\n"
                f"result = pool.head({s['k']})[['ticker', '{m}']]")
    if qtype in ("filter_negative", "filter_threshold", "count_condition"):
        ind = f" & (df.{_industry_field(s['industry'])} == '{s['industry']}')" if s.get("industry") else ""
        op, val = s["op"], s["value"]
        body = f"hits = df[(df.period == '{s['period']}'){ind} & (df['{m}'] {op} {val})]\n"
        if qtype == "count_condition":
            return body + "result = len(hits.ticker.unique())"
        return body + f"result = hits[['ticker', '{m}']].sort_values('ticker')"
    if qtype == "trend":
        cond = f"df.year == {s['y']}" if s.get("y") else f"(df.year >= {s['y0']}) & (df.year <= {s['y1']})"
        return (f"result = df[(df.ticker == '{s['T']}') & ({cond})].sort_values('period_index')"
                f"[['ticker', 'period', '{m}']]")
    if qtype == "growth_yoy":
        if s.get("annual"):
            return (f"a = dfy[(dfy.ticker == '{s['T']}') & (dfy.year == {s['y']})]['{m}'].sum(min_count=1)\n"
                    f"b = dfy[(dfy.ticker == '{s['T']}') & (dfy.year == {s['y'] - 1})]['{m}'].sum(min_count=1)\n"
                    "result = (a - b) / b * 100 if b > 0 else np.nan")
        return (f"a = df[(df.ticker == '{s['T']}') & (df.period == '{s['period']}')]['{m}'].sum(min_count=1)\n"
                f"b = df[(df.ticker == '{s['T']}') & (df.period == '{s['base_period']}')]['{m}'].sum(min_count=1)\n"
                "result = (a - b) / b * 100 if b > 0 else np.nan")
    if qtype == "streak":
        ind = f" & (df.{_industry_field(s['industry'])} == '{s['industry']}')" if s.get("industry") else ""
        return (f"end = df.loc[df.period == '{s['period']}', 'period_index'].iloc[0]\n"
                f"w = df[(df.period_index >= end - {s['n'] - 1}) & (df.period_index <= end){ind}]\n"
                f"ok = w.groupby('ticker')['{m}'].apply(lambda x: x.notna().sum() == {s['n']} and (x < 0).all())\n"
                "result = pd.DataFrame({'ticker': sorted(ok[ok].index)})")
    if qtype == "industry_agg":
        src, key = ("dfy", f"year == {s['y']}") if s.get("annual") else ("df", f"period == '{s['period']}'")
        return (f"g = {src}[({src}.{key}) & ({src}.{_industry_field(s['industry'])} == '{s['industry']}')]\n"
                f"result = g['{m}'].{s['agg']}()")
    if qtype == "best_period":
        cond = (f"df.year == {s['y']}" if s.get("y") else
                f"(df.year >= {s['y0']}) & (df.year <= {s['y1']})" if s.get("y0") else "df.year > 0")
        return (f"h = df[(df.ticker == '{s['T']}') & ({cond})].dropna(subset=['{m}'])\n"
                f"h = h.sort_values(['{m}', 'period_index'], ascending=[{s.get('asc', False)}, True])\n"
                f"result = h.head(1)[['ticker', 'period', '{m}']]")
    if qtype == "vs_industry":
        src, key = ("dfy", f"year == {s['y']}") if s.get("annual") else ("df", f"period == '{s['period']}'")
        return (f"ind = {src}.loc[{src}.ticker == '{s['T']}', 'industry'].iloc[0]\n"
                f"g = {src}[({src}.{key}) & ({src}.industry == ind)]\n"
                f"result = pd.DataFrame({{'company_value': [g.loc[g.ticker == '{s['T']}', '{m}'].iloc[0]],"
                f" 'industry_mean': [g['{m}'].mean()]}})")
    if qtype == "company_count":
        return f"result = df[df.{_industry_field(s['industry'])} == '{s['industry']}'].ticker.nunique()"
    raise ValueError(qtype)


def answer_spec(qtype: str, s: dict) -> dict:
    m = s.get("metric")
    if qtype in ACTION_TYPES:
        return {"kind": "action"}
    if qtype in ("count_condition", "company_count", "growth_yoy", "industry_agg"):
        return {"kind": "scalar"}
    if qtype in ("lookup_quarter", "lookup_ratio", "lookup_latest", "best_period"):
        return {"kind": "table", "keys": ["ticker", "period"], "values": [m], "ordered": False}
    if qtype == "lookup_year":
        return {"kind": "table", "keys": ["ticker", "year"], "values": [m], "ordered": False}
    if qtype == "compare_two":
        return {"kind": "table", "keys": ["ticker"], "values": [m], "ordered": False}
    if qtype in ("rank_quarter", "rank_industry"):
        return {"kind": "table", "keys": ["ticker"], "values": [m], "ordered": True}
    if qtype in ("filter_negative", "filter_threshold"):
        return {"kind": "table", "keys": ["ticker"], "values": [], "ordered": False}
    if qtype == "streak":
        return {"kind": "table", "keys": ["ticker"], "values": [], "ordered": False}
    if qtype == "trend":
        return {"kind": "table", "keys": ["ticker", "period"], "values": [m], "ordered": False}
    if qtype == "vs_industry":
        return {"kind": "table", "keys": [], "values": ["company_value", "industry_mean"], "ordered": False}
    raise ValueError(qtype)


def instantiate(family: Family, index: int, sampler: SlotSampler) -> dict:
    rng = sampler.rng(family.family_id, index)
    qtype = family.query_type
    template = family.templates[index % len(family.templates)]
    metric = family.metric_pool[index % len(family.metric_pool)] if family.metric_pool else None
    period = rng.choice(sampler.periods)
    y, q = int(period[:4]), int(period[-1])
    s = {"metric": metric, "period": period, "y": y, "q": q, "qr": ROMAN[q], "k": rng.choice([3, 5, 10])}
    if metric:
        s["M"] = rng.choice(METRIC_TEXT[metric])
    industry = rng.choice(sampler.industries)
    s["industry"], s["I"] = industry, INDUSTRY_TEXT[industry]
    expected = "execute"
    if qtype in ("lookup_quarter", "lookup_ratio"):
        s["T"] = sampler.ticker_with(rng, metric, period)
    elif qtype in ("lookup_year",):
        y = rng.choice(sampler.years)
        s.update(y=y, T=sampler.ticker_with(rng, metric, year=y))
    elif qtype == "lookup_latest":
        s["T"] = sampler.ticker_with(rng, metric, sampler.periods[-1])
    elif qtype == "compare_two":
        if family.family_id == "cmp_b":
            y = rng.choice(sampler.years)
            s.update(y=y, period=None)
            s["T"] = sampler.ticker_with(rng, metric, year=y)
            s["T2"] = sampler.ticker_with(rng, metric, year=y, exclude=[s["T"]])
        else:
            s["T"] = sampler.ticker_with(rng, metric, period)
            s["T2"] = sampler.ticker_with(rng, metric, period, exclude=[s["T"]])
    elif qtype == "rank_quarter":
        s["industry"] = None
    elif qtype == "rank_industry":
        if family.family_id == "rank_ind_a":
            s["asc"] = True
        if family.family_id == "rank_ind_b":
            y = rng.choice(sampler.years)
            s.update(y=y, annual=True)
        s["k"] = rng.choice([3, 5])
    elif qtype == "filter_negative":
        s.update(op="<", value=0)
    elif qtype == "filter_threshold":
        s["industry"] = None
        thr = {"debt_to_assets": [70, 80], "revenue": [5000, 10000], "roe": [5, 8]}[metric]
        s.update(op=">", value=rng.choice(thr))
        s["thr"] = f"{s['value']:,}".replace(",", ".")
    elif qtype == "count_condition":
        if family.family_id == "cnt_a":
            s["industry"] = None
            s.update(op="<", value=0)
        elif family.family_id == "cnt_b":
            s.update(op="<", value=0)
        else:
            s["industry"] = None
            s.update(op=">", value=rng.choice([70, 80]))
            s["thr"] = str(s["value"])
    elif qtype == "trend":
        s["T"] = sampler.ticker_with(rng, metric, period)
        if family.family_id == "trend_a":
            s["y"] = rng.choice(sampler.years)
        else:
            y0 = rng.choice([2022, 2023])
            s.update(y=None, y0=y0, y1=y0 + 1)
    elif qtype == "growth_yoy":
        if family.family_id == "gr_b":
            y = rng.choice([yy for yy in sampler.years if yy - 1 in sampler.years])
            s.update(y=y, annual=True, T=sampler.ticker_with(rng, metric, year=y))
        else:
            period = rng.choice([p for p in sampler.periods if p >= "2023Q1"])
            y, q = int(period[:4]), int(period[-1])
            s.update(period=period, y=y, q=q, qr=ROMAN[q], base_period=f"{y - 1}Q{q}")
            s["T"] = sampler.ticker_with(rng, metric, period)
    elif qtype == "streak":
        s["n"] = rng.choice([2, 3])
        if family.family_id == "str_b":
            s["industry"] = None
        if family.family_id == "str_c":
            s["industry"] = None
    elif qtype == "industry_agg":
        s["agg"] = {"agg_a": "mean", "agg_b": "sum", "agg_c": "median"}[family.family_id]
        if family.family_id == "agg_b":
            y = rng.choice(sampler.years)
            s.update(y=y, annual=True)
    elif qtype == "best_period":
        s["T"] = sampler.ticker_with(rng, metric, period)
        if family.family_id == "best_a":
            y0 = rng.choice([2021, 2022, 2023])
            s.update(y0=y0, y1=y0 + 2)
        elif family.family_id == "best_b":
            s.update(y=rng.choice(sampler.years), asc=True)
        else:
            s.update(y=None)
    elif qtype == "vs_industry":
        if family.family_id == "vs_b":
            y = rng.choice(sampler.years)
            s.update(y=y, annual=True, metric="roe", T=sampler.ticker_with(rng, "roe", year=y))
        else:
            s["T"] = sampler.ticker_with(rng, metric, period)
    elif qtype == "company_count":
        pass
    else:
        expected = qtype
        s["T"] = sampler.ticker_with(rng, "revenue", period)
        s["X"] = rng.choice(sampler.outside)
    if qtype in ("lookup_latest",):
        pass
    question = template.format(**{k: v for k, v in s.items() if v is not None})
    qid = hashlib.sha256(f"{family.family_id}:{index}:{question}".encode()).hexdigest()[:12]
    gold = None if qtype in ACTION_TYPES else gold_code(qtype, s)
    return {"question_id": qid, "question": question, "query_type": qtype,
            "template_family_id": family.family_id, "split": split_of(family),
            "expected_action": expected, "gold_code": gold, "answer_spec": answer_spec(qtype, s),
            "slots": {k: v for k, v in s.items() if k in ("T", "T2", "metric", "period", "y", "industry", "k", "n",
                                                          "value", "op", "agg")}}


def build_questions(df, dfy, outside_tickers, seed=20261204, per_family=3) -> list[dict]:
    sampler = SlotSampler(df, dfy, outside_tickers, seed)
    questions = []
    for family in FAMILIES:
        for index in range(per_family):
            questions.append(instantiate(family, index, sampler))
    return questions


def compute_gold(questions: list[dict], frames: dict, runner_fn) -> list[dict]:
    """Execute gold code; return ground-truth envelopes. Raises if any gold code fails."""
    truths = []
    for q in questions:
        if q["gold_code"] is None:
            truths.append({"question_id": q["question_id"], "expected_action": q["expected_action"], "result": None})
            continue
        res = runner_fn(q["gold_code"], frames)
        if not res.ok:
            raise RuntimeError(f"Gold code failed for {q['question_id']} ({q['query_type']}): {res.error}")
        truths.append({"question_id": q["question_id"], "expected_action": "execute",
                       "result": res.meta["envelope"]})
    return truths


EMPTY_TABLE_IS_ANSWER = {"filter_negative", "filter_threshold", "streak"}


def is_empty_envelope(envelope: dict) -> bool:
    """True when a result carries no information (missing data rather than an empty answer)."""
    if envelope is None:
        return True
    if envelope["kind"] == "scalar":
        value = envelope["value"]
        return value is None or (isinstance(value, float) and np.isnan(value))
    rows = envelope["rows"]
    if not rows:
        return True
    return len(rows) == 1 and all(v is None for v in rows[0] if not isinstance(v, str))


def finalize_actions(questions: list[dict], truths: list[dict]) -> None:
    """Where the gold result is empty for a lookup-style question, the correct action is no_data."""
    for q, t in zip(questions, truths):
        if q["expected_action"] == "execute" and q["query_type"] not in EMPTY_TABLE_IS_ANSWER                 and is_empty_envelope(t["result"]):
            q["expected_action"] = t["expected_action"] = "no_data"
            q["answer_spec"] = {"kind": "action"}
