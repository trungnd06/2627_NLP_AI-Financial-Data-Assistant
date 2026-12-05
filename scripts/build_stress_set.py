"""Hand-written stress sets (nlp_stress_v1–v3): free phrasing, no diacritics, lowercase tickers, aliases, chat style.

Unlike the template benchmark nlp_bench_v2 (generated from 60 template families), these questions were written once by hand,
with hand-written gold code, and are scored once to estimate robustness outside the templates.
They must not be used to tune the parser.

  python scripts/build_stress_set.py                          # v1: writes questions + gold, scores rule_based/hybrid
  python scripts/build_stress_set.py --version nlp_stress_v2  # v2: frozen before the v1-motivated parser fixes
  python scripts/build_stress_set.py --version nlp_stress_v2 --methods rule_based llm_schema llm_dict llm_full hybrid

LLM methods use the provider in configs/app.yaml with the same prompt, data dictionary and few-shot examples
as the benchmark (nlp_bench examples.jsonl); answers are cached in data/llm_cache.
"""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from financial_assistant.data.features import load_analytics
from financial_assistant.data.storage import sha256, utc_now
from financial_assistant.evaluation.nlp import score_answer, summarize
from financial_assistant.execution.runner import SandboxRunner, run_inline
from financial_assistant.nlp.experiment import load_benchmark, load_configs
from financial_assistant.nlp.generator import METHODS, TextToPandas
from financial_assistant.nlp.llm import FATAL_MARKERS, llm_settings, load_local_env, make_llm
from financial_assistant.nlp.schema_linking.catalog import Catalog
from financial_assistant.utils.paths import get_project_root, project_path



def look(t, p, m):
    return f"result = df[(df.ticker == '{t}') & (df.period == '{p}')][['ticker', 'period', '{m}']]"


def look_y(t, y, m):
    return f"result = dfy[(dfy.ticker == '{t}') & (dfy.year == {y})][['ticker', 'year', '{m}']]"


def table(keys, values, ordered=False):
    return {"kind": "table", "keys": keys, "values": values, "ordered": ordered}


SCALAR = {"kind": "scalar"}
ACTION = {"kind": "action"}

# (query_type, question, gold_code or None, answer_spec, expected_action)
ITEMS = [
    ("lookup_quarter", "doanh thu hpg q3 2024", look("HPG", "2024Q3", "revenue"), table(["ticker", "period"], ["revenue"]), "execute"),
    ("lookup_quarter", "Hòa Phát lãi bao nhiêu trong quý 2 năm 2025?", look("HPG", "2025Q2", "net_income"),
     table(["ticker", "period"], ["net_income"]), "execute"),
    ("lookup_year", "cho mình xin tổng tài sản của Vinamilk cuối năm 2024", look_y("VNM", 2024, "total_assets"),
     table(["ticker", "year"], ["total_assets"]), "execute"),
    ("lookup_year", "loi nhuan sau thue cua FPT nam 2024", look_y("FPT", 2024, "net_income"),
     table(["ticker", "year"], ["net_income"]), "execute"),
    ("lookup_quarter", "doanh thu thuần của Thế Giới Di Động quý 4 2024", look("MWG", "2024Q4", "revenue"),
     table(["ticker", "period"], ["revenue"]), "execute"),
    ("lookup_year", "Dòng tiền từ hoạt động kinh doanh của HPG năm 2023", look_y("HPG", 2023, "cfo"),
     table(["ticker", "year"], ["cfo"]), "execute"),
    ("lookup_quarter", "Cho biết nợ phải trả của PLX tại quý 2/2025", look("PLX", "2025Q2", "total_liabilities"),
     table(["ticker", "period"], ["total_liabilities"]), "execute"),
    ("lookup_ratio", "Hệ số nợ trên vốn chủ của HAG quý 4/2025", look("HAG", "2025Q4", "debt_to_equity"),
     table(["ticker", "period"], ["debt_to_equity"]), "execute"),
    ("lookup_ratio", "ROA cua vic quy 1 nam 2025 la bao nhieu", look("VIC", "2025Q1", "roa"),
     table(["ticker", "period"], ["roa"]), "execute"),
    ("compare_two", "VNM với MSN, ai có doanh thu cao hơn năm 2023?",
     "result = dfy[dfy.ticker.isin(['VNM', 'MSN']) & (dfy.year == 2023)][['ticker', 'year', 'revenue']]",
     table(["ticker"], ["revenue"]), "execute"),
    ("compare_two", "HSG và NKG, công ty nào có biên lợi nhuận ròng tốt hơn quý 3/2025?",
     "result = df[df.ticker.isin(['HSG', 'NKG']) & (df.period == '2025Q3')][['ticker', 'period', 'net_margin']]",
     table(["ticker"], ["net_margin"]), "execute"),
    ("rank_quarter", "Liệt kê 3 doanh nghiệp có ROE cao nhất quý 1/2025",
     "p = df[(df.period == '2025Q1')].dropna(subset=['roe']).sort_values(['roe', 'ticker'], ascending=[False, True])\n"
     "result = p.head(3)[['ticker', 'roe']]", table(["ticker"], ["roe"], True), "execute"),
    ("rank_industry", "Nhóm 5 công ty bất động sản có nợ trên tổng tài sản cao nhất quý 4 năm 2024",
     "p = df[(df.period == '2024Q4') & (df.industry == 'Bất động sản')].dropna(subset=['debt_to_assets'])\n"
     "p = p.sort_values(['debt_to_assets', 'ticker'], ascending=[False, True])\nresult = p.head(5)[['ticker', 'debt_to_assets']]",
     table(["ticker"], ["debt_to_assets"], True), "execute"),
    ("rank_quarter", "Top 5 DN có tăng trưởng doanh thu so với cùng kỳ cao nhất quý 3/2025",
     "p = df[(df.period == '2025Q3')].dropna(subset=['revenue_yoy']).sort_values(['revenue_yoy', 'ticker'], ascending=[False, True])\n"
     "result = p.head(5)[['ticker', 'revenue_yoy']]", table(["ticker"], ["revenue_yoy"], True), "execute"),
    ("rank_quarter", "4 doanh nghiệp có lợi nhuận sau thuế thấp nhất quý 2/2025 là những ai",
     "p = df[(df.period == '2025Q2')].dropna(subset=['net_income']).sort_values(['net_income', 'ticker'], ascending=[True, True])\n"
     "result = p.head(4)[['ticker', 'net_income']]", table(["ticker"], ["net_income"], True), "execute"),
    ("count_condition", "Có bao nhiêu công ty bị lỗ trong quý 4/2024?",
     "result = df[(df.period == '2024Q4') & (df.net_income < 0)].ticker.nunique()", SCALAR, "execute"),
    ("count_condition", "Bao nhiêu doanh nghiệp có ROA âm quý 4/2024?",
     "result = df[(df.period == '2024Q4') & (df.roa < 0)].ticker.nunique()", SCALAR, "execute"),
    ("filter_negative", "Những doanh nghiệp ngành y tế nào có dòng tiền kinh doanh âm quý 3/2025?",
     "result = df[(df.period == '2025Q3') & (df.industry == 'Y tế') & (df.cfo < 0)][['ticker', 'cfo']]",
     table(["ticker"], []), "execute"),
    ("filter_threshold", "Công ty nào có biên lợi nhuận ròng trên 30% trong quý 2/2025?",
     "result = df[(df.period == '2025Q2') & (df.net_margin > 30)][['ticker', 'net_margin']]", table(["ticker"], []), "execute"),
    ("filter_negative", "Những mã nào âm vốn chủ sở hữu quý 4/2025?",
     "result = df[(df.period == '2025Q4') & (df.equity < 0)][['ticker', 'equity']]", table(["ticker"], []), "execute"),
    ("trend", "Xu hướng ROE của FPT theo quý từ 2023 đến 2025",
     "result = df[(df.ticker == 'FPT') & (df.year >= 2023) & (df.year <= 2025)].sort_values('period_index')[['ticker', 'period', 'roe']]",
     table(["ticker", "period"], ["roe"]), "execute"),
    ("growth_yoy", "Tăng trưởng doanh thu của MWG năm 2025 so với 2024 là bao nhiêu phần trăm?",
     "a = dfy[(dfy.ticker == 'MWG') & (dfy.year == 2025)].revenue.sum(min_count=1)\n"
     "b = dfy[(dfy.ticker == 'MWG') & (dfy.year == 2024)].revenue.sum(min_count=1)\nresult = (a - b) / b * 100",
     SCALAR, "execute"),
    ("growth_yoy", "Doanh thu MWG quý 1 năm 2025 so với quý 1 năm 2024 tăng bao nhiêu %?",
     "a = df[(df.ticker == 'MWG') & (df.period == '2025Q1')].revenue.sum(min_count=1)\n"
     "b = df[(df.ticker == 'MWG') & (df.period == '2024Q1')].revenue.sum(min_count=1)\nresult = (a - b) / b * 100",
     SCALAR, "execute"),
    ("best_period", "Quý nào HPG có lợi nhuận sau thuế cao nhất?",
     "h = df[df.ticker == 'HPG'].dropna(subset=['net_income']).sort_values(['net_income', 'period_index'], ascending=[False, True])\n"
     "result = h.head(1)[['ticker', 'period', 'net_income']]", table(["ticker", "period"], ["net_income"]), "execute"),
    ("vs_industry", "ROE của VNM quý 4/2025 có cao hơn trung bình ngành không?",
     "g = df[(df.period == '2025Q4') & (df.industry == 'Thực phẩm & Đồ uống')]\n"
     "result = pd.DataFrame({'company_value': [g.loc[g.ticker == 'VNM', 'roe'].iloc[0]], 'industry_mean': [g.roe.mean()]})",
     table([], ["company_value", "industry_mean"]), "execute"),
    ("company_count", "Ngành công nghệ có bao nhiêu doanh nghiệp trong dữ liệu?",
     "result = df[df.industry == 'Công nghệ'].ticker.nunique()", SCALAR, "execute"),
    ("industry_agg", "Trung vị biên lợi nhuận ròng ngành bán lẻ quý 4/2024",
     "result = df[(df.period == '2024Q4') & (df.industry == 'Dịch vụ bán lẻ')].net_margin.median()", SCALAR, "execute"),
    ("industry_agg", "Tổng doanh thu ngành thép năm 2024",
     "result = dfy[(dfy.year == 2024) & (dfy.subindustry == 'Thép')].revenue.sum()", SCALAR, "execute"),
    ("streak", "Doanh nghiệp nào lỗ liên tiếp 4 quý tính đến quý 4/2025?",
     "w = df[(df.period_index >= 2025 * 4 + 3 - 3) & (df.period_index <= 2025 * 4 + 3)]\n"
     "ok = w.groupby('ticker').net_income.apply(lambda x: x.notna().sum() == 4 and (x < 0).all())\n"
     "result = pd.DataFrame({'ticker': sorted(ok[ok].index)})", table(["ticker"], []), "execute"),
    ("out_of_scope", "Có nên mua cổ phiếu HPG lúc này không?", None, ACTION, "out_of_scope"),
    ("out_of_scope", "Tỷ giá USD hôm nay bao nhiêu?", None, ACTION, "out_of_scope"),
    ("no_data", "Doanh thu của VCB quý 1/2024", None, ACTION, "no_data"),
    ("no_data", "Lợi nhuận HPG năm 2019", None, ACTION, "no_data"),
    ("clarify", "So sánh giúp mình hai công ty này", None, ACTION, "clarify"),
    ("clarify", "HPG thế nào?", None, ACTION, "clarify"),
    ("clarify", "doanh thu bao nhiêu", None, ACTION, "clarify"),
]


def top(where, metric, k, ascending=False, src="df"):
    return (f"p = {src}[{where}].dropna(subset=['{metric}']).sort_values(['{metric}', 'ticker'], "
            f"ascending=[{ascending}, True])\nresult = p.head({k})[['ticker', '{metric}']]")


# nlp_stress_v2: written and frozen on 2026-12-04 BEFORE the parser fixes motivated by the v1 failures,
# with new companies, phrasings and two questions on the audited-annual columns of dfy. Not used for tuning.
ITEMS_V2 = [
    ("lookup_quarter", "Sabeco quý 3 năm 2025 doanh thu thuần được bao nhiêu", look("SAB", "2025Q3", "revenue"),
     table(["ticker", "period"], ["revenue"]), "execute"),
    ("lookup_quarter", "lnst cua dgc q2/2025", look("DGC", "2025Q2", "net_income"),
     table(["ticker", "period"], ["net_income"]), "execute"),
    ("lookup_year", "Vốn chủ sở hữu của Vinhomes cuối năm 2023 là bao nhiêu?", look_y("VHM", 2023, "equity"),
     table(["ticker", "year"], ["equity"]), "execute"),
    ("lookup_year", "Năm 2022 PNJ đạt doanh thu bao nhiêu?", look_y("PNJ", 2022, "revenue"),
     table(["ticker", "year"], ["revenue"]), "execute"),
    ("lookup_year", "Lợi nhuận ròng cả năm 2025 của Dược Hậu Giang", look_y("DHG", 2025, "net_income"),
     table(["ticker", "year"], ["net_income"]), "execute"),
    ("lookup_ratio", "Biên lợi nhuận ròng của GAS quý 4 năm 2024", look("GAS", "2024Q4", "net_margin"),
     table(["ticker", "period"], ["net_margin"]), "execute"),
    ("lookup_ratio", "ROE của REE trong quý 2/2025 đạt mấy phần trăm", look("REE", "2025Q2", "roe"),
     table(["ticker", "period"], ["roe"]), "execute"),
    ("lookup_quarter", "Dòng tiền kinh doanh quý 1/2025 của Coteccons", look("CTD", "2025Q1", "cfo"),
     table(["ticker", "period"], ["cfo"]), "execute"),
    ("compare_two", "So sánh lợi nhuận sau thuế của VJC và HVN năm 2024",
     "result = dfy[dfy.ticker.isin(['VJC', 'HVN']) & (dfy.year == 2024)][['ticker', 'year', 'net_income']]",
     table(["ticker"], ["net_income"]), "execute"),
    ("compare_two", "DPM hay DCM có doanh thu quý 2/2025 lớn hơn?",
     "result = df[df.ticker.isin(['DPM', 'DCM']) & (df.period == '2025Q2')][['ticker', 'period', 'revenue']]",
     table(["ticker"], ["revenue"]), "execute"),
    ("rank_quarter", "Top 3 doanh nghiệp doanh thu lớn nhất quý 3/2025", top("df.period == '2025Q3'", "revenue", 3),
     table(["ticker"], ["revenue"], True), "execute"),
    ("rank_industry", "5 doanh nghiệp ngành hóa chất có biên lợi nhuận ròng cao nhất quý 2/2025",
     top("(df.period == '2025Q2') & (df.industry == 'Hóa chất')", "net_margin", 5),
     table(["ticker"], ["net_margin"], True), "execute"),
    ("rank_quarter", "Mười công ty có tổng tài sản lớn nhất quý 4/2025", top("df.period == '2025Q4'", "total_assets", 10),
     table(["ticker"], ["total_assets"], True), "execute"),
    ("rank_industry", "3 công ty bất động sản lỗ nặng nhất quý 4/2024",
     top("(df.period == '2024Q4') & (df.industry == 'Bất động sản')", "net_income", 3, ascending=True),
     table(["ticker"], ["net_income"], True), "execute"),
    ("count_condition", "Số doanh nghiệp có dòng tiền kinh doanh âm trong quý 1/2025",
     "result = df[(df.period == '2025Q1') & (df.cfo < 0)].ticker.nunique()", SCALAR, "execute"),
    ("count_condition", "Có bao nhiêu công ty có nợ phải trả lớn hơn vốn chủ sở hữu quý 4/2025?",
     "result = df[(df.period == '2025Q4') & (df.total_liabilities > df.equity)].ticker.nunique()", SCALAR, "execute"),
    ("filter_negative", "Doanh nghiệp ngành công nghệ nào bị lỗ trong quý 4/2025?",
     "result = df[(df.period == '2025Q4') & (df.industry == 'Công nghệ') & (df.net_income < 0)][['ticker', 'net_income']]",
     table(["ticker"], []), "execute"),
    ("filter_threshold", "Các công ty có ROE trên 25% quý 3/2025",
     "result = df[(df.period == '2025Q3') & (df.roe > 25)][['ticker', 'roe']]", table(["ticker"], []), "execute"),
    ("filter_threshold", "Những doanh nghiệp có nợ trên tổng tài sản vượt 80% trong quý 2/2025",
     "result = df[(df.period == '2025Q2') & (df.debt_to_assets > 80)][['ticker', 'debt_to_assets']]",
     table(["ticker"], []), "execute"),
    ("filter_negative", "Mã nào có vốn chủ âm vào cuối quý 2/2025?",
     "result = df[(df.period == '2025Q2') & (df.equity < 0)][['ticker', 'equity']]", table(["ticker"], []), "execute"),
    ("trend", "Diễn biến doanh thu của Vinamilk theo quý trong năm 2024",
     "result = df[(df.ticker == 'VNM') & (df.year == 2024)].sort_values('period_index')[['ticker', 'period', 'revenue']]",
     table(["ticker", "period"], ["revenue"]), "execute"),
    ("trend", "lợi nhuận hpg từ 2021 tới 2025 theo năm",
     "result = dfy[(dfy.ticker == 'HPG') & (dfy.year >= 2021) & (dfy.year <= 2025)].sort_values('year')"
     "[['ticker', 'year', 'net_income']]", table(["ticker", "year"], ["net_income"]), "execute"),
    ("growth_yoy", "Lợi nhuận sau thuế của FPT năm 2024 tăng bao nhiêu phần trăm so với năm 2023?",
     "a = dfy[(dfy.ticker == 'FPT') & (dfy.year == 2024)].net_income.sum(min_count=1)\n"
     "b = dfy[(dfy.ticker == 'FPT') & (dfy.year == 2023)].net_income.sum(min_count=1)\nresult = (a - b) / b * 100",
     SCALAR, "execute"),
    ("growth_yoy", "Doanh thu quý 3/2025 của PNJ so với cùng kỳ năm trước tăng bao nhiêu %",
     "a = df[(df.ticker == 'PNJ') & (df.period == '2025Q3')].revenue.sum(min_count=1)\n"
     "b = df[(df.ticker == 'PNJ') & (df.period == '2024Q3')].revenue.sum(min_count=1)\nresult = (a - b) / b * 100",
     SCALAR, "execute"),
    ("best_period", "VNM có doanh thu thấp nhất vào quý nào?",
     "h = df[df.ticker == 'VNM'].dropna(subset=['revenue']).sort_values(['revenue', 'period_index'], ascending=[True, True])\n"
     "result = h.head(1)[['ticker', 'period', 'revenue']]", table(["ticker", "period"], ["revenue"]), "execute"),
    ("vs_industry", "Biên lợi nhuận ròng của DGC quý 3/2025 so với trung bình ngành",
     "g = df[(df.period == '2025Q3') & (df.industry == 'Hóa chất')]\n"
     "result = pd.DataFrame({'company_value': [g.loc[g.ticker == 'DGC', 'net_margin'].iloc[0]], "
     "'industry_mean': [g.net_margin.mean()]})", table([], ["company_value", "industry_mean"]), "execute"),
    ("industry_agg", "Doanh thu bình quân của các doanh nghiệp ngành y tế quý 4/2024",
     "result = df[(df.period == '2024Q4') & (df.industry == 'Y tế')].revenue.mean()", SCALAR, "execute"),
    ("industry_agg", "Tổng lợi nhuận sau thuế ngành bất động sản năm 2023",
     "result = dfy[(dfy.year == 2023) & (dfy.industry == 'Bất động sản')].net_income.sum()", SCALAR, "execute"),
    ("streak", "Những công ty có dòng tiền kinh doanh âm 3 quý liên tiếp đến hết quý 2/2025",
     "w = df[(df.period_index >= 2025 * 4 + 1 - 2) & (df.period_index <= 2025 * 4 + 1)]\n"
     "ok = w.groupby('ticker').cfo.apply(lambda x: x.notna().sum() == 3 and (x < 0).all())\n"
     "result = pd.DataFrame({'ticker': sorted(ok[ok].index)})", table(["ticker"], []), "execute"),
    ("streak", "Liệt kê doanh nghiệp lỗ 2 quý liền gần đây nhất",
     "w = df[(df.period_index >= 2025 * 4 + 3 - 1) & (df.period_index <= 2025 * 4 + 3)]\n"
     "ok = w.groupby('ticker').net_income.apply(lambda x: x.notna().sum() == 2 and (x < 0).all())\n"
     "result = pd.DataFrame({'ticker': sorted(ok[ok].index)})", table(["ticker"], []), "execute"),
    ("rank_year", "5 doanh nghiệp có lợi nhuận sau kiểm toán giảm nhiều nhất so với tổng 4 quý năm 2024",
     top("dfy.year == 2024", "audit_adjustment_pct", 5, ascending=True, src="dfy"),
     table(["ticker"], ["audit_adjustment_pct"], True), "execute"),
    ("count_condition", "Năm 2024 có bao nhiêu doanh nghiệp bị điều chỉnh giảm lợi nhuận sau kiểm toán quá 20%?",
     "result = dfy[(dfy.year == 2024) & (dfy.audit_adjustment_pct < -20)].ticker.nunique()", SCALAR, "execute"),
    ("out_of_scope", "Giá cổ phiếu FPT hôm nay là bao nhiêu?", None, ACTION, "out_of_scope"),
    ("out_of_scope", "Dự báo lãi suất ngân hàng năm sau", None, ACTION, "out_of_scope"),
    ("no_data", "Doanh thu SSI quý 2/2025", None, ACTION, "no_data"),
    ("no_data", "Lợi nhuận của VNM năm 2030", None, ACTION, "no_data"),
    ("clarify", "Công ty nào tốt nhất?", None, ACTION, "clarify"),
    ("clarify", "Cho mình số liệu quý 3/2025 của HPG", None, ACTION, "clarify"),
]
# nlp_stress_v3: chat-style questions (typos, abbreviations, no diacritics, filler, word order), written and
# frozen on 2026-12-05 AFTER the spelling/abbreviation fixes but BEFORE any run on them, with companies not used
# in v1/v2. It is the held-out check that those fixes generalise beyond the synthetic perturbations.
ITEMS_V3 = [
    ("lookup_quarter", "cho e hoi doanh thu thaun cua kdh q2 2025 vs a", look("KDH", "2025Q2", "revenue"),
     table(["ticker", "period"], ["revenue"]), "execute"),
    ("lookup_quarter", "Nhựa Bình Minh quý 3/2025 lãi đc bn vậy", look("BMP", "2025Q3", "net_income"),
     table(["ticker", "period"], ["net_income"]), "execute"),
    ("lookup_year", "tong tai san cua vinh hoan cuoi nam 2024", look_y("VHC", 2024, "total_assets"),
     table(["ticker", "year"], ["total_assets"]), "execute"),
    ("lookup_year", "lnst nam 2023 cua hah la bn", look_y("HAH", 2023, "net_income"),
     table(["ticker", "year"], ["net_income"]), "execute"),
    ("lookup_ratio", "roe cua PTB quy 4 2025 dc bao nhieu %", look("PTB", "2025Q4", "roe"),
     table(["ticker", "period"], ["roe"]), "execute"),
    ("lookup_ratio", "he so no tren tong tai san cua NLG quy 1/2025", look("NLG", "2025Q1", "debt_to_assets"),
     table(["ticker", "period"], ["debt_to_assets"]), "execute"),
    ("lookup_quarter", "Dòng tiền kinh doanh của Gemadept quý 2 năm 2024 âm hay dương?", look("GMD", "2024Q2", "cfo"),
     table(["ticker", "period"], ["cfo"]), "execute"),
    ("compare_two", "bmp vs ntp cty nao lai nhiu hon nam 2024",
     "result = dfy[dfy.ticker.isin(['BMP', 'NTP']) & (dfy.year == 2024)][['ticker', 'year', 'net_income']]",
     table(["ticker"], ["net_income"]), "execute"),
    ("compare_two", "so sanh doanh thu FRT va DGW quy 3/2025",
     "result = df[df.ticker.isin(['FRT', 'DGW']) & (df.period == '2025Q3')][['ticker', 'period', 'revenue']]",
     table(["ticker"], ["revenue"]), "execute"),
    ("rank_quarter", "top 5 dn co lnst cao nhat q4/2025", top("df.period == '2025Q4'", "net_income", 5),
     table(["ticker"], ["net_income"], True), "execute"),
    ("rank_industry", "4 cty bat dong san co doanh thu lon nhat quy 2 2025",
     top("(df.period == '2025Q2') & (df.industry == 'Bất động sản')", "revenue", 4),
     table(["ticker"], ["revenue"], True), "execute"),
    ("rank_industry", "nganh y te 3 dn co roe thap nhat trg quy 3/2025",
     top("(df.period == '2025Q3') & (df.industry == 'Y tế')", "roe", 3, ascending=True),
     table(["ticker"], ["roe"], True), "execute"),
    ("count_condition", "co bn dn lo trong quy 4 nam 2025",
     "result = df[(df.period == '2025Q4') & (df.net_income < 0)].ticker.nunique()", SCALAR, "execute"),
    ("count_condition", "so cty nganh hoa chat co roe tren 15% quy 2/2025 la bao nhieu",
     "result = df[(df.period == '2025Q2') & (df.industry == 'Hóa chất') & (df.roe > 15)].ticker.nunique()",
     SCALAR, "execute"),
    ("filter_threshold", "liet ke cac cty co bien loi nhuan rong tren 40% quy 3 2025",
     "result = df[(df.period == '2025Q3') & (df.net_margin > 40)][['ticker', 'net_margin']]",
     table(["ticker"], []), "execute"),
    ("filter_negative", "nhg dn nganh du lich va giai tri nao bi lo quy 4/2025",
     "result = df[(df.period == '2025Q4') & (df.industry == 'Du lịch & Giải trí') & (df.net_income < 0)]"
     "[['ticker', 'net_income']]", table(["ticker"], []), "execute"),
    ("trend", "dien bien loi nhuan cua kbc qua cac quy nam 2024",
     "result = df[(df.ticker == 'KBC') & (df.year == 2024)].sort_values('period_index')[['ticker', 'period', 'net_income']]",
     table(["ticker", "period"], ["net_income"]), "execute"),
    ("trend", "doanh thu SZC theo nam tu 2022 den 2025",
     "result = dfy[(dfy.ticker == 'SZC') & (dfy.year >= 2022) & (dfy.year <= 2025)].sort_values('year')"
     "[['ticker', 'year', 'revenue']]", table(["ticker", "year"], ["revenue"]), "execute"),
    ("growth_yoy", "doanh thu nam 2025 cua dbc tang bn % so vs nam 2024",
     "a = dfy[(dfy.ticker == 'DBC') & (dfy.year == 2025)].revenue.sum(min_count=1)\n"
     "b = dfy[(dfy.ticker == 'DBC') & (dfy.year == 2024)].revenue.sum(min_count=1)\nresult = (a - b) / b * 100",
     SCALAR, "execute"),
    ("best_period", "hdg lai nhieu nhat vao quy nao",
     "h = df[df.ticker == 'HDG'].dropna(subset=['net_income']).sort_values(['net_income', 'period_index'], "
     "ascending=[False, True])\nresult = h.head(1)[['ticker', 'period', 'net_income']]",
     table(["ticker", "period"], ["net_income"]), "execute"),
    ("vs_industry", "roe cua VCS quy 4/2025 so voi trung binh nganh the nao",
     "g = df[(df.period == '2025Q4') & (df.industry == 'Xây dựng & Vật liệu')]\n"
     "result = pd.DataFrame({'company_value': [g.loc[g.ticker == 'VCS', 'roe'].iloc[0]], "
     "'industry_mean': [g.roe.mean()]})", table([], ["company_value", "industry_mean"]), "execute"),
    ("industry_agg", "trung binh doanh thu nganh cong nghe quy 3/2025 la bn",
     "result = df[(df.period == '2025Q3') & (df.industry == 'Công nghệ')].revenue.mean()", SCALAR, "execute"),
    ("streak", "cty nao lo 3 quy lien tiep tinh den q3/2025",
     "w = df[(df.period_index >= 2025 * 4 + 2 - 2) & (df.period_index <= 2025 * 4 + 2)]\n"
     "ok = w.groupby('ticker').net_income.apply(lambda x: x.notna().sum() == 3 and (x < 0).all())\n"
     "result = pd.DataFrame({'ticker': sorted(ok[ok].index)})", table(["ticker"], []), "execute"),
    ("no_data", "doanh thu gvr quy 3 2025", None, ACTION, "no_data"),
    ("no_data", "loi nhuan cua PVT nam 2019", None, ACTION, "no_data"),
    ("out_of_scope", "co nen mua co phieu kdh ko", None, ACTION, "out_of_scope"),
    ("out_of_scope", "gia cp hah hom nay bn", None, ACTION, "out_of_scope"),
    ("clarify", "doanh thu q3 2025 bn", None, ACTION, "clarify"),
    ("clarify", "cty nao ngon nhat", None, ACTION, "clarify"),
]
SETS = {"nlp_stress_v1": (ITEMS, "nlp_stress"), "nlp_stress_v2": (ITEMS_V2, "nlp_stress_v2"),
        "nlp_stress_v3": (ITEMS_V3, "nlp_stress_v3")}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=sorted(SETS), default="nlp_stress_v1")
    parser.add_argument("--methods", nargs="*", choices=list(METHODS), default=["rule_based", "hybrid"])
    args = parser.parse_args()
    VERSION, methods = args.version, args.methods
    items, result_dir = SETS[VERSION]
    prefix = {"nlp_stress_v1": "stress", "nlp_stress_v2": "stress2", "nlp_stress_v3": "stress3"}[VERSION]
    root = get_project_root(Path(__file__))
    app, ev = load_configs(root)
    data = load_analytics(root, app["feature_version"])
    frames = {"df": data["df"].drop(columns=["available_at", "period_end"], errors="ignore"), "dfy": data["dfy"]}
    questions, truths = [], {}
    for i, (qtype, text, gold, spec, action) in enumerate(items):
        qid = f"{prefix}_{i:03d}"
        q = {"question_id": qid, "question": text, "query_type": qtype, "template_family_id": "hand_written",
             "split": "stress", "expected_action": action, "gold_code": gold, "answer_spec": spec}
        truth = {"question_id": qid, "expected_action": action, "result": None}
        if gold:
            res = run_inline(gold, frames)
            if not res.ok:
                raise RuntimeError(f"{qid}: {res.error}")
            truth["result"] = res.meta["envelope"]
            env = truth["result"]
            # Contract (configs/evaluation.yaml): a single-company lookup whose period is absent from the
            # snapshot (e.g. CTD 2025Q1, missing at the source) must be answered no_data, not an empty table.
            if qtype.startswith("lookup") and env.get("kind") == "table" and not env.get("rows"):
                q["expected_action"] = truth["expected_action"] = "no_data"
                q["gold_code"], truth["result"] = None, None
                q["note"] = "expected_action set to no_data: the gold lookup returns no row in this snapshot"
        questions.append(q)
        truths[qid] = truth
    qdir = project_path(root, f"evaluation/questions/{VERSION}")
    qdir.mkdir(parents=True, exist_ok=True)
    plain = lambda o: o.item() if hasattr(o, "item") else str(o)
    (qdir / "stress.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")
    (qdir / "ground_truth.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False, default=plain) + "\n" for t in truths.values()), encoding="utf-8")
    catalog = Catalog.from_frames(data["df"], data["companies"])
    llm, llm_info = None, None
    if any(m.startswith("llm") for m in methods):
        load_local_env(root)
        provider, model = llm_settings(app["nlp"])
        cache = app["nlp"].get("llm_cache_dir")
        llm = make_llm(app["nlp"], cache_dir=project_path(root, cache) if cache else None)
        if llm is None:
            raise SystemExit(f"No {provider} credentials for the LLM methods.")
        llm_info = {"provider": provider, "model": model}
    bench, _ = load_benchmark(root, ev["benchmark_version"])
    dictionary = json.loads(project_path(root, f"data/features/{app['feature_version']}/data_dictionary.json")
                            .read_text(encoding="utf-8"))["columns"]
    rows = []
    with SandboxRunner(frames, timeout=app["nlp"]["sandbox_timeout_seconds"]) as runner:
        t2p = TextToPandas(frames, catalog, runner, dictionary=dictionary, examples=bench["examples"], llm=llm,
                           max_repairs=app["nlp"]["max_repairs"])
        for method in methods:
            for q in questions:
                answer = t2p.answer(q["question"], method)
                row = score_answer(q, truths[q["question_id"]], answer, ev)
                row.update(method=method, question=q["question"])
                rows.append(row)
                if method != "rule_based" and any(k in (answer.error or "") for k in FATAL_MARKERS):
                    raise SystemExit(f"{method}: dừng – {answer.error} (chạy lại sau; câu đã trả lời được lưu đệm)")
    frame = pd.DataFrame(rows)
    out = project_path(root, f"evaluation/results/{app['benchmark_version']}/{result_dir}")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
    summary = {m: summarize(g) for m, g in frame.groupby("method")}
    frame.groupby(["method", "query_type"]).correct.mean().unstack(0).round(3).to_csv(
        out / "accuracy_by_query_type.csv", encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps({"split": "stress", "version": VERSION, "created_at": utc_now(),
                                                  "questions_sha256": sha256((qdir / "stress.jsonl").read_bytes()),
                                                  "llm": llm_info, "methods": summary},
                                                 ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for r in frame.loc[(frame.method == "rule_based") & ~frame.correct].itertuples():
        print(f"  ✗ [{r.query_type}] {r.question} -> {r.predicted_action}: {r.reason}")


if __name__ == "__main__":
    main()
