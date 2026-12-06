"""Step 10: one service that answers questions, routes risk questions and returns evidence.

The web app and notebook 10 import this class; chatting never re-runs notebooks or training.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from ..data.features import load_analytics
from ..execution.runner import SandboxRunner, encode_value
from ..explanation.formatter import ROLE_TEXT, chart_hint, factor_text, narrate, risk_level, vn_number
from ..mining.encode import token_meaning
from ..mining.miner import pattern_text
from ..nlp.generator import METHODS, TextToPandas
from ..nlp.llm import llm_settings, load_local_env, make_llm
from ..nlp.schema_linking.catalog import Catalog
from ..nlp.semantic_parser import parse
from ..utils.paths import project_path


ANNUAL_CARD_COLUMNS = ["year", "annual_source", "quarters_reported", "revenue", "net_income", "net_income_quarter_sum",
                       "audit_adjustment_pct", "cfo", "roe", "debt_to_assets"]


@dataclass
class RiskStore:
    scores: pd.DataFrame | None
    registry: dict | None
    selected: dict | None
    config: dict | None

    @property
    def ready(self) -> bool:
        return self.scores is not None and len(self.scores) > 0


def _json_or_none(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


class FinancialAssistant:
    def __init__(self, root: Path, config: dict, *, start_sandbox: bool = True):
        self.root, self.config = Path(root), config
        data = load_analytics(root, config["feature_version"])
        self.df, self.dfy, self.companies = data["df"], data["dfy"], data["companies"]
        self.catalog = Catalog.from_frames(self.df, self.companies)
        dictionary = _json_or_none(project_path(root, f"data/features/{config['feature_version']}/data_dictionary.json"))
        self.dictionary = (dictionary or {}).get("columns", {})
        frames = {"df": self.df.drop(columns=["available_at", "period_end"], errors="ignore"), "dfy": self.dfy}
        self.runner = SandboxRunner(frames, timeout=config["nlp"]["sandbox_timeout_seconds"])
        if start_sandbox:
            self.runner.start()
        examples_path = project_path(root, f"evaluation/questions/{config['benchmark_version']}/examples.jsonl")
        examples = ([json.loads(l) for l in examples_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                    if examples_path.is_file() else [])
        load_local_env(root)                     # git-ignored .env with GEMINI_API_KEYS etc.
        self.llm_provider, self.llm_model = llm_settings(config["nlp"])
        cache = config["nlp"].get("llm_cache_dir")
        llm = make_llm(config["nlp"], cache_dir=project_path(root, cache) if cache else None)
        self.llm_available = llm is not None
        self.nlp = TextToPandas(frames, self.catalog, self.runner, dictionary=self.dictionary, examples=examples,
                                llm=llm, max_repairs=config["nlp"]["max_repairs"])
        self.risk = self._load_risk()

    @classmethod
    def from_config(cls, path, **kwargs) -> "FinancialAssistant":
        path = Path(path).resolve()
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        from ..utils.paths import get_project_root
        return cls(get_project_root(path), config, **kwargs)

    def close(self):
        self.runner.close()

    # ------------------------------------------------------------------ risk store
    def _load_risk(self) -> RiskStore:
        rc_path = project_path(self.root, self.config["risk_config"])
        rc = yaml.safe_load(rc_path.read_text(encoding="utf-8"))
        base = project_path(self.root, f"data/features/{rc['feature_version']}/risk/{rc['risk_version']}")
        scores = pd.read_parquet(base / "scores.parquet") if (base / "scores.parquet").is_file() else None
        manifests = project_path(self.root, f"artifacts/manifests/{rc['risk_version']}")
        return RiskStore(scores, _json_or_none(manifests / "comparison_registry.json"),
                         _json_or_none(manifests / "selected_model.json"), rc)

    def risk_card(self, ticker: str) -> dict | None:
        if not self.risk.ready:
            return None
        rows = self.risk.scores.loc[self.risk.scores.ticker.eq(ticker)].sort_values("decision_at")
        if rows.empty:
            return None
        latest = rows.iloc[-1]
        level, tone = risk_level(latest.score, latest.threshold)
        tokens = json.loads(latest.tokens)
        return {
            "ticker": ticker, "score": float(latest.score), "threshold": float(latest.threshold),
            "alert": bool(latest.alert), "level": level, "tone": tone, "method_id": latest.method_id,
            "window_end_period": latest.window_end_period, "target_period": latest.target_period,
            "decision_at": str(latest.decision_at.date()), "target_period_end": str((latest.target_period_end - pd.Timedelta(days=1)).date()),
            "lead_days": int(latest.lead_days_to_target_end), "split": latest.split, "score_basis": latest.score_basis,
            "label": None if pd.isna(latest.y) else int(latest.y),
            "tokens": [{"token": t, "meaning": token_meaning(t)} for t in tokens],
            "factors": json.loads(latest.top_factors), "patterns": json.loads(latest.matched_patterns),
            "history": [{"window_end_period": r.window_end_period, "target_period": r.target_period,
                         "score": float(r.score), "alert": bool(r.alert), "label": None if pd.isna(r.y) else int(r.y),
                         "split": r.split} for r in rows.itertuples()],
            "protocol": "Cảnh báo trước khi quý đích kết thúc; ngày khả dụng là ước tính theo hạn công bố (proxy), "
                        "kết quả là backtest hồi cứu, không phải xác suất đã hiệu chỉnh.",
        }

    def risk_ranking(self, industry=None, split="inference", top=None, excluded_tickers=None) -> pd.DataFrame:
        if not self.risk.ready:
            return pd.DataFrame()
        s = self.risk.scores
        if excluded_tickers:
            s = s.loc[~s.ticker.isin(excluded_tickers)]
        if split == "latest":
            s = s.sort_values("decision_at").groupby("ticker").tail(1)
        else:
            s = s.loc[s.split.eq(split)]
        if industry:
            field, value = industry if isinstance(industry, (tuple, list)) else ("industry", industry)
            tickers = set(self.df.loc[self.df[field].eq(value), "ticker"])
            s = s.loc[s.ticker.isin(tickers)]
        s = s.merge(self.companies[["ticker", "short_name"]], on="ticker", how="left")
        s = s.sort_values(["score", "ticker"], ascending=[False, True])
        return s.head(top) if top else s

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, method: str | None = None) -> dict:
        started = time.perf_counter()
        method = method or self.config["nlp"]["default_method"]
        if method not in METHODS:
            method = "rule_based"
        if method != "rule_based" and not self.llm_available:
            method = "rule_based" if method != "hybrid" else "hybrid"
        frame = parse(question, self.catalog)
        if frame.intent in ("risk", "risk_explain") and frame.action == "execute":
            return self._ask_risk(question, frame, started)
        answer = self.nlp.answer(question, method)
        value = answer.value
        payload = {
            "question": question, "type": "knowledge" if answer.action == "explain" else "analytics", "action": answer.action, "method": method,
            "source": answer.source, "understood": answer.understood, "frame": answer.frame, "code": answer.code,
            "assumptions": answer.assumptions, "message": answer.message, "error": answer.error,
            "attempts": answer.attempts, "llm_tokens": answer.llm_input_tokens + answer.llm_output_tokens,
            "result": encode_value(value) if value is not None else None,
            "explanation": answer.explanation if answer.action == "explain" else narrate(answer.frame, value, answer.understood) if answer.action == "execute" else None,
            "chart": chart_hint(answer.frame, value) if answer.action == "execute" else None,
            "provenance": ({"data": "Từ điển chỉ số tài chính và quy ước tính của dự án.",
                            "industry": "Phần giải thích khái niệm không khẳng định số liệu của một doanh nghiệp.",
                            "companies": []} if answer.action == "explain" else self._provenance(answer.frame)),
        }
        if answer.action == "error":
            payload["message"] = "Không thực thi được truy vấn. " + (answer.error or "")
        period_kind = ((answer.frame or {}).get("period") or {}).get("kind")
        if answer.action == "no_data" and period_kind == "year":
            payload["message"] = (payload.get("message") or "") + (
                " Lưu ý: số liệu năm lấy từ BCTC năm (ưu tiên bản kiểm toán); nếu nguồn không có BCTC năm thì "
                "chỉ tính khi doanh nghiệp có đủ 4 quý báo cáo trong năm đó.")
        if answer.action == "execute" and period_kind == "year":
            note = self._annual_coverage_note(answer.frame)
            if note:
                payload["assumptions"] = list(payload["assumptions"] or []) + [note]
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return payload

    def _annual_coverage_note(self, frame: dict) -> str | None:
        """Cross-company annual answers silently drop firms without the annual figure: say how many."""
        if frame.get("tickers") and len(frame["tickers"]) <= 2:
            return None
        year = (frame.get("period") or {}).get("year")
        rows = self.dfy.loc[self.dfy.year.eq(year)]
        if frame.get("excluded_tickers"):
            rows = rows.loc[~rows.ticker.isin(frame["excluded_tickers"])]
        scope = "toàn thị trường"
        if frame.get("industry"):
            fieldname, value = frame["industry"]
            rows = rows.loc[rows[fieldname].eq(value)]
            scope = f"ngành {value}"
        metrics = [m for m in (frame.get("metrics") or []) if m in rows.columns] or ["net_income"]
        if rows.empty:
            return None
        has = rows[metrics].notna().all(axis=1)
        complete = int(has.sum())
        if complete == len(rows):
            return None
        label = ", ".join(metrics)
        if any(m.startswith("audit_adjustment") for m in metrics):
            return (f"Độ phủ: {complete}/{len(rows)} doanh nghiệp {scope} có chênh lệch LNST sau kiểm toán năm {year}: "
                    "chỉ tính được khi có cả BCTC năm đã kiểm toán và đủ 4 báo cáo quý cùng cơ sở hợp nhất/riêng lẻ.")
        audited = int((has & rows.get("audited", pd.Series(False, index=rows.index)).fillna(False).astype(bool)).sum())
        return (f"Độ phủ: {complete}/{len(rows)} doanh nghiệp {scope} có số liệu năm {year} cho {label} "
                f"({audited} từ BCTC năm đã kiểm toán, còn lại cộng đủ 4 quý); doanh nghiệp thiếu cả BCTC năm lẫn "
                f"một quý trong snapshot nguồn bị loại khỏi xếp hạng/tổng hợp.")

    def _provenance(self, frame) -> dict:
        tickers = (frame or {}).get("tickers") or []
        return {
            "data": f"Báo cáo tài chính quý từ CafeF, chuẩn hóa bước 02 ({self.config['feature_version']}); "
                    "đơn vị tỷ đồng; nhãn kỳ theo nguồn (giả định quý dương lịch).",
            "industry": "Phân ngành ICB hiện hành từ VNDirect (không phải lịch sử ngành).",
            "companies": [{"ticker": t, "name": self.catalog.names.get(t), "industry": self.catalog.ticker_industry.get(t)}
                          for t in tickers],
        }

    def _ask_risk(self, question, frame, started) -> dict:
        base = {"question": question, "type": "risk", "action": "execute", "method": "risk_model",
                "frame": frame.to_dict(), "code": "", "assumptions": [], "error": None}
        if not self.risk.ready:
            return {**base, "action": "not_configured", "message": "Chức năng cảnh báo chưa được huấn luyện (chạy bước 06–08).",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        if frame.tickers:
            cards = [c for c in (self.risk_card(t) for t in frame.tickers) if c]
            lines = []
            for c in cards:
                lines.append(f"{c['ticker']}: điểm rủi ro {vn_number(c['score'], 3)} (ngưỡng {vn_number(c['threshold'], 3)}) "
                             f"→ mức {c['level']} cho {c['target_period']} (quyết định {c['decision_at']}, "
                             f"trước cuối quý {c['lead_days']} ngày).")
                if c["split"] != "inference":
                    lines.append(f"  Đây là điểm gần nhất tính được: các quý sau {c['window_end_period']} thiếu dữ liệu "
                                 "cho đủ 4 quý liên tiếp.")
                states = ", ".join(f"{t['token']} ({t['meaning']})" for t in c["tokens"])
                lines.append(f"  Chuỗi trạng thái 4 quý: {states}.")
                drivers = [f for f in c["factors"] if f["contribution"] > 0][:3]
                if drivers:
                    lines.append("  Yếu tố đẩy điểm lên: " + "; ".join(
                        f"{factor_text(f['feature'])} (+{vn_number(f['contribution'], 2)})" for f in drivers) + ".")
                if c["patterns"]:
                    p = c["patterns"][0]
                    lines.append(f"  Mẫu tuần tự khớp: {pattern_text(p['pattern'])} (GR {vn_number(p['growth_rate'], 1) if p['growth_rate'] else '∞'}).")
            code = ("# Điểm rủi ro lấy từ mô hình đã lưu (bước 08), không sinh bởi LLM\n"
                    f"scores = risk_scores[risk_scores.ticker.isin({frame.tickers!r})].sort_values('decision_at').groupby('ticker').tail(1)")
            table = pd.DataFrame([{k: c[k] for k in ("ticker", "score", "threshold", "level", "window_end_period",
                                                     "target_period", "decision_at")} for c in cards])
            return {**base, "understood": f"Cảnh báo rủi ro cho {', '.join(frame.tickers)}", "cards": cards,
                    "code": code, "result": encode_value(table) if len(table) else None,
                    "explanation": "\n".join(lines) or "Chưa đủ dữ liệu 4 quý liên tiếp để chấm điểm.",
                    "message": None if cards else "Chưa đủ dữ liệu 4 quý liên tiếp cho doanh nghiệp này.",
                    "provenance": self._provenance(frame.to_dict()),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        ranking = self.risk_ranking(frame.industry, split="inference", top=frame.k or 10,
                                    excluded_tickers=frame.excluded_tickers)
        cols = ["ticker", "short_name", "industry", "score", "alert", "window_end_period", "target_period"]
        table = ranking[cols] if len(ranking) else pd.DataFrame(columns=cols)
        scope = f"ngành {frame.industry[1]}" if frame.industry else "toàn thị trường"
        if frame.excluded_tickers:
            scope += "; loại trừ " + ", ".join(frame.excluded_tickers)
        explanation = (f"Top {len(table)} doanh nghiệp ({scope}) có điểm rủi ro cao nhất cho {table.target_period.iloc[0]} "
                       f"(dữ liệu đến {table.window_end_period.iloc[0]}). {int(table.alert.sum())} mã vượt ngưỡng cảnh báo."
                       if len(table) else "Không có doanh nghiệp đủ dữ liệu.")
        code = ("# Xếp hạng điểm rủi ro mới nhất (tập suy luận, nhãn chưa biết)\n"
                f"result = risk_scores[risk_scores.split == 'inference']" +
                (f"[lambda d: ~d.ticker.isin({frame.excluded_tickers!r})]" if frame.excluded_tickers else "") +
                (f"[lambda d: d.industry == {frame.industry[1]!r}]" if frame.industry else "") +
                f".sort_values('score', ascending=False).head({frame.k or 10})")
        return {**base, "understood": f"Xếp hạng cảnh báo rủi ro – {scope}", "code": code,
                "result": encode_value(table.reset_index(drop=True)), "explanation": explanation,
                "chart": {"type": "bar", "x": "ticker", "y": ["score"], "unit": "điểm", "title": "Điểm rủi ro"},
                "message": None, "provenance": self._provenance(frame.to_dict()),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1)}

    # ------------------------------------------------------------------ dashboard data
    def company_profile(self, ticker: str) -> dict | None:
        ticker = ticker.upper()
        info = self.companies.loc[self.companies.ticker.eq(ticker)]
        if info.empty:
            return None
        rows = self.df.loc[self.df.ticker.eq(ticker)].sort_values("period_index")
        cols = ["period", "revenue", "net_income", "cfo", "cfi", "cff", "total_assets", "total_liabilities", "equity",
                "net_margin", "roa", "roe", "debt_to_assets", "revenue_yoy", "net_income_yoy", "balance_status"]
        record = info.iloc[0].to_dict()
        peers = self.df.loc[self.df.industry.eq(record["industry"]) & self.df.period.eq(self.catalog.latest_period)]
        return {
            "company": {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in record.items()},
            "role_text": ROLE_TEXT.get(record["sample_role"], record["sample_role"]),
            "series": encode_value(rows[cols].reset_index(drop=True)),
            "annual": encode_value(self.dfy.loc[self.dfy.ticker.eq(ticker),
                                                [c for c in ANNUAL_CARD_COLUMNS if c in self.dfy.columns]]
                                   .sort_values("year", ascending=False).reset_index(drop=True)),
            "industry_latest": {"period": self.catalog.latest_period, "companies": int(peers.ticker.nunique()),
                                "median_net_margin": _f(peers.net_margin.median()),
                                "median_debt_to_assets": _f(peers.debt_to_assets.median()),
                                "median_roe": _f(peers.roe.median())},
            "risk": self.risk_card(ticker),
        }

    def overview(self) -> dict:
        df = self.df
        latest = self.catalog.latest_period
        cur = df.loc[df.period.eq(latest)]
        by_period = (df.groupby("period").agg(companies=("ticker", "nunique"), loss_rate=("is_loss", "mean"),
                                              neg_cfo_rate=("negative_cfo", "mean"),
                                              adverse_rate=("net_income", lambda s: np.nan))
                     .reset_index())
        adverse = df.assign(adv=(df.net_income < 0) & (df.cfo < 0)).groupby("period").adv.mean()
        by_period["adverse_rate"] = by_period.period.map(adverse)
        by_industry = (cur.groupby("industry").agg(companies=("ticker", "nunique"), revenue=("revenue", "sum"),
                                                  net_income=("net_income", "sum"),
                                                  median_margin=("net_margin", "median"),
                                                  median_debt=("debt_to_assets", "median"),
                                                  loss_rate=("is_loss", "mean"))
                       .reset_index().sort_values("revenue", ascending=False))
        risk = None
        if self.risk.ready:
            inf = self.risk.scores.loc[self.risk.scores.split.eq("inference")]
            risk = {"target_period": inf.target_period.max() if len(inf) else None,
                    "scored": int(len(inf)), "alerts": int(inf.alert.sum()),
                    "selected": self.risk.selected, "threshold": float(inf.threshold.iloc[0]) if len(inf) else None}
        roles = self.companies.sample_role.value_counts().to_dict()
        return {
            "companies": int(df.ticker.nunique()), "company_quarters": int(len(df)), "industries": int(df.industry.nunique()),
            "periods": [df.period.min(), df.period.max()], "latest_period": latest, "roles": roles,
            "by_period": encode_value(by_period), "by_industry": encode_value(by_industry), "risk": risk,
            "llm_available": self.llm_available, "llm_provider": self.llm_provider,
            "versions": {"features": self.config["feature_version"],
                                                              "risk": self.risk.config["risk_version"] if self.risk.config else None},
        }

    def search(self, q: str, limit=12) -> list[dict]:
        from ..nlp.terms import fold
        key = fold(q)
        c = self.companies
        hit = c.loc[c.ticker.str.lower().str.startswith(key) | c.short_name.fillna("").map(fold).str.contains(key, regex=False)
                    | c.company_name.fillna("").map(fold).str.contains(key, regex=False)]
        return hit.head(limit)[["ticker", "short_name", "industry", "floor", "sample_role"]].to_dict("records")


def _f(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
