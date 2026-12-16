"""Web app (step 10): FastAPI backend + static single-page UI.

Run:  python app/server.py            (or)  uvicorn app.server:app --port 8000
It only reads frozen artifacts from steps 03-09; it never trains or re-collects data.
"""

from contextlib import asynccontextmanager
from functools import wraps
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from financial_assistant.assistant.service import FinancialAssistant  # noqa: E402
from financial_assistant.assistant.conversation import ConversationalAssistant, ConversationStore, ConversationCapacityError  # noqa: E402
from financial_assistant.execution.runner import encode_value  # noqa: E402
from financial_assistant.mining.encode import token_meaning  # noqa: E402
from financial_assistant.nlp.generator import METHODS  # noqa: E402
from financial_assistant.nlp.terms import METRICS  # noqa: E402

CONFIG_PATH = Path(os.environ.get("FA_APP_CONFIG", ROOT / "configs" / "app.yaml"))
STATIC = Path(__file__).resolve().parent / "static"
STATE: dict = {}

METHOD_TEXT = {
    "rule_based": "Luật + schema linking (không dùng LLM)",
    "llm_schema": "LLM + schema",
    "llm_dict": "LLM + schema + từ điển dữ liệu",
    "llm_full": "LLM + schema + từ điển + ví dụ + tự sửa lỗi",
    "hybrid": "Lai: luật trước, LLM khi luật không chắc chắn",
}

SUGGESTIONS = [
    {"group": "Hiểu chỉ số", "items": ["Giải thích các chỉ số tài chính", "ROA và ROE khác nhau thế nào?",
                                        "CFO âm có ý nghĩa gì?"]},
    {"group": "Tra cứu", "items": ["Doanh thu của HPG quý 3 năm 2024 là bao nhiêu?",
                                     "ROE của FPT năm 2024", "Biên lợi nhuận ròng mới nhất của VNM"]},
    {"group": "So sánh & xếp hạng", "items": ["So sánh lợi nhuận ròng của HPG và HSG năm 2024",
                                              "Top 10 doanh nghiệp có doanh thu cao nhất quý 4/2024",
                                              "5 công ty ngành thép có ROA thấp nhất năm 2024"]},
    {"group": "Lọc & xu hướng", "items": ["Những công ty có dòng tiền hoạt động kinh doanh âm quý 2/2025",
                                          "Công ty nào lỗ 3 quý liên tiếp?",
                                          "Xu hướng doanh thu của MWG từ 2021 đến 2025",
                                          "Tăng trưởng lợi nhuận của DGC năm 2024 so với 2023"]},
    {"group": "Ngành", "items": ["Tỷ lệ nợ trên tài sản trung bình ngành bất động sản quý 4/2024",
                                 "ROE của HPG so với trung bình ngành"]},
    {"group": "Cảnh báo sớm", "items": ["Doanh nghiệp nào có rủi ro cao nhất quý tới?",
                                        "Rủi ro tài chính của HAG thế nào?",
                                        "Vì sao NVL bị cảnh báo?"]},
]


def _clean(obj):
    """Make any payload JSON-safe: numpy scalars -> Python, NaN/inf -> None, timestamps -> ISO strings."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if obj is pd.NaT:
        return None
    return obj


class SafeJSON(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(_clean(content), ensure_ascii=False, allow_nan=False).encode("utf-8")


def safe(fn):
    """Return SafeJSON from plain dict results (FastAPI's encoder rejects numpy scalars)."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        return result if isinstance(result, Response) else SafeJSON(result)
    return wrapper


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _csv(path: Path):
    if not path.is_file():
        return None
    return encode_value(pd.read_csv(path))


@asynccontextmanager
async def lifespan(_app):
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    STATE["config"] = config
    STATE["assistant"] = FinancialAssistant(ROOT, config)
    settings = config.get("conversation", {})
    STATE["conversation"] = ConversationalAssistant(STATE["assistant"], store=ConversationStore(
        max_sessions=settings.get("max_sessions", 128), ttl_seconds=settings.get("ttl_seconds", 1800)))
    try:
        yield
    finally:
        STATE["assistant"].close()


app = FastAPI(title="Trợ lý dữ liệu tài chính", version="1.0", lifespan=lifespan, default_response_class=SafeJSON)


def fa() -> FinancialAssistant:
    return STATE["assistant"]


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    method: str | None = None
    conversation_id: str | None = Field(default=None, min_length=20, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")


@app.get("/api/meta")
@safe
def meta():
    a = fa()
    return {"methods": [{"id": m, "label": METHOD_TEXT[m], "needs_llm": m != "rule_based"} for m in METHODS],
            "default_method": a.config["nlp"]["default_method"], "llm_available": a.llm_available,
            "llm_model": a.llm_model, "llm_provider": a.llm_provider, "latest_period": a.catalog.latest_period,
            "metrics": [{"id": k, "label": v[0], "kind": v[1], "unit": v[2]} for k, v in METRICS.items()],
            "suggestions": SUGGESTIONS, "industries": sorted(a.df.industry.dropna().unique().tolist()),
            "versions": {"features": a.config["feature_version"],
                         "risk": a.risk.config["risk_version"] if a.risk.config else None,
                         "benchmark": a.config["benchmark_version"]},
            "risk": a.risk_presentation() if a.risk.config else None}


@app.get("/api/overview")
@safe
def overview():
    return fa().overview()


@app.post("/api/ask")
@safe
def ask(body: AskBody):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Câu hỏi không được để trống.")
    try:
        return SafeJSON(STATE["conversation"].ask(question, body.method, conversation_id=body.conversation_id))
    except ConversationCapacityError as exc:
        raise HTTPException(429, str(exc)) from exc


@app.delete("/api/conversations/{conversation_id}")
def reset_conversation(conversation_id: str):
    STATE["conversation"].store.delete(conversation_id)
    return Response(status_code=204)


@app.get("/api/companies")
@safe
def companies(q: str = "", industry: str | None = None, role: str | None = None, limit: int = Query(60, le=600)):
    a = fa()
    c = a.companies.copy()
    if q:
        hits = {r["ticker"] for r in a.search(q, limit=600)}
        c = c.loc[c.ticker.isin(hits)]
    if industry:
        c = c.loc[c.industry.eq(industry)]
    if role:
        c = c.loc[c.sample_role.eq(role)]
    latest = a.df.loc[a.df.period.eq(a.catalog.latest_period),
                      ["ticker", "revenue", "net_income", "net_margin", "roe", "debt_to_assets"]]
    c = c.merge(latest, on="ticker", how="left")
    if a.risk.ready:
        inf = a.risk.scores.loc[a.risk.scores.split.eq("inference"), ["ticker", "score", "alert"]]
        c = c.merge(inf, on="ticker", how="left")
    c = c.sort_values("revenue", ascending=False, na_position="last")
    cols = [k for k in ("ticker", "short_name", "industry", "sector_l1", "floor", "sample_role", "revenue",
                        "net_income", "net_margin", "roe", "debt_to_assets", "score", "alert") if k in c]
    return {"total": int(len(c)), "period": a.catalog.latest_period, "table": encode_value(c[cols].head(limit))}


@app.get("/api/company/{ticker}")
@safe
def company(ticker: str):
    profile = fa().company_profile(ticker)
    if profile is None:
        raise HTTPException(404, f"Không có mã {ticker} trong dữ liệu.")
    return profile


@app.get("/api/risk")
@safe
def risk(industry: str | None = None, split: str = "inference", top: int = Query(50, le=600)):
    a = fa()
    if not a.risk.ready:
        return {"ready": False}
    rank = a.risk_ranking(industry, split=split, top=top)
    cols = ["ticker", "short_name", "industry", "sample_role", "score", "alert", "window_end_period", "target_period",
            "decision_at", "y", "tokens"]
    rank = rank[[c for c in cols if c in rank]].copy()
    rank["decision_at"] = rank["decision_at"].astype(str).str[:10]
    sel = a.risk.selected or {}
    rc = a.risk.config
    base = ROOT / "evaluation" / "results" / rc["risk_version"] / "final"
    inf = a.risk.scores.loc[a.risk.scores.split.eq(split)] if split != "latest" else a.risk.scores
    by_industry = (inf.groupby("industry").agg(companies=("ticker", "nunique"), alerts=("alert", "sum"),
                                               mean_score=("score", "mean")).reset_index()
                   .sort_values("mean_score", ascending=False))
    distressed = a.risk.scores.loc[a.risk.scores.split.eq("distressed"), ["ticker", "industry", "window_end_period"]]
    distressed = distressed.merge(a.companies[["ticker", "short_name"]], on="ticker", how="left")
    return {"ready": True, "selected": sel, "registry": a.risk.registry, "table": encode_value(rank),
            "presentation": a.risk_presentation(), "distressed": encode_value(distressed.reset_index(drop=True)),
            "by_industry": encode_value(by_industry), "threshold": float(inf.threshold.iloc[0]) if len(inf) else None,
            "test_metrics": _csv(base / "risk_metrics.csv"), "ablation": _csv(base / "ablation_deltas.csv"),
            "final_manifest": _read_json(base / "manifest.json"),
            "split_manifest": _read_json(ROOT / "artifacts" / "manifests" / rc["risk_version"] / "split.json")}


@app.get("/api/risk/{ticker}")
@safe
def risk_card(ticker: str):
    card = fa().risk_card(ticker.upper())
    if card is None:
        raise HTTPException(404, "Không có điểm rủi ro cho mã này.")
    return card


@app.get("/api/patterns")
@safe
def patterns(mode: str = "industry"):
    a = fa()
    if not a.risk.config or mode not in ("global", "industry"):
        raise HTTPException(404)
    base = ROOT / "artifacts" / "patterns" / a.risk.config["risk_version"] / mode
    data = _read_json(base / "patterns.json")
    if data is None:
        return {"ready": False}
    encoder = _read_json(base / "encoder.json") or {}
    pres = a.risk_presentation()
    bits = pres["bits"]
    itemset = encoder.get("kind") == "itemset"
    width = len(bits)
    tokens = []
    if (base / "token_distribution.csv").is_file():
        tdist = pd.read_csv(base / "token_distribution.csv", dtype={"token": str})
        tdist["token"] = tdist.token.str.zfill(width)   # keep leading zeros of bit-string states
        tokens = tdist.to_dict("records")
    if itemset:   # one token per signal, plus the empty and the all-missing quarter
        legend_tokens = ["0" * width] + ["".join("1" if j == i else "0" for j in range(width)) for i in range(width)]
        legend_tokens.append("x" * width)
    else:
        legend_tokens = ["000", "001", "010", "011", "100", "101", "110", "111"]
    view = lambda items: [a._pattern_view(x, bits) for x in items]
    per_industry = {k: {**v, "emerging": view(v["emerging"])} for k, v in data["per_industry"].items()}
    return {"ready": True, "mode": mode, "params": data["params"], "frequent": view(data["frequent"][:25]),
            "emerging": view(data["emerging"]), "per_industry": per_industry, "tokens": tokens,
            "encoder": encoder, "presentation": pres, "bits": bits,
            "legend": [[t, token_meaning(t, bits)] for t in legend_tokens]}


@app.get("/api/evaluation")
@safe
def evaluation():
    a = fa()
    out = {"nlp": {}}
    base = ROOT / "evaluation" / "results" / a.config["benchmark_version"]
    for split in ("dev", "test", "stress", "stress_v2", "stress_v3"):
        summary = _read_json(base / f"nlp_{split}" / "summary.json")
        if summary:
            out["nlp"][split] = {"summary": summary, "by_type": _csv(base / f"nlp_{split}" / "accuracy_by_query_type.csv")}
    robust = base / "nlp_robustness"
    llm_robust = sorted(robust.glob("accuracy_*llm*_salt-v2.csv"))
    out["robustness"] = {"before": _csv(base / "nlp_robustness_prefix" / "accuracy.csv"),
                         "after": _csv(robust / "accuracy_salt-v2.csv"),
                         "llm": _csv(llm_robust[0]) if llm_robust else None}
    analysis = base / "nlp_analysis"
    out["analysis"] = {"errors": _csv(analysis / "errors.csv"), "cost": _csv(analysis / "cost.csv"),
                       "pairwise": _csv(analysis / "pairwise.csv"), "oracle": _csv(analysis / "oracle.csv")}
    out["benchmark"] = _read_json(ROOT / "evaluation" / "questions" / a.config["benchmark_version"] / "benchmark_manifest.json")
    out["nlp_lexicon"] = _read_json(base / "nlp_ablation" / "summary.json")
    if a.risk.config:
        rv = a.risk.config["risk_version"]
        final = ROOT / "evaluation" / "results" / rv / "final"
        out["risk"] = {"metrics": _csv(final / "risk_metrics.csv"), "ablation": _csv(final / "ablation_deltas.csv"),
                       "by_industry": _csv(final / "by_industry.csv"), "by_role": _csv(final / "by_sample_role.csv"),
                       "by_period": _csv(final / "by_target_period.csv"),
                       "validation": _csv(ROOT / "evaluation" / "results" / rv / "risk_validation.csv"),
                       "manifest": _read_json(final / "manifest.json")}
    return out


@app.get("/api/methodology")
@safe
def methodology():
    a = fa()
    fv = a.config["feature_version"]
    return {"features_manifest": _read_json(ROOT / "artifacts" / "manifests" / fv / "features_manifest.json"),
            "coverage": _csv(ROOT / "data" / "features" / fv / "coverage_by_industry.csv"),
            "dictionary": a.dictionary,
            "risk_config": a.risk.config}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["server"]
    uvicorn.run(app, host=cfg["host"], port=int(os.environ.get("PORT", cfg["port"])))
