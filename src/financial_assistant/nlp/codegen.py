"""Deterministic Pandas code generation from a ``QueryFrame``.

The generated code only uses ``df`` (quarterly), ``dfy`` (annual), ``pd`` and ``np`` and must
assign ``result``. It is shown to the user verbatim, so it is formatted for readability.
"""

from .frame import Condition, QueryFrame, condition_text
from .schema_linking.catalog import Catalog

ID_COLS = ["ticker", "short_name"]


def _lit(value) -> str:
    return repr(value)


def _cols(cols) -> str:
    seen = []
    for c in cols:
        if c not in seen:
            seen.append(c)
    return "[" + ", ".join(_lit(c) for c in seen) + "]"


def _sel(cols) -> str:
    """Column subset as a subscript: ``frame[[...]]``."""
    return "[" + _cols(cols) + "]"


def _source(frame: QueryFrame) -> str:
    return "dfy" if frame.period is not None and frame.period.kind == "year" else "df"


def _period_mask(frame: QueryFrame, catalog: Catalog, src: str) -> tuple[str, str]:
    """Return (mask expression, label column) for a single-period question over many firms."""
    p = frame.period
    if p.kind == "year":
        return f"({src}['year'] == {p.year})", "year"
    if p.kind == "quarter":
        return f"({src}['period'] == {_lit(p.code)})", "period"
    return f"({src}['period'] == {_lit(catalog.latest_period)})", "period"


def _industry_mask(frame: QueryFrame, src: str) -> str:
    if not frame.industry:
        return ""
    field, value = frame.industry
    return f" & ({src}[{_lit(field)}] == {_lit(value)})"


def _cmp(metric: str, op: str, value: float, src: str, other: str | None = None) -> str:
    if other:
        return f"({src}[{_lit(metric)}] {op} {src}[{_lit(other)}])"
    number = int(value) if float(value).is_integer() else value
    return f"({src}[{_lit(metric)}] {op} {number})"


def _condition_mask(expression, src: str) -> str:
    if isinstance(expression, Condition):
        comparison = _cmp(expression.metric, expression.op, expression.value, src, expression.other)
        valid = f"{src}[{_lit(expression.metric)}].notna()"
        if expression.other:
            valid += f" & {src}[{_lit(expression.other)}].notna()"
        return f"({valid} & {comparison})"
    operator = " & " if expression.operator == "and" else " | "
    return "(" + operator.join(_condition_mask(c, src) for c in expression.children) + ")"


def _filter_mask(frame: QueryFrame, src: str) -> str:
    expression = frame.condition_expression or frame.condition
    return " & " + _condition_mask(expression, src) if expression is not None else ""


def _ticker_mask(frame: QueryFrame, src: str) -> str:
    return f" & {src}['ticker'].isin({_lit(frame.tickers)})" if frame.tickers else ""


def generate(frame: QueryFrame, catalog: Catalog) -> str:
    intent = frame.intent
    m = frame.metrics
    src = _source(frame)
    lines = []
    if frame.excluded_tickers:
        lines += [f"# Loại trừ {', '.join(frame.excluded_tickers)} trước khi lọc, tổng hợp hoặc xếp hạng",
                  f"df = df[~df['ticker'].isin({_lit(frame.excluded_tickers)})]",
                  f"dfy = dfy[~dfy['ticker'].isin({_lit(frame.excluded_tickers)})]"]
    if intent == "lookup":
        tick = frame.tickers
        sel = f"({src}['ticker'] == {_lit(tick[0])})" if len(tick) == 1 else f"({src}['ticker'].isin({_lit(tick)}))"
        if frame.period.kind == "latest":
            lines += [f"# Kỳ gần nhất có dữ liệu của {', '.join(tick)}",
                      f"rows = df[{sel} & df[{_lit(m[0])}].notna()].sort_values('period_index')",
                      "result = rows.groupby('ticker').tail(1)" + _sel(ID_COLS + ["period"] + m)]
        else:
            pmask, label = _period_mask(frame, catalog, src)
            lines += [f"# {', '.join(tick)} – {frame.period.label}",
                      f"result = {src}.loc[{sel} & {pmask}, {_cols(ID_COLS + [label] + m)}]"]
    elif intent == "compare":
        sel = f"{src}['ticker'].isin({_lit(frame.tickers)})"
        if frame.period.kind == "latest":
            lines += ["# Mỗi doanh nghiệp lấy kỳ gần nhất có dữ liệu",
                      f"rows = df[{sel} & df[{_lit(m[0])}].notna()].sort_values('period_index')",
                      f"result = rows.groupby('ticker').tail(1){_sel(ID_COLS + ['period'] + m)}"]
        else:
            pmask, label = _period_mask(frame, catalog, src)
            lines += [f"# So sánh {', '.join(frame.tickers)} – {frame.period.label}",
                      f"result = {src}.loc[({sel}) & {pmask}, {_cols(ID_COLS + [label] + m)}]"]
        lines.append(f"result = result.sort_values({_lit(m[0])}, ascending=False)")
    elif intent == "rank":
        pmask, label = _period_mask(frame, catalog, src)
        asc = frame.order == "asc"
        lines += [f"# Xếp hạng theo {m[0]} – {frame.period.label}",
                  f"data = {src}[{pmask}{_industry_mask(frame, src)}{_ticker_mask(frame, src)}{_filter_mask(frame, src)} & {src}[{_lit(m[0])}].notna()]",
                  f"result = data.sort_values([{_lit(m[0])}, 'ticker'], ascending=[{asc}, True]).head({frame.k})",
                  f"result = result{_sel(ID_COLS + ['industry', label] + m)}"]
    elif intent == "industry_rank":
        from .semantic_parser import MIN_INDUSTRY_FIRMS
        pmask, _ = _period_mask(frame, catalog, src)
        asc = frame.order == "asc"
        agg = frame.agg if frame.agg in ("mean", "median") else "median"
        lines += [f"# Xếp hạng ngành theo {agg} {m[0]} – {frame.period.label}",
                  f"data = {src}[{pmask} & {src}[{_lit(m[0])}].notna()]",
                  f"stats = data.groupby('industry')[{_lit(m[0])}].agg([{_lit(agg)}, 'count']).reset_index()",
                  f"stats.columns = ['industry', {_lit(m[0])}, 'companies']",
                  f"stats = stats[stats['companies'] >= {MIN_INDUSTRY_FIRMS}]",
                  f"result = stats.sort_values([{_lit(m[0])}, 'industry'], ascending=[{asc}, True]).head({frame.k})"]
    elif intent in ("filter", "count"):
        expression = frame.condition_expression or frame.condition
        pmask, label = _period_mask(frame, catalog, src)
        lines += [f"# Lọc doanh nghiệp: {condition_text(expression)} – {frame.period.label}",
                  f"data = {src}[{pmask}{_industry_mask(frame, src)}{_ticker_mask(frame, src)}{_filter_mask(frame, src)}]"]
        if intent == "count":
            lines.append("result = data['ticker'].nunique()")
        else:
            lines.append(f"result = data.sort_values('ticker'){_sel(ID_COLS + ['industry', label] + m)}")
    elif intent == "streak":
        expression, n = frame.condition_expression or frame.condition, frame.n_consecutive
        end_code = frame.period.code if frame.period.kind == "quarter" else catalog.latest_period
        end = catalog.period_index[end_code]
        lines += [f"# {n} quý liên tiếp đến {end_code} thỏa {condition_text(expression)}",
                  f"end = {end}  # period_index của {end_code}",
                  f"window = df[(df['period_index'] > end - {n}) & (df['period_index'] <= end){_industry_mask(frame, 'df')}{_ticker_mask(frame, 'df')}]",
                  f"window = window.assign(hit={_condition_mask(expression, 'window')})",
                  "stat = window.groupby('ticker').agg(quarters=('period_index', 'nunique'), hits=('hit', 'sum'))",
                  f"tickers = stat[(stat['quarters'] == {n}) & (stat['hits'] == {n})].index",
                  "result = df[df['ticker'].isin(tickers) & (df['period_index'] == end)]",
                  f"result = result.sort_values('ticker'){_sel(ID_COLS + ['industry', 'period'] + m)}"]
    elif intent == "trend" and frame.granularity == "year":
        p = frame.period
        rng = (f" & dfy['year'].between({p.year}, {p.end_year})" if p.kind == "range"
               else f" & (dfy['year'] == {p.year})" if p.kind == "year" else "")
        lines += [f"# Diễn biến theo năm – {p.label}",
                  f"result = dfy[(dfy['ticker'].isin({_lit(frame.tickers)})){rng}].sort_values(['ticker', 'year'])",
                  f"result = result{_sel(ID_COLS + ['year'] + m)}"]
    elif intent == "trend":
        sel = f"df['ticker'].isin({_lit(frame.tickers)})"
        p = frame.period
        if p.kind == "range":
            rng = f" & df['year'].between({p.year}, {p.end_year})"
        elif p.kind == "year":
            rng = f" & (df['year'] == {p.year})"
        else:
            rng = ""
        lines += [f"# Diễn biến theo quý – {p.label}",
                  f"result = df[({sel}){rng}].sort_values(['ticker', 'period_index'])",
                  f"result = result{_sel(ID_COLS + ['period'] + m)}"]
    elif intent == "growth":
        metric, t = m[0], frame.tickers[0]
        if frame.periods:
            cur, base = frame.periods[0], frame.periods[1]
            if (cur.year, cur.quarter or 0) < (base.year, base.quarter or 0):
                cur, base = base, cur
        else:
            cur = frame.period
            from .frame import Period
            base = Period("quarter", cur.year - 1, cur.quarter) if cur.kind == "quarter" else Period("year", cur.year - 1)
        if cur.kind == "quarter":
            keys, col, s_src = [cur.code, base.code], "period", "df"
        else:
            keys, col, s_src = [cur.year, base.year], "year", "dfy"
        lines += [f"# Tăng trưởng {metric} của {t}: {cur.label} so với {base.label} (%)",
                  f"s = {s_src}[{s_src}['ticker'] == {_lit(t)}].set_index({_lit(col)})[{_lit(metric)}]",
                  f"current, base = s.reindex({_lit(keys)})",
                  "result = (current / base - 1) * 100 if base > 0 else np.nan"]
    elif intent == "compare_periods":
        t = frame.tickers
        if frame.periods[0].kind == "quarter":
            codes = [p.code for p in frame.periods]
            lines += [f"result = df[df['ticker'].isin({_lit(t)}) & df['period'].isin({_lit(codes)})]",
                      f"result = result.sort_values(['ticker', 'period_index']){_sel(ID_COLS + ['period'] + m)}"]
        else:
            years = [p.year for p in frame.periods]
            lines += [f"result = dfy[dfy['ticker'].isin({_lit(t)}) & dfy['year'].isin({_lit(years)})]",
                      f"result = result.sort_values(['ticker', 'year']){_sel(ID_COLS + ['year'] + m)}"]
    elif intent == "industry_agg":
        pmask, _ = _period_mask(frame, catalog, src)
        agg = frame.agg or "mean"
        lines += [f"# {agg} của {m[0]} – {frame.industry[1] if frame.industry else 'toàn bộ mẫu'}, {frame.period.label}",
                  f"data = {src}[{pmask}{_industry_mask(frame, src)}]",
                  f"result = data[{_lit(m[0])}].{agg}()"]
    elif intent == "vs_industry":
        metric, t = m[0], frame.tickers[0]
        pmask, _ = _period_mask(frame, catalog, src)
        lines += [f"# {t} so với trung bình ngành – {frame.period.label}",
                  f"industry = {src}.loc[{src}['ticker'] == {_lit(t)}, 'industry'].iloc[0]",
                  f"data = {src}[{pmask} & ({src}['industry'] == industry)]",
                  f"result = pd.DataFrame({{'ticker': [{_lit(t)}], 'industry': [industry],",
                  f"    'company_value': [data.loc[data['ticker'] == {_lit(t)}, {_lit(metric)}].mean()],",
                  f"    'industry_mean': [data[{_lit(metric)}].mean()], 'companies': [data['ticker'].nunique()]}})"]
    elif intent == "best_period":
        metric, t = m[0], frame.tickers[0]
        p = frame.period
        rng = ""
        if p.kind == "range":
            rng = f" & df['year'].between({p.year}, {p.end_year})"
        elif p.kind == "year":
            rng = f" & (df['year'] == {p.year})"
        asc = frame.order == "asc"
        lines += [f"# Quý có {metric} {'thấp' if asc else 'cao'} nhất của {t}",
                  f"rows = df[(df['ticker'] == {_lit(t)}){rng} & df[{_lit(metric)}].notna()]",
                  f"result = rows.sort_values([{_lit(metric)}, 'period_index'], ascending=[{asc}, True]).head(1)",
                  f"result = result{_sel(ID_COLS + ['period', metric])}"]
    elif intent == "company_count":
        if frame.industry:
            field, value = frame.industry
            lines.append(f"result = df.loc[df[{_lit(field)}] == {_lit(value)}, 'ticker'].nunique()")
        else:
            lines.append("result = df['ticker'].nunique()")
    else:
        raise ValueError(f"Không sinh mã cho intent={intent}.")
    return "\n".join(lines)
