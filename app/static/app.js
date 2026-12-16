// Trợ lý Dữ liệu Tài chính – single-page app. Reads only the FastAPI endpoints in app/server.py.
(function () {
  "use strict";
  const C = window.Charts;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const state = { meta: null, cache: {}, labels: {}, units: {}, chatBusy: false, conversationId: null, chatWelcome: "" };

  // ------------------------------------------------------------------ api
  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return res.status === 204 ? null : res.json();
  }
  async function cached(key, path) {
    if (!state.cache[key]) state.cache[key] = api(path).catch((e) => { delete state.cache[key]; throw e; });
    return state.cache[key];
  }
  function toast(text) {
    const t = document.createElement("div");
    t.className = "toast"; t.textContent = text;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 3200);
  }

  // ------------------------------------------------------------------ formatting
  const EXTRA_LABELS = {
    ticker: "Mã", short_name: "Tên", company_name: "Tên doanh nghiệp", industry: "Ngành (ICB 2)", sector_l1: "Nhóm ngành",
    subindustry: "Ngành ICB 4", floor: "Sàn", sample_role: "Nhóm mẫu", period: "Kỳ", year: "Năm", quarter: "Quý",
    score: "Điểm rủi ro", alert: "Cảnh báo", window_end_period: "Dữ liệu đến", target_period: "Quý dự báo",
    decision_at: "Ngày quyết định", y: "Nhãn thực tế", companies: "Số DN", count: "Số lần", value: "Giá trị",
    industry_mean: "TB ngành", company_value: "Giá trị DN", quarters_reported: "Số quý", threshold: "Ngưỡng",
    level: "Mức", n: "Số mẫu", positives: "Số dương", base_rate: "Tỷ lệ nền", pr_auc: "PR-AUC", roc_auc: "ROC-AUC",
    precision: "Precision", recall: "Recall", f1: "F1", brier: "Brier", alerts: "Số cảnh báo", balance_status: "Cân đối",
    streak: "Chuỗi quý", n_quarters: "Số quý", growth: "Tăng trưởng (%)", mean_score: "Điểm TB", method_id: "Mã PP", label: "Phương pháp",
    loss_rate: "Tỷ lệ lỗ", tokens: "Chuỗi trạng thái 4 quý", split: "Tập", samples: "Số mẫu", positive_rate: "Tỷ lệ dương",
    first_decision: "Quyết định đầu", last_decision: "Quyết định cuối", median_lead_days: "Số ngày báo trước (TV)",
    column: "Cột", description: "Mô tả", unit: "Đơn vị", table: "Bảng", comparison: "So sánh", question: "Câu hỏi nghiên cứu",
    annual_source: "Nguồn số liệu", net_income_quarter_sum: "Tổng LNST 4 quý", annual_report_type: "Loại BCTC năm", audited: "Đã kiểm toán",
    target_period_label: "Quý đích", core_complete: "Đủ chỉ tiêu cốt lõi", company_quarters: "Số DN-quý", negative_cfo_rate: "Tỷ lệ CFO âm", revenue_sum: "Tổng doanh thu", median_margin: "Biên LN trung vị (%)", median_debt: "Nợ/TS trung vị (%)",
  };
  const QTYPE = {
    lookup_quarter: "Tra cứu theo quý", lookup_ratio: "Tra cứu tỷ số", lookup_year: "Tra cứu theo năm", lookup_latest: "Tra cứu kỳ mới nhất",
    compare_two: "So sánh hai DN", rank_quarter: "Xếp hạng theo quý", rank_industry: "Xếp hạng trong ngành", filter_negative: "Lọc giá trị âm",
    filter_threshold: "Lọc theo ngưỡng", count_condition: "Đếm theo điều kiện", trend: "Xu hướng", growth_yoy: "Tăng trưởng so cùng kỳ",
    streak: "Chuỗi quý liên tiếp", industry_agg: "Tổng hợp ngành", best_period: "Kỳ cực trị", vs_industry: "So với trung bình ngành",
    company_count: "Đếm doanh nghiệp", clarify: "Cần làm rõ", no_data: "Không có dữ liệu", out_of_scope: "Ngoài phạm vi",
  };
  const SOURCE = { audited_annual: "BCTC năm kiểm toán", annual_statement: "BCTC năm", quarterly_sum: "Cộng 4 quý", mixed: "Kết hợp", missing: "Thiếu" };
  const ROLE = { pilot: "Mẫu thử", risk_candidate: "Ứng viên rủi ro", matched_control: "Đối chứng cùng ngành", market_control: "Tổng thể thị trường" };
  const label = (c) => state.labels[c] || EXTRA_LABELS[c] || c;
  const llmName = (m) => (m.llm_provider === "gemini" ? "Gemini" : "LLM");
  const unitOf = (c) => state.units[c] || "";
  const nfmt = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : new Intl.NumberFormat("vi-VN", { maximumFractionDigits: d, minimumFractionDigits: d }).format(v);
  function fmtCell(col, v) {
    if (v === null || v === undefined) return `<span class="subtle">–</span>`;
    if (typeof v === "boolean") return v ? "Có" : "Không";
    if (col === "sample_role") return ROLE[v] || v;
    if (col === "annual_source") return `<span class="chip${v === "audited_annual" ? " good" : ""}">${esc(SOURCE[v] || v)}</span>`;
    if (col === "score" || col === "threshold" || col === "mean_score") return nfmt(v, 3);
    if (typeof v === "number") {
      const u = unitOf(col);
      if (u === "%") return `<span class="${v < 0 ? "neg" : ""}">${nfmt(v, 2)}</span>`;
      if (u === "lần") return nfmt(v, 2);
      if (["year", "quarter", "companies", "count", "n", "positives", "alerts", "quarters_reported", "streak", "n_quarters", "samples", "median_lead_days", "company_quarters", "windows", "count_risk", "companies_risk"].includes(col)) return String(v);
      const a = Math.abs(v);
      return `<span class="${v < 0 ? "neg" : ""}">${nfmt(v, a >= 100 ? 1 : 2)}</span>`;
    }
    return esc(v);
  }
  const isNum = (rows, i) => rows.some((r) => typeof r[i] === "number") && rows.every((r) => r[i] === null || typeof r[i] === "number" || typeof r[i] === "boolean");
  function headLabel(col) {
    const u = unitOf(col);
    return esc(label(col)) + (u && u !== "lần" ? ` <span class="subtle">(${esc(u)})</span>` : "");
  }

  // Render a result envelope {kind:'table', columns, rows} as a sortable table.
  function tableHTML(env, opts = {}) {
    if (!env || env.kind !== "table") return "";
    const cols = env.columns;
    const rows = env.rows;
    if (!rows.length) return `<div class="empty">Không có dòng nào.</div>`;
    const numeric = cols.map((_, i) => isNum(rows, i));
    const orderHead = opts.companyOrder ? `<th title="Thứ tự doanh nghiệp trong bảng gốc dùng để hỏi tiếp">Thứ tự DN</th>` : "";
    const head = orderHead + cols.map((c, i) => `<th class="sortable ${numeric[i] ? "num" : ""}" data-i="${i}">${headLabel(c)}</th>`).join("");
    const body = rows.map((r, ri) => {
      const tk = cols.indexOf("ticker");
      const attrs = opts.link && tk >= 0 ? ` class="clickable" data-ticker="${esc(r[tk])}"` : "";
      return `<tr${attrs}>${opts.companyOrder ? `<td>${esc(opts.companyOrder.get(r[tk]) ?? "–")}</td>` : ""}${r.map((v, i) => `<td class="${numeric[i] ? "num" : ""} ${cols[i] === "ticker" ? "tk" : ""}">${opts.cell ? opts.cell(cols[i], v, r, cols) ?? fmtCell(cols[i], v) : fmtCell(cols[i], v)}</td>`).join("")}</tr>`;
    }).join("");
    const more = env.truncated ? `<div class="small muted" style="padding:8px 12px">Đã cắt bớt, chỉ hiển thị ${rows.length} dòng đầu.</div>` : "";
    return `<table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>${more}`;
  }
  function wireTable(container, env, opts = {}) {
    container.innerHTML = tableHTML(env, opts);
    let sortI = null, dir = 1;
    container.addEventListener("click", (e) => {
      const th = e.target.closest("th.sortable");
      if (th) {
        const i = +th.dataset.i;
        dir = sortI === i ? -dir : (isNum(env.rows, i) ? -1 : 1); sortI = i;
        const rows = [...env.rows].sort((a, b) => {
          const x = a[i], y = b[i];
          if (x === null) return 1; if (y === null) return -1;
          return (x > y ? 1 : x < y ? -1 : 0) * dir;
        });
        container.innerHTML = tableHTML({ ...env, rows }, opts);
        return;
      }
      const tr = e.target.closest("tr[data-ticker]");
      if (tr && opts.link) go(`#/company/${tr.dataset.ticker}`);
    });
  }
  function riskLevel(score, thr) {
    if (score === null || score === undefined) return ["chưa có", "neutral"];
    if (score >= thr + 0.5 * (1 - thr)) return ["rất cao", "critical"];
    if (score >= thr) return ["cao", "high"];
    if (score >= thr * 0.6) return ["theo dõi", "watch"];
    return ["thấp", "low"];
  }
  const badge = (text, tone) => `<span class="badge ${tone}"><span class="dot"></span>${esc(text)}</span>`;
  const loading = () => `<div class="loading"><div class="spinner"></div></div>`;
  const errorBox = (e) => `<div class="card"><div class="empty">Không tải được dữ liệu: ${esc(e.message || e)}</div></div>`;
  function tile(lbl, value, sub = "", extra = "") {
    return `<div class="card tile"><div class="label">${lbl}</div><div class="value">${value}</div>${sub ? `<div class="sub">${sub}</div>` : ""}${extra}</div>`;
  }
  const envToObjects = (env) => env && env.kind === "table" ? env.rows.map((r) => Object.fromEntries(env.columns.map((c, i) => [c, r[i]]))) : [];
  function highlightPy(code) {
    const kw = /\b(def|return|if|else|elif|for|in|and|or|not|lambda|None|True|False|import|from|as|is)\b/g;
    return esc(code).split("\n").map((line) => {
      const hash = line.indexOf("#");
      let body = hash >= 0 ? line.slice(0, hash) : line, comment = hash >= 0 ? line.slice(hash) : "";
      body = body.replace(/(&#39;[^&]*?&#39;|&quot;.*?&quot;)/g, '<span class="st">$1</span>')
        .replace(kw, '<span class="kw">$1</span>')
        .replace(/\b(df|dfy|pd|np|result)\b/g, '<span class="nb">$1</span>');
      return body + (comment ? `<span class="cm">${comment}</span>` : "");
    }).join("\n");
  }

  // ------------------------------------------------------------------ router
  const PAGES = {
    overview: { title: "Tổng quan", crumb: "Bức tranh dữ liệu" },
    assistant: { title: "Trợ lý hỏi đáp", crumb: "Text-to-Pandas tiếng Việt" },
    companies: { title: "Doanh nghiệp", crumb: "Danh mục & chỉ tiêu mới nhất" },
    company: { title: "Hồ sơ doanh nghiệp", crumb: "Doanh nghiệp" },
    risk: { title: "Cảnh báo sớm rủi ro", crumb: "Industry-aware emerging patterns" },
    patterns: { title: "Mẫu tuần tự", crumb: "Khai phá mẫu emerging theo ngành" },
    evaluation: { title: "Đánh giá", crumb: "Benchmark NLP & backtest rủi ro" },
    method: { title: "Phương pháp & dữ liệu", crumb: "Quy trình, giao thức, giới hạn" },
  };
  const rendered = {};
  function go(hash) { if (location.hash !== hash) location.hash = hash; else route(); }
  function route() {
    const [path, query] = (location.hash || "#/overview").slice(2).split("?");
    const parts = path.split("/");
    const pendingQ = query ? new URLSearchParams(query).get("q") : null;
    let page = parts[0] || "overview";
    if (!PAGES[page]) page = "overview";
    $$(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${page}`));
    $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.page === page || (page === "company" && b.dataset.page === "companies")));
    $("#page-title").textContent = PAGES[page].title;
    $("#crumb").textContent = PAGES[page].crumb;
    window.scrollTo(0, 0);
    const renderers = { overview: renderOverview, assistant: renderAssistant, companies: renderCompanies, risk: renderRisk, patterns: renderPatterns, evaluation: renderEvaluation, method: renderMethod };
    if (page === "company") { renderCompany(decodeURIComponent(parts[1] || "")); return; }
    if (!rendered[page]) { rendered[page] = true; renderers[page](); }
    if (page === "assistant") {
      setTimeout(() => $("#chat-text").focus(), 50);
      if (pendingQ) { history.replaceState(null, "", "#/assistant"); ask(pendingQ); }
    }
  }

  // ------------------------------------------------------------------ overview
  async function renderOverview() {
    const root = $("#page-overview");
    root.innerHTML = loading();
    try {
      const o = await cached("overview", "/api/overview");
      const risk = o.risk;
      const roles = o.roles || {};
      const totalRoles = Object.values(roles).reduce((a, b) => a + b, 0);
      const roleOrder = ["pilot", "risk_candidate", "matched_control", "market_control"];
      const seg = roleOrder.filter((r) => roles[r]).map((r, i) => `<div style="flex:${roles[r]};background:var(--series-${i + 1})" title="${ROLE[r]}: ${roles[r]}">${roles[r] / totalRoles > 0.07 ? Math.round((roles[r] / totalRoles) * 100) + "%" : ""}</div>`).join("");
      const segLegend = roleOrder.filter((r) => roles[r]).map((r, i) => `<span><i class="sq" style="background:var(--series-${i + 1})"></i>${ROLE[r]} · ${roles[r]}</span>`).join("");
      root.innerHTML = `
        <div class="hero">
          <h2>Hỏi đáp dữ liệu tài chính & cảnh báo sớm rủi ro cho ${o.companies} doanh nghiệp niêm yết</h2>
          <p>Báo cáo tài chính quý ${esc(o.periods[0])}–${esc(o.periods[1])} (CafeF), phân ngành ICB (VNDirect). Câu hỏi tiếng Việt được chuyển thành mã Pandas chạy trong sandbox; mô hình cảnh báo khởi phát khó khăn tài chính kết hợp lịch sử tài chính với mẫu tuần tự tín hiệu đọc theo ngành.</p>
          <div class="hero-actions">
            <a class="btn primary" href="#/assistant">Đặt câu hỏi</a>
            <a class="btn" href="#/risk">Xem cảnh báo ${risk && risk.target_period ? esc(risk.target_period) : ""}</a>
            <a class="btn" href="#/evaluation">Kết quả đánh giá</a>
          </div>
        </div>
        <div class="grid g-5 mt">
          ${tile("Doanh nghiệp", nfmt(o.companies, 0), `${o.industries} ngành ICB cấp 2`)}
          ${tile("Quan sát DN–quý", nfmt(o.company_quarters, 0), `${esc(o.periods[0])} → ${esc(o.periods[1])}`)}
          ${tile("Kỳ mới nhất đủ dữ liệu", esc(o.latest_period), "≥ 60% doanh nghiệp đã công bố")}
          ${tile("Cảnh báo kỳ tới", risk ? `${risk.alerts}<span class="subtle" style="font-size:15px"> / ${risk.scored}</span>` : "–", risk ? `Dự báo ${esc(risk.target_period)} · mô hình ${esc(risk.selected?.method_id || "")}` : "Chưa huấn luyện")}
          ${tile("Trợ lý LLM", o.llm_available ? "Sẵn sàng" : "Chế độ luật", o.llm_available ? `${llmName(o)} + sandbox` : "Chưa cấu hình LLM: dùng luật + schema linking")}
        </div>
        <div class="grid g-main mt">
          <div class="card">
            <div class="card-head"><div><h3>Tín hiệu suy yếu theo quý</h3><p>Tỷ lệ doanh nghiệp có LNST âm, CFO âm, và cả hai, trên số DN công bố trong quý</p></div></div>
            <div id="ov-rates"></div>
          </div>
          <div class="card">
            <div class="card-head"><div><h3>Cấu trúc mẫu</h3><p>Ba nhóm giảm thiên lệch chọn mẫu</p></div></div>
            <div class="segbar">${seg}</div>
            <div class="legend mt">${segLegend}</div>
            <div class="small muted mt prose">
              <p><b>Ứng viên rủi ro</b>: các mã chọn theo dấu hiệu khó khăn (dễ thiên lệch). <b>Đối chứng cùng ngành</b>: chọn ngẫu nhiên có hạt giống trong cùng ngành ICB cấp 2. <b>Tổng thể thị trường</b>: toàn bộ mã phi tài chính HOSE/HNX niêm yết trước 2020.</p>
            </div>
            <div class="card-head mt-lg"><div><h3>Số doanh nghiệp công bố theo quý</h3></div></div>
            <div id="ov-count"></div>
          </div>
        </div>
        <div class="card flush mt">
          <div class="card-head"><div><h3>Ngành trong kỳ ${esc(o.latest_period)}</h3><p>Tổng doanh thu, LNST, biên lợi nhuận và đòn bẩy trung vị theo ngành ICB cấp 2. Nhấn tiêu đề cột để sắp xếp.</p></div></div>
          <div class="table-wrap short mt" id="ov-ind"></div>
        </div>`;
      const bp = envToObjects(o.by_period);
      C.line($("#ov-rates"), {
        labels: bp.map((r) => r.period), unit: "%", digits: 1,
        series: [
          { name: "LNST âm", values: bp.map((r) => r.loss_rate * 100) },
          { name: "CFO âm", values: bp.map((r) => r.neg_cfo_rate * 100) },
          { name: "LNST âm & CFO âm", values: bp.map((r) => r.adverse_rate * 100) },
        ], height: 290,
      });
      C.bars($("#ov-count"), { labels: bp.map((r) => r.period.replace(/^20/, "")), tipLabels: bp.map((r) => r.period), series: [{ name: "Số DN", values: bp.map((r) => r.companies) }], height: 150, values: false, digits: 0 });
      const ind = o.by_industry;
      const maxRev = Math.max(...ind.rows.map((r) => r[ind.columns.indexOf("revenue")] || 0));
      wireTable($("#ov-ind"), ind, {
        cell: (col, v) => {
          if (col === "revenue") return `<div class="bar-cell"><div class="track"><div class="fill" style="width:${Math.max(0, (v / maxRev) * 100)}%"></div></div><span class="v">${nfmt(v, 0)}</span></div>`;
          if (col === "loss_rate") return nfmt(v * 100, 1) + "%";
          if (col === "median_margin" || col === "median_debt") return nfmt(v, 1);
          return undefined;
        },
      });
    } catch (e) { root.innerHTML = errorBox(e); }
  }

  // ------------------------------------------------------------------ assistant
  function renderAssistant() {
    const meta = state.meta;
    const sel = $("#chat-method");
    sel.innerHTML = meta.methods.map((m) => `<option value="${m.id}" ${m.id === meta.default_method ? "selected" : ""} ${m.needs_llm && !meta.llm_available && m.id !== "hybrid" ? "disabled" : ""}>${esc(m.label)}</option>`).join("");
    $("#llm-status").innerHTML = meta.llm_available ? badge(`${llmName(meta)}: ${meta.llm_model}`, "good") : badge("Chưa có khóa LLM: dùng luật", "watch");
    $("#suggest-panel").innerHTML = `<div class="card-head"><div><h3>Câu hỏi gợi ý</h3><p>Nhấn để hỏi ngay</p></div></div>` + meta.suggestions.map((g) => `
      <div class="suggest-group"><h4>${esc(g.group)}</h4>${g.items.map((q) => `<button data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div>`).join("");
    const picks = meta.suggestions.map((g) => [g.group, g.items[0]]);
    $("#welcome-cards").innerHTML = picks.slice(0, 4).map(([g, q]) => `<button data-q="${esc(q)}"><b>${esc(g)}</b>${esc(q)}</button>`).join("");
    document.addEventListener("click", (e) => {
      const b = e.target.closest("[data-q]");
      if (b) { go("#/assistant"); ask(b.dataset.q); }
    });
    const ta = $("#chat-text");
    ta.addEventListener("input", () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 140) + "px"; });
    ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(ta.value); } });
    $("#chat-send").addEventListener("click", () => ask(ta.value));
    state.chatWelcome = $("#chat-scroll").innerHTML;
    $("#chat-reset").addEventListener("click", resetChat);
  }

  function resetChat() {
    if (state.chatBusy) return;
    const previous = state.conversationId;
    state.conversationId = null;
    $("#chat-scroll").innerHTML = state.chatWelcome;
    $("#chat-text").value = "";
    $("#chat-text").focus();
    if (previous) api(`/api/conversations/${encodeURIComponent(previous)}`, { method: "DELETE" }).catch(() => {});
  }

  async function ask(question) {
    question = (question || "").trim();
    if (!question || state.chatBusy) return;
    if (!rendered.assistant) { rendered.assistant = true; renderAssistant(); }
    state.chatBusy = true;
    $("#chat-send").disabled = true;
    $("#chat-reset").disabled = true;
    const scroll = $("#chat-scroll");
    $("#welcome")?.remove();
    scroll.insertAdjacentHTML("beforeend", `<div class="msg user"><div class="bubble">${esc(question)}</div></div>`);
    const holder = document.createElement("div");
    holder.className = "msg bot";
    holder.innerHTML = `<div class="avatar">FA</div><div class="body"><div class="answer"><div class="typing"><i></i><i></i><i></i></div></div></div>`;
    scroll.appendChild(holder);
    scroll.scrollTop = scroll.scrollHeight;
    $("#chat-text").value = ""; $("#chat-text").style.height = "auto";
    try {
      const res = await api("/api/ask", { method: "POST", body: JSON.stringify({ question, method: $("#chat-method").value, conversation_id: state.conversationId }) });
      state.conversationId = res.conversation?.id || null;
      renderAnswer($(".answer", holder), res);
    } catch (e) {
      $(".answer", holder).innerHTML = `<div class="message err">Lỗi máy chủ: ${esc(e.message)}</div>`;
    } finally {
      state.chatBusy = false;
      $("#chat-send").disabled = false;
      $("#chat-reset").disabled = false;
      const pane = $("#chat-scroll");          // scroll the chat pane only, never the page around it
      pane.scrollTo({ top: holder.offsetTop - pane.offsetTop - 12, behavior: "smooth" });
    }
  }

  const ACTION_TEXT = { explain: ["Giải thích", "good"], execute: ["Đã thực thi", "good"], clarify: ["Cần làm rõ", "watch"], no_data: ["Không có dữ liệu", "neutral"], out_of_scope: ["Ngoài phạm vi", "neutral"], error: ["Lỗi thực thi", "critical"], not_configured: ["Chưa cấu hình", "watch"] };
  const INTENT_TEXT = { explain_metric: "kiến thức tài chính", lookup: "tra cứu", compare: "so sánh", rank: "xếp hạng", filter: "lọc", count: "đếm", trend: "xu hướng", growth: "tăng trưởng", streak: "chuỗi quý", industry_agg: "tổng hợp ngành", vs_industry: "so với ngành", best_period: "kỳ cực trị", compare_periods: "so sánh kỳ", company_count: "đếm DN", risk: "cảnh báo rủi ro", risk_explain: "giải thích rủi ro" };

  function renderAnswer(box, r) {
    const [atext, atone] = ACTION_TEXT[r.action] || [r.action, "neutral"];
    const f = r.frame || {};
    const chips = [
      badge(atext, atone),
      f.intent && INTENT_TEXT[f.intent] ? `<span class="chip">Ý định: ${esc(INTENT_TEXT[f.intent])}</span>` : "",
      (f.tickers || []).length ? `<span class="chip">Mã: ${esc(f.tickers.join(", "))}</span>` : "",
      (f.metrics || []).length ? `<span class="chip">Chỉ tiêu: ${esc(f.metrics.map(label).join(", "))}</span>` : "",
      f.period && f.period.label ? `<span class="chip">Kỳ: ${esc(f.period.label)}</span>` : "",
      f.industry ? `<span class="chip">Ngành: ${esc(f.industry[1])}</span>` : "",
    ].join("");
    let html = `<div class="understood">${chips}</div>`;
    if (r.conversation?.used_context) html += `<div class="message">Đã hiểu theo hội thoại: ${esc(r.conversation.resolved_question)}</div>`;
    if (r.conversation?.result_scope) {
      const scope = r.conversation.result_scope;
      html += `<div class="message">Đang xét ${esc(scope.count)} doanh nghiệp từ kết quả lượt ${esc(scope.source_turn)}: ${esc(scope.tickers.join(", "))}${scope.period ? ` · ${esc(scope.period)}` : ""}. Thứ tự tham chiếu theo bảng gốc do máy chủ trả về.</div>`;
    }
    if (r.conversation?.reset) html += `<div class="message">Phiên trước đã kết thúc. Câu hỏi này bắt đầu một phiên mới.</div>`;
    if (r.understood) html += `<div class="small muted" style="margin-bottom:6px">Hiểu là: ${esc(r.understood)}</div>`;
    if (r.explanation) html += `<div class="explanation">${esc(r.explanation)}</div>`;
    if (r.message) html += `<div class="message ${r.action === "error" ? "err" : ""}">${esc(r.message)}</div>`;
    if (r.cards && r.cards.length) html += r.cards.map(riskMini).join("");
    const tabs = [];
    if (r.result) tabs.push(["result", "Kết quả"]);
    if (r.chart && r.result && r.result.kind === "table") tabs.push(["chart", "Biểu đồ"]);
    if (r.code) tabs.push(["code", "Mã Pandas"]);
    tabs.push(["frame", "Cách hiểu"]);
    if (r.provenance) tabs.push(["source", "Nguồn"]);
    const first = r.chart && r.result && r.result.kind === "table" ? "chart" : tabs[0][0];
    html += `<div class="tabs">${tabs.map(([k, t]) => `<button data-tab="${k}" class="${k === first ? "active" : ""}">${t}</button>`).join("")}</div>`;
    if (r.result) {
      const body = r.result.kind === "scalar"
        ? `<div class="scalar">${fmtScalar(r.result.value, f)}</div>`
        : `<div class="table-wrap"></div>`;
      html += `<div class="pane ${first === "result" ? "active" : ""}" data-pane="result">${body}</div>`;
    }
    if (tabs.some((t) => t[0] === "chart")) html += `<div class="pane ${first === "chart" ? "active" : ""}" data-pane="chart"><div class="answer-chart"></div></div>`;
    if (r.code) html += `<div class="pane" data-pane="code"><pre class="code">${highlightPy(r.code)}</pre><div class="small muted" style="margin-top:6px">Mã được kiểm tra bằng AST allow-list và chạy trong tiến trình sandbox (không mạng, không file, giới hạn thời gian).</div></div>`;
    html += `<div class="pane" data-pane="frame"><dl class="kv">${frameRows(f, r)}</dl></div>`;
    if (r.provenance) html += `<div class="pane" data-pane="source">${provenanceHTML(r.provenance)}</div>`;
    if ((r.assumptions || []).length) html += `<div class="assumptions"><b>Giả định đã áp dụng</b><ul>${r.assumptions.map((a) => `<li>${esc(a)}</li>`).join("")}</ul></div>`;
    html += `<div class="meta">
      <span class="chip">${esc(methodLabel(r.method))}</span>
      ${r.source ? `<span class="chip">Nguồn trả lời: ${esc(({ rule: "luật", rules: "luật", knowledge: "từ điển chỉ số", llm: "Gemini", conversation: "hội thoại" })[r.source] || r.source)}</span>` : ""}
      ${r.attempts > 1 ? `<span class="chip">${r.attempts} lần thử</span>` : ""}
      ${r.llm_tokens ? `<span class="chip">${nfmt(r.llm_tokens, 0)} token</span>` : ""}
      <span class="chip">${nfmt(r.latency_ms, 0)} ms</span></div>`;
    box.innerHTML = html;
    if (r.result && r.result.kind === "table") {
      const tickerIndex = r.result.columns.indexOf("ticker");
      const ordered = r.conversation?.result_available && tickerIndex >= 0
        ? new Map([...new Set(r.result.rows.map((row) => row[tickerIndex]))].map((ticker, i) => [ticker, i + 1])) : null;
      wireTable($(".table-wrap", box), r.result, { link: true, companyOrder: ordered });
    }
    $$(".tabs button", box).forEach((b) => b.addEventListener("click", () => {
      $$(".tabs button", box).forEach((x) => x.classList.toggle("active", x === b));
      $$(".pane", box).forEach((p) => p.classList.toggle("active", p.dataset.pane === b.dataset.tab));
      if (b.dataset.tab === "chart") drawAnswerChart($(".answer-chart", box), r);
    }));
    if (first === "chart") requestAnimationFrame(() => drawAnswerChart($(".answer-chart", box), r));
  }
  const methodLabel = (m) => (state.meta.methods.find((x) => x.id === m) || { label: m === "risk_model" ? "Mô hình cảnh báo đã huấn luyện" : m }).label;
  function fmtScalar(v, f) {
    if (v === null) return "Không có số liệu";
    if (typeof v !== "number") return esc(v);
    const m = (f.metrics || [])[0];
    if (f.intent === "count" || f.intent === "company_count") return `${nfmt(v, 0)} <span class="subtle" style="font-size:16px">doanh nghiệp</span>`;
    if (f.intent === "growth") return `${v >= 0 ? "+" : ""}${nfmt(v, 2)}%`;
    const u = m ? unitOf(m) : "";
    return `${nfmt(v, u === "%" || u === "lần" ? 2 : 1)} <span class="subtle" style="font-size:16px">${esc(u)}</span>`;
  }
  function conditionText(c) {
    if (!c) return null;
    if (c.children) return `(${c.children.map(conditionText).join(c.operator === "and" ? " VÀ " : " HOẶC ")})`;
    return `${label(c.metric)} ${c.op} ${c.other ? label(c.other) : c.value}`;
  }
  function frameRows(f, r) {
    const rows = [
      ["Hành động", r.action], ["Ý định", f.intent], ["Mã", (f.tickers || []).join(", ")], ["Chỉ tiêu", (f.metrics || []).map(label).join(", ")], ["Mã loại trừ", (f.excluded_tickers || []).join(", ")],
      ["Kỳ", f.period && f.period.label], ["Ngành", f.industry && f.industry[1]], ["Top k", f.k], ["Thứ tự", f.order === "asc" ? "tăng dần" : f.order === "desc" ? "giảm dần" : null],
      ["Điều kiện", conditionText(f.condition_expression || f.condition)], ["Số quý liên tiếp", f.n_consecutive],
      ["Tổng hợp", f.agg], ["Mã không tồn tại", (f.unknown_tickers || []).join(", ")],
    ];
    return rows.filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  }
  function provenanceHTML(p) {
    return `<div class="prose small"><p>${esc(p.data)}</p><p>${esc(p.industry)}</p>${(p.companies || []).length ? `<ul>${p.companies.map((c) => `<li><a href="#/company/${esc(c.ticker)}">${esc(c.ticker)}</a> – ${esc(c.name || "")} · ${esc(c.industry || "")}</li>`).join("")}</ul>` : ""}</div>`;
  }
  function drawAnswerChart(el, r) {
    if (!el || el.dataset.drawn) return;
    el.dataset.drawn = "1";
    const ch = r.chart, rows = envToObjects(r.result);
    const y = ch.y[0];
    if (ch.type === "line") {
      const xs = [...new Set(rows.map((d) => d[ch.x]))].sort();
      const tickers = [...new Set(rows.map((d) => d.ticker))];
      let series;
      if (tickers.length === 1 && ch.y.length > 1) series = ch.y.map((col, i) => ({ name: label(col), colorIndex: i, values: xs.map((x) => (rows.find((d) => d[ch.x] === x) || {})[col] ?? null) }));
      else series = tickers.slice(0, 8).map((t, i) => ({ name: t, colorIndex: i, values: xs.map((x) => (rows.find((d) => d[ch.x] === x && d.ticker === t) || {})[y] ?? null) }));
      C.line(el, { labels: xs, series, unit: ch.unit, title: ch.title, height: 280 });
    } else {
      if (ch.series) {
        const xs = [...new Set(rows.map((d) => d[ch.x]))];
        const groups = [...new Set(rows.map((d) => d[ch.series]))].slice(0, 8);
        C.bars(el, { labels: xs.map(String), series: groups.map((g, i) => ({ name: g, colorIndex: i, values: xs.map((x) => (rows.find((d) => d[ch.x] === x && d[ch.series] === g) || {})[y] ?? null) })), unit: ch.unit, height: 280 });
      } else {
        C.bars(el, { labels: rows.map((d) => d[ch.x]), series: [{ name: ch.title || label(y), values: rows.map((d) => d[y]) }], unit: ch.unit, height: 280, colorBy: "sign", onClick: (i) => rows[i].ticker && go(`#/company/${rows[i].ticker}`) });
      }
    }
  }
  function riskMini(c) {
    const distressed = c.status === "distressed";
    const [lv, tone] = distressed ? ["đang suy giảm", "critical"] : riskLevel(c.score, c.threshold);
    const tokens = c.tokens.slice(-4);
    return `<div class="card mt" style="padding:12px 14px">
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><a class="tk" href="#/company/${esc(c.ticker)}"><b>${esc(c.ticker)}</b></a>${badge("Mức " + lv, tone)}
      <span class="muted small">${distressed ? `Đã ở trạng thái suy giảm tại ${esc(c.window_end_period)} (không chấm điểm khởi phát)` : `Điểm ${nfmt(c.score, 3)} · ngưỡng ${nfmt(c.threshold, 3)} · dự báo ${esc(c.target_period)} · dữ liệu đến ${esc(c.window_end_period)}`}</span></div>
      <div class="token-seq mt">${tokenSeq(tokens, periodsBefore(c.window_end_period, tokens.length), c.bits)}</div></div>`;
  }
  const LEGACY_BITS = [{ id: "C", name: "CFO âm" }, { id: "N", name: "nợ/TS cao" }, { id: "B", name: "biên LN thấp" }];
  function riskBits(bits) { return bits || state.meta?.risk?.bits || LEGACY_BITS; }
  function periodsBefore(end, n) {
    const y = +end.slice(0, 4), q = +end.slice(5); const out = [];
    for (let k = n - 1; k >= 0; k--) { let qq = q - k, yy = y; while (qq < 1) { qq += 4; yy -= 1; } out.push(`${yy}Q${qq}`); }
    return out;
  }
  function tokenSeq(tokens, periods, bits) {
    const b = riskBits(bits);
    return tokens.map((t, i) => `${i ? '<span class="arrow">→</span>' : ""}<div class="token"><div class="bits">${[...t.token].map((c, j) => `<span class="${c === "1" ? "on" : c === "x" ? "na" : "off"}" title="${esc((b[j] || {}).name || "")}${c === "x" ? " (thiếu)" : ""}">${esc((b[j] || {}).id || "?")}</span>`).join("")}</div><div class="m">${esc(t.meaning)}</div>${periods ? `<div class="p">${esc(periods[i])}</div>` : ""}</div>`).join("");
  }
  function tokenCompact(token, bits) {
    const b = riskBits(bits);
    if ([...token].every((c) => c === "x")) return "?";
    const on = [...token].map((c, j) => (c === "1" ? (b[j] || {}).id : null)).filter(Boolean);
    return on.length ? on.join("+") : "·";
  }

  // ------------------------------------------------------------------ companies
  async function renderCompanies() {
    const root = $("#page-companies");
    const meta = state.meta;
    root.innerHTML = `
      <div class="filters">
        <input class="input" id="co-q" placeholder="Lọc theo mã/tên…" style="width:220px">
        <select class="input" id="co-ind"><option value="">Tất cả ngành</option>${meta.industries.map((i) => `<option>${esc(i)}</option>`).join("")}</select>
        <select class="input" id="co-role"><option value="">Tất cả nhóm mẫu</option>${Object.entries(ROLE).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
        <span class="muted small" id="co-count"></span>
      </div>
      <div class="card flush"><div class="table-wrap" id="co-table" style="max-height:calc(100vh - 220px)">${loading()}</div></div>`;
    let timer;
    const load = async () => {
      const params = new URLSearchParams({ q: $("#co-q").value, industry: $("#co-ind").value, role: $("#co-role").value, limit: 600 });
      try {
        const d = await api("/api/companies?" + params);
        $("#co-count").textContent = `${d.total} doanh nghiệp · chỉ tiêu kỳ ${d.period} · điểm rủi ro cho quý tới`;
        wireTable($("#co-table"), d.table, {
          link: true,
          cell: (col, v, row, cols) => {
            if (col === "score") {
              if (v === null) return `<span class="subtle">–</span>`;
              const [lv, tone] = riskLevel(v, state.threshold || 0.2);
              return `${nfmt(v, 3)} ${badge(lv, tone)}`;
            }
            if (col === "alert") return v ? badge("Cảnh báo", "critical") : (v === false ? `<span class="subtle">–</span>` : `<span class="subtle">–</span>`);
            return undefined;
          },
        });
      } catch (e) { $("#co-table").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
    };
    $("#co-q").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(load, 220); });
    $("#co-ind").addEventListener("change", load);
    $("#co-role").addEventListener("change", load);
    load();
  }

  // ------------------------------------------------------------------ company profile
  async function renderCompany(ticker) {
    const root = $("#page-company");
    $("#page-title").textContent = ticker;
    root.innerHTML = loading();
    try {
      const p = await cached("co-" + ticker, `/api/company/${encodeURIComponent(ticker)}`);
      const c = p.company, s = envToObjects(p.series), risk = p.risk;
      const last = [...s].reverse().find((r) => r.revenue !== null) || {};
      const yoy = (v) => v === null || v === undefined ? "" : `<span class="${v >= 0 ? "delta-up" : "delta-down"}">${v >= 0 ? "▲" : "▼"} ${nfmt(Math.abs(v), 1)}% so với cùng kỳ</span>`;
      $("#page-title").textContent = `${c.ticker} · ${c.short_name || ""}`;
      $("#crumb").textContent = `Doanh nghiệp / ${c.industry || ""}`;
      const ind = p.industry_latest;
      root.innerHTML = `
        <div class="card">
          <div class="profile-head">
            <div class="logo">${esc(c.ticker)}</div>
            <div style="flex:1;min-width:240px">
              <h2>${esc(c.company_name || c.short_name || c.ticker)}</h2>
              <div class="meta">
                <span class="chip">${esc(c.floor || "")}</span><span class="chip">${esc(c.sector_l1 || "")}</span>
                <span class="chip">${esc(c.industry || "")}</span><span class="chip">${esc(c.subindustry || "")}</span>
                <span class="chip">${esc(p.role_text)}</span>
              </div>
            </div>
            <a class="btn primary" href="#/assistant" id="ask-about">Hỏi về ${esc(c.ticker)}</a>
          </div>
        </div>
        <div class="grid g-5 mt">
          ${tile(`Doanh thu ${esc(last.period || "")}`, nfmt(last.revenue, 1), `tỷ đồng · ${yoy(last.revenue_yoy)}`)}
          ${tile("Lợi nhuận sau thuế", `<span class="${last.net_income < 0 ? "neg" : ""}">${nfmt(last.net_income, 1)}</span>`, `tỷ đồng · ${yoy(last.net_income_yoy)}`)}
          ${tile("Biên lợi nhuận ròng", nfmt(last.net_margin, 2) + "%", `Trung vị ngành ${nfmt(ind.median_net_margin, 1)}%`)}
          ${tile("ROE (quý)", nfmt(last.roe, 2) + "%", `Trung vị ngành ${nfmt(ind.median_roe, 2)}%`)}
          ${tile("Nợ / Tổng tài sản", nfmt(last.debt_to_assets, 1) + "%", `Trung vị ngành ${nfmt(ind.median_debt_to_assets, 1)}%`)}
        </div>
        <div class="grid g-main mt" style="align-items:start">
          <div class="grid">
            <div class="card">
              <div class="card-head"><div><h3>Doanh thu và lợi nhuận sau thuế theo quý</h3><p>Tỷ đồng</p></div></div>
              <div id="co-rev"></div>
            </div>
            <div class="grid g-2">
              <div class="card"><div class="card-head"><div><h3>Dòng tiền từ HĐKD (CFO)</h3><p>Tỷ đồng · cột đỏ là quý CFO âm</p></div></div><div id="co-cfo"></div></div>
              <div class="card"><div class="card-head"><div><h3>Đòn bẩy</h3><p>Nợ phải trả / tổng tài sản (%)</p></div></div><div id="co-lev"></div></div>
            </div>
            <div class="card"><div class="card-head"><div><h3>Khả năng sinh lời</h3><p>Biên lợi nhuận ròng và ROE theo quý (%)</p></div></div><div id="co-prof"></div></div>
          </div>
          <div class="card" id="co-risk"></div>
        </div>
        <div class="card flush mt">
          <div class="card-head"><div><h3>Số liệu năm</h3><p>Ưu tiên BCTC năm đã kiểm toán; thiếu thì cộng đủ 4 quý. Cột chênh lệch so sánh LNST sau kiểm toán với tổng 4 báo cáo quý</p></div></div>
          <div class="table-wrap short mt" id="co-annual"></div>
        </div>
        <div class="card flush mt">
          <div class="card-head"><div><h3>Số liệu quý</h3><p>Tất cả chỉ tiêu tiền tệ tính bằng tỷ đồng; tỷ số tính bằng %</p></div></div>
          <div class="table-wrap short mt" id="co-table"></div>
        </div>`;
      $("#ask-about").addEventListener("click", (e) => { e.preventDefault(); go("#/assistant"); ask(`Xu hướng doanh thu của ${c.ticker} từ 2021 đến 2025`); });
      const periods = s.map((r) => r.period);
      C.bars($("#co-rev"), { labels: periods.map((x) => x.replace(/^20/, "")), tipLabels: periods, unit: "tỷ đồng", height: 270, values: false,
        series: [{ name: "Doanh thu", values: s.map((r) => r.revenue) }, { name: "LNST", colorIndex: 2, values: s.map((r) => r.net_income) }] });
      C.bars($("#co-cfo"), { labels: periods.map((x) => x.replace(/^20/, "")), tipLabels: periods, unit: "tỷ đồng", height: 200, values: false, colorBy: "sign", series: [{ name: "CFO", values: s.map((r) => r.cfo) }] });
      C.line($("#co-prof"), { labels: periods, unit: "%", height: 200, series: [{ name: "Biên LN ròng", values: s.map((r) => r.net_margin) }, { name: "ROE", values: s.map((r) => r.roe) }] });
      C.line($("#co-lev"), { labels: periods, unit: "%", height: 200, series: [{ name: "Nợ/TS", values: s.map((r) => r.debt_to_assets) }], zero: true });
      const rev = { ...p.series, rows: [...p.series.rows].reverse() };
      wireTable($("#co-table"), rev);
      if (p.annual && p.annual.rows && p.annual.rows.length) wireTable($("#co-annual"), p.annual);
      else $("#co-annual").innerHTML = `<div class="empty">Chưa có số liệu năm.</div>`;
      renderRiskCard($("#co-risk"), risk);
    } catch (e) { root.innerHTML = errorBox(e); }
  }

  function renderRiskCard(el, risk) {
    if (!risk) {
      el.innerHTML = `<div class="card-head"><div><h3>Cảnh báo sớm</h3></div></div><div class="empty">Chưa đủ dữ liệu lịch sử để chấm điểm, hoặc mô hình chưa được huấn luyện.</div>`;
      return;
    }
    const bits = riskBits(risk.bits);
    const legend = bits.map((b) => `${b.id} = ${b.name}`).join(", ");
    const wp = risk.window_end_period;
    const seqTitle = `<div class="section-title" style="margin-top:16px">Chuỗi trạng thái ${risk.tokens.length} quý (${esc(legend)}${bits.length > 3 ? "; ô xám nhạt = thiếu số liệu" : ""})</div>
      <div class="token-seq">${tokenSeq(risk.tokens, periodsBefore(wp, risk.tokens.length), bits)}</div>`;
    const labelNote = risk.label_text ? `<div class="small muted mt">Nhãn rủi ro: ${esc(risk.label_text)}.</div>` : "";
    if (risk.status === "distressed") {
      el.innerHTML = `
        <div class="card-head"><div><h3>Cảnh báo: đang ở trạng thái suy giảm</h3><p>Dữ liệu đến ${esc(wp)}</p></div><div class="right">${badge("Đang suy giảm", "critical")}</div></div>
        <div class="callout warn">Doanh nghiệp đã có LNST 4 quý gần nhất âm hoặc vốn chủ ≤ 0. Mô hình chỉ chấm khả năng <b>khởi phát</b> suy giảm cho doanh nghiệp chưa suy giảm, nên đây là cảnh báo hiện hữu, không phải điểm dự báo.</div>
        ${seqTitle}${labelNote}
        ${risk.history.length ? `<div class="section-title">Lịch sử điểm (các kỳ trước khi suy giảm)</div><div id="risk-hist"></div>` : ""}`;
      if (risk.history.length) drawRiskHistory(el, risk);
      return;
    }
    const [lv, tone] = riskLevel(risk.score, risk.threshold);
    const pct = Math.min(100, risk.score * 100), thr = Math.min(100, risk.threshold * 100);
    const toneVar = { critical: "--critical", high: "--serious", watch: "--warning", low: "--good" }[tone];
    const maxAbs = Math.max(0.01, ...risk.factors.map((f) => Math.abs(f.contribution)));
    el.innerHTML = `
      <div class="card-head"><div><h3>Cảnh báo sớm cho ${esc(risk.target_period)}</h3><p>Mô hình ${esc(risk.method_id)} · quyết định ${esc(risk.decision_at)} · trước cuối quý ${risk.lead_days} ngày</p></div><div class="right">${badge("Mức " + lv, tone)}</div></div>
      <div class="gauge">
        <div style="display:flex;align-items:baseline;gap:10px"><div class="score">${nfmt(risk.score, 3)}</div><span class="muted">ngưỡng cảnh báo ${nfmt(risk.threshold, 3)}</span></div>
        <div class="meter"><div class="fill" style="width:${pct}%;background:var(${toneVar})"></div><div class="thr" style="left:${thr}%" title="Ngưỡng"></div></div>
      </div>
      ${seqTitle}
      ${risk.patterns.length ? `<div class="section-title">${risk.pattern_kind === "frequent" ? "Mẫu phổ biến khớp (GR cao nhất trước)" : "Mẫu emerging khớp"}</div>${risk.patterns.slice(0, 4).map((p) => `<div style="display:flex;gap:10px;align-items:center;margin-bottom:6px">${patternPill(p.pattern, p.words)}<span class="small muted">GR ${p.gr ? nfmt(p.gr, 1) : "∞"} · hỗ trợ rủi ro ${nfmt(p.support_risk * 100, 1)}% · ${p.companies_risk} DN</span></div>`).join("")}` : ""}
      <div class="section-title">Yếu tố đóng góp lớn nhất</div>
      ${risk.factors.map((f) => { const w = (Math.abs(f.contribution) / maxAbs) * 50; const left = f.contribution >= 0 ? 50 : 50 - w; return `<div class="factor"><span>${esc(f.text || featureText(f.feature))}</span><div class="track"><div class="mid"></div><div class="f" style="left:${left}%;width:${w}%;background:var(${f.contribution >= 0 ? "--critical" : "--good"})"></div></div><span class="num small">${f.contribution >= 0 ? "+" : ""}${nfmt(f.contribution, 2)}</span></div>`; }).join("")}
      <div class="section-title">Lịch sử điểm</div><div id="risk-hist"></div>
      ${labelNote}
      <div class="small muted mt">${esc(risk.protocol)} ${risk.score_basis === "in_sample_or_selection" ? "Điểm kỳ này thuộc tập huấn luyện/chọn mô hình." : ""}</div>`;
    drawRiskHistory(el, risk);
  }
  function drawRiskHistory(el, risk) {
    const h = risk.history;
    C.line($("#risk-hist", el), { labels: h.map((r) => r.target_period), height: 150, digits: 3, zero: true, series: [{ name: "Điểm rủi ro", values: h.map((r) => r.score) }, { name: "Ngưỡng", values: h.map(() => risk.threshold), colorIndex: 7 }] });
  }
  const FEATURE_TEXT = {
    net_margin: "Biên LN ròng", debt_to_assets: "Nợ/TS", roa: "ROA", cfo_to_assets: "CFO/TS", accruals_to_assets: "Dồn tích/TS", revenue_qoq: "DT so quý trước",
    equity_ratio: "Vốn CSH/TS", is_loss: "Lỗ", negative_cfo: "CFO âm", negative_equity: "Vốn CSH âm", pat_n_matched: "Số mẫu emerging khớp", pat_max_log_gr: "log GR lớn nhất của mẫu khớp",
    revenue_yoy: "DT so cùng kỳ", net_income: "LNST", cfo: "CFO", revenue: "Doanh thu",
  };
  function featureText(name) {
    if (name.startsWith("missing:")) return "Thiếu " + featureText(name.slice(8));
    const m = name.match(/^(.*)_lag(\d)$/);
    if (m) return `${FEATURE_TEXT[m[1]] || m[1]} (${m[2] === "0" ? "quý gần nhất" : `trễ ${m[2]} quý`})`;
    const pm = name.match(/^pat(?:\[(.+)\])?:(.+)$/);
    if (pm) return `Mẫu ${pm[2]}${pm[1] ? ` (ngành ${pm[1]})` : ""}`;
    return FEATURE_TEXT[name] || name;
  }
  function patternPill(pattern, words) {
    const itemset = pattern.some((t) => t.includes("."));
    const show = (t, i) => (itemset ? tokenCompact(t.replace(/\./g, "0")) : t);
    const title = words ? ` title="${esc(words.join(" → "))}"` : "";
    return `<span class="pattern-pill"${title}>${pattern.map((t, i) => `${i ? "→" : ""}<span class="${t.includes("1") ? "hot" : ""}">${esc(show(t, i))}</span>`).join("")}</span>${itemset && words ? ` <span class="small muted">${esc(words.join(" → "))}</span>` : ""}`;
  }

  // ------------------------------------------------------------------ risk
  async function renderRisk() {
    const root = $("#page-risk");
    root.innerHTML = loading();
    try {
      const d = await cached("risk", "/api/risk?top=600");
      if (!d.ready) { root.innerHTML = `<div class="card"><div class="empty">Chưa có mô hình cảnh báo. Chạy <code>python scripts/run_risk_pipeline.py</code>.</div></div>`; return; }
      state.threshold = d.threshold;
      const rows = envToObjects(d.table);
      const tp = rows[0]?.target_period, wp = rows[0]?.window_end_period;
      const alerts = rows.filter((r) => r.alert).length;
      const sel = d.selected || {};
      const test = envToObjects(d.test_metrics).find((m) => m.method_id === sel.method_id);
      const split = d.split_manifest || {};
      const pres = d.presentation || state.meta?.risk || {};
      const distressed = d.distressed ? envToObjects(d.distressed) : [];
      root.innerHTML = `
        <div class="grid g-5">
          ${tile("Quý dự báo", esc(tp || "–"), `Dữ liệu đến ${esc(wp || "–")}`)}
          ${tile("Doanh nghiệp được chấm", nfmt(rows.length, 0), `${esc(pres.coverage_text || "")}${distressed.length ? ` · thêm ${distressed.length} DN đang suy giảm` : ""}`)}
          ${tile("Vượt ngưỡng", `${alerts}`, `Ngưỡng ${nfmt(d.threshold, 3)} (tối ưu F1 trên validation)`)}
          ${tile("Mô hình đã chọn", esc(sel.method_id || "–"), `PR-AUC validation ${nfmt(sel.validation?.pr_auc, 3)}`)}
          ${tile("PR-AUC trên test", test ? nfmt(test.pr_auc, 3) : "–", test ? `KTC 95% [${nfmt(test.pr_auc_lo, 3)}; ${nfmt(test.pr_auc_hi, 3)}] · tỷ lệ nền ${nfmt(test.base_rate * 100, 1)}%` : "Chưa đánh giá")}
        </div>
        <div class="callout warn mt">Nhãn rủi ro: <b>${esc(pres.label_text || "")}</b>. Điểm là xếp hạng tương đối (không phải xác suất đã hiệu chỉnh), tính trước khi quý đích kết thúc, dựa trên ngày khả dụng ước tính theo hạn công bố (+45 ngày). Đây là backtest hồi cứu, không phải khuyến nghị đầu tư.</div>
        <div class="grid g-main mt">
          <div class="card flush">
            <div class="card-head"><div><h3>Xếp hạng rủi ro cho ${esc(tp || "")}</h3><p>Nhấn một dòng để xem hồ sơ và giải thích</p></div>
              <div class="right"><select class="input" id="risk-ind"><option value="">Tất cả ngành</option>${[...new Set(rows.map((r) => r.industry))].sort().map((i) => `<option>${esc(i)}</option>`).join("")}</select></div></div>
            <div class="table-wrap mt" id="risk-table"></div>
          </div>
          <div class="card">
            <div class="card-head"><div><h3>Điểm trung bình theo ngành</h3><p>Ngành có ít nhất 3 doanh nghiệp được chấm</p></div></div>
            <div id="risk-ind-chart"></div>
          </div>
        </div>
        ${distressed.length ? `<div class="card mt"><div class="card-head"><div><h3>Đang ở trạng thái suy giảm (${distressed.length} DN)</h3><p>LNST 4 quý gần nhất âm hoặc vốn chủ ≤ 0 tại ${esc(distressed[0].window_end_period)}: cảnh báo hiện hữu, không xếp hạng khởi phát</p></div></div><div class="small">${distressed.map((r) => `<a class="tk" href="#/company/${esc(r.ticker)}">${esc(r.ticker)}</a>`).join(" · ")}</div></div>` : ""}
        ${split.summary ? `<div class="card flush mt"><div class="card-head"><div><h3>Phân chia theo thời gian</h3><p>Train → validation → test → suy luận, có embargo để nhãn không rò rỉ qua mốc cắt</p></div></div><div class="table-wrap short mt" id="risk-split"></div></div>` : ""}`;
      const drawTable = () => {
        const ind = $("#risk-ind").value;
        const sub = rows.filter((r) => !ind || r.industry === ind);
        const cols = ["ticker", "short_name", "industry", "score", "window_end_period", "tokens"];
        const env = { kind: "table", columns: cols, rows: sub.map((r) => cols.map((c) => r[c])) };
        wireTable($("#risk-table"), env, {
          link: true,
          cell: (col, v) => {
            if (col === "score") { const [lv, tone] = riskLevel(v, d.threshold); return `<div class="bar-cell"><div class="track"><div class="fill" style="width:${Math.min(100, v * 100)}%;background:var(${{ critical: "--critical", high: "--serious", watch: "--warning", low: "--good" }[tone]})"></div></div><span class="v">${nfmt(v, 3)}</span>${badge(lv, tone)}</div>`; }
            if (col === "tokens") { try { const ts = JSON.parse(v).slice(-4); return `<span class="pattern-pill">${ts.map((t, i) => `${i ? "→" : ""}<span class="${t.includes("1") ? "hot" : ""}">${esc(pres.kind === "itemset" ? tokenCompact(t) : t)}</span>`).join("")}</span>`; } catch (_) { return v; } }
            return undefined;
          },
        });
      };
      $("#risk-ind").addEventListener("change", drawTable);
      drawTable();
      const bi = envToObjects(d.by_industry).filter((r) => r.companies >= 3).slice(0, 18);
      C.hbars($("#risk-ind-chart"), { labels: bi.map((r) => r.industry), values: bi.map((r) => r.mean_score), digits: 3, name: "Điểm TB",
        sub: bi.map((r) => `${r.companies} DN · ${r.alerts} cảnh báo`), colors: bi.map((r) => C.css(r.mean_score >= d.threshold ? "--serious" : "--series-1")),
        onClick: (i) => { $("#risk-ind").value = bi[i].industry; drawTable(); } });
      if (split.summary) {
        const cols = ["split", "samples", "companies", "positives", "positive_rate", "first_decision", "last_decision", "median_lead_days"];
        const env = { kind: "table", columns: cols, rows: split.summary.map((r) => cols.map((c) => r[c])) };
        wireTable($("#risk-split"), env, { cell: (col, v) => col === "positive_rate" ? (v === null ? "–" : nfmt(v * 100, 2) + "%") : (col.endsWith("decision") ? esc(String(v).slice(0, 10)) : undefined) });
      }
    } catch (e) { root.innerHTML = errorBox(e); }
  }

  // ------------------------------------------------------------------ patterns
  async function renderPatterns() {
    const root = $("#page-patterns");
    root.innerHTML = `<div class="filters"><div class="seg" id="pat-mode"><button data-m="industry" class="active">Ngưỡng theo ngành</button><button data-m="global">Ngưỡng toàn thị trường</button></div><span class="muted small">Tham số hiển thị: ${esc(state.meta?.risk?.pattern_text || "mẫu dài 2–3 quý liên tiếp, ≥ 5 cửa sổ, ≥ 3 doanh nghiệp, GR ≥ 2 (khai phá trên tập train).")}</span></div><div id="pat-body">${loading()}</div>`;
    const load = async (mode) => {
      $$("#pat-mode button").forEach((b) => b.classList.toggle("active", b.dataset.m === mode));
      const body = $("#pat-body");
      body.innerHTML = loading();
      try {
        const d = await cached("pat-" + mode, `/api/patterns?mode=${mode}`);
        if (!d.ready) { body.innerHTML = `<div class="card"><div class="empty">Chưa khai phá mẫu (bước 07).</div></div>`; return; }
        const legendTokens = d.legend;
        const inds = Object.keys(d.per_industry || {}).sort();
        body.innerHTML = `
          <div class="grid g-2">
            <div class="card">
              <div class="card-head"><div><h3>Bảng mã trạng thái quý</h3><p>${d.bits && d.bits.length > 3 ? `Mỗi quý ${d.bits.length} tín hiệu (1 = bật, 0 = tắt, x = thiếu số liệu): ${esc(d.bits.map((b) => `${b.id} = ${b.name}`).join(" · "))}. Ngưỡng phân vị 75/25 ${mode === "industry" ? "theo ngành ICB2, ngành < 12 DN lùi về ICB1 rồi toàn thị trường" : "toàn thị trường"}.` : `Mỗi quý mã hóa thành 3 bit: CFO âm · nợ/TS cao hơn phân vị 75 · biên LN thấp hơn phân vị 25 ${mode === "industry" ? "(phân vị trong ngành, ngành < 12 DN dùng ngưỡng chung)" : "(phân vị toàn thị trường)"}`}</p></div></div>
              <div class="token-seq">${legendTokens.map(([t, m]) => tokenSeq([{ token: t, meaning: m }], null, d.bits)).join("")}</div>
            </div>
            <div class="card"><div class="card-head"><div><h3>Phân bố trạng thái trên tập train</h3><p>Số quý-doanh nghiệp (đếm trong cửa sổ)</p></div></div><div id="pat-tokens"></div></div>
          </div>
          <div class="card flush mt">
            <div class="card-head"><div><h3>Mẫu emerging chung (pooled)</h3><p>Growth rate GR = hỗ trợ trong cửa sổ rủi ro / hỗ trợ trong cửa sổ bình thường. Mỗi cửa sổ đếm một lần.</p></div></div>
            <div class="table-wrap short mt" id="pat-emerging"></div>
          </div>
          ${inds.length ? `<div class="card flush mt">
            <div class="card-head"><div><h3>Mẫu emerging khai phá riêng theo ngành</h3><p>Cùng một chuỗi có thể là tín hiệu mạnh ở ngành này nhưng bình thường ở ngành khác</p></div>
              <div class="right"><select class="input" id="pat-ind">${inds.map((i) => `<option>${esc(i)}</option>`).join("")}</select></div></div>
            <div id="pat-ind-meta" class="small muted" style="padding:6px 20px 0"></div>
            <div class="table-wrap short mt" id="pat-ind-table"></div>
          </div>` : ""}`;
        const toks = d.tokens.slice(0, 8);
        const itemsetTokens = d.bits && d.bits.length > 3;
        C.hbars($("#pat-tokens"), { labels: toks.map((t) => (itemsetTokens ? `${t.token} · ${tokenCompact(t.token, d.bits)}` : `${t.token} · ${t.meaning}`)), values: toks.map((t) => t.count), digits: 0, name: "Số quý",
          sub: itemsetTokens ? toks.map((t) => t.meaning) : undefined });
        const patEnv = (list) => {
          const cols = ["pattern", "support_risk", "support_normal", "growth_rate", "count_risk", "companies_risk", "count"];
          if (list.some((p) => p.p_value !== undefined)) cols.splice(4, 0, "p_value");
          return { kind: "table", columns: cols, rows: list.map((p) => cols.map((c) => (c === "growth_rate" ? (p.gr ?? p.growth_rate) : c === "pattern" ? [p.pattern, p.words] : p[c]))) };
        };
        const patCell = (col, v, row) => {
          if (col === "pattern") return Array.isArray(v[0]) ? patternPill(v[0], v[1]) : patternPill(v);
          if (col === "p_value") return v === null || v === undefined ? "–" : (v < 0.001 ? v.toExponential(1) : nfmt(v, 3));
          if (col === "support_risk" || col === "support_normal") return nfmt(v * 100, 2) + "%";
          if (col === "growth_rate") return v === null ? `<b>∞</b> <span class="subtle small">(0 ở nhóm bình thường)</span>` : `<b>${nfmt(v, 2)}</b>`;
          return undefined;
        };
        Object.assign(state.labels, { p_value: "Fisher p", pattern: "Mẫu", support_risk: "Hỗ trợ (rủi ro)", support_normal: "Hỗ trợ (bình thường)", growth_rate: "GR", count_risk: "Cửa sổ rủi ro", companies_risk: "DN rủi ro", count: "Tổng cửa sổ" });
        wireTable($("#pat-emerging"), patEnv(d.emerging), { cell: patCell });
        if (inds.length) {
          const show = () => {
            const k = $("#pat-ind").value, g = d.per_industry[k];
            const mined = g.mined_in ? (g.mined_in === "all" ? " · ít ca rủi ro: dùng mẫu toàn thị trường" : g.mined_in.startsWith("sector:") ? ` · khai phá chung nhóm ngành cấp 1 ${g.mined_in.slice(7)}` : " · khai phá riêng ngành") : "";
            $("#pat-ind-meta").textContent = `${g.companies} doanh nghiệp · ${g.windows} cửa sổ train · ${g.risk_windows} cửa sổ rủi ro · ${g.emerging.length} mẫu emerging${mined}`;
            wireTable($("#pat-ind-table"), patEnv(g.emerging), { cell: patCell });
            if (!g.emerging.length) $("#pat-ind-table").innerHTML = `<div class="empty">Ngành này không có mẫu đạt ngưỡng hỗ trợ (quá ít cửa sổ rủi ro).</div>`;
          };
          const best = inds.slice().sort((a, b) => d.per_industry[b].emerging.length - d.per_industry[a].emerging.length)[0];
          $("#pat-ind").value = best;
          $("#pat-ind").addEventListener("change", show);
          show();
        }
      } catch (e) { body.innerHTML = errorBox(e); }
    };
    $$("#pat-mode button").forEach((b) => b.addEventListener("click", () => load(b.dataset.m)));
    load("industry");
  }

  // ------------------------------------------------------------------ evaluation
  async function renderEvaluation() {
    const root = $("#page-evaluation");
    root.innerHTML = loading();
    try {
      const d = await cached("eval", "/api/evaluation");
      const bm = d.benchmark;
      const nlpSplits = Object.keys(d.nlp);
      let html = `<div class="section-title" style="margin-top:0">Text-to-Pandas: benchmark ${esc(bm?.benchmark_version || "")}</div>`;
      if (bm) {
        html += `<div class="grid g-4">
          ${tile("Câu hỏi", bm.questions, `${Object.keys(bm.by_query_type).length} loại truy vấn · 60 họ mẫu`)}
          ${tile("Phân chia", `${bm.by_split.examples || 0} / ${bm.by_split.dev || 0} / ${bm.by_split.test || 0}`, "examples / dev / test (theo họ mẫu, không rò rỉ)")}
          ${tile("Cần thực thi", bm.by_action.execute || 0, `làm rõ ${bm.by_action.clarify || 0} · không dữ liệu ${bm.by_action.no_data || 0} · ngoài phạm vi ${bm.by_action.out_of_scope || 0}`)}
          ${tile("Chấm điểm", "Execution acc.", "So khớp kết quả thực thi (Spider/BIRD-style), dung sai 1e-4")}
        </div>`;
      }
      if (nlpSplits.length) {
        html += `<div class="filters mt"><div class="seg" id="ev-split">${nlpSplits.map((s, i) => `<button data-s="${s}" class="${s === "test" ? "active" : ""}">${{ dev: "Dev (bước 05)", test: "Test (bước 09)", stress: "Stress v1 (36)", stress_v2: "Stress v2 (38)", stress_v3: "Chat v3 (29, held-out)" }[s] || s}</button>`).join("")}</div></div>
          <div class="grid g-main"><div class="card"><div class="card-head"><div><h3>Độ chính xác theo phương pháp</h3><p>Execution accuracy trên câu cần thực thi · overall gồm cả hành động đúng</p></div></div><div id="ev-methods"></div></div>
          <div class="card flush"><div class="card-head"><div><h3>Chi tiết</h3></div></div><div class="table-wrap short mt" id="ev-summary"></div></div></div>
          <div class="card flush mt"><div class="card-head"><div><h3>Độ chính xác theo loại truy vấn</h3><p>Tỷ lệ đúng (overall) · màu đậm hơn = đúng nhiều hơn</p></div></div><div class="table-wrap mt" id="ev-types"></div></div>`;
      } else {
        html += `<div class="card mt"><div class="empty">Chưa chạy đánh giá NLP: <code>python scripts/evaluate_nlp.py --split dev</code></div></div>`;
      }
      if (d.nlp_lexicon) {
        html += `<div class="card mt"><div class="card-head"><div><h3>Ablation từ điển tài chính (rule_based)</h3><p>Bỏ từng tài nguyên từ vựng, cùng câu hỏi và cùng hợp đồng chấm điểm · * khác biệt có ý nghĩa so với đầy đủ (McNemar, p&lt;0,05)</p></div></div><div id="ev-lexicon"></div><div class="table-wrap short mt" id="ev-lexicon-table"></div></div>`;
      }
      const rb = d.robustness || {}, an = d.analysis || {};
      if (rb.before && rb.after) {
        html += `<div class="section-title">Độ bền với nhiễu, chi phí & phân loại lỗi</div>
          <div class="grid">
            <div class="card"><div class="card-head"><div><h3>Độ bền với nhiễu giữ nguyên nghĩa</h3><p>120 câu dev+test được viết lại kiểu người dùng thật: bỏ dấu, chữ thường, lỗi gõ, từ đệm, viết tắt chat. “Sau sửa” đo trên bản rút nhiễu mới chưa từng thấy; LLM trên mẫu 40 câu.</p></div></div><div id="ev-robust"></div></div>
            <div class="card flush"><div class="card-head"><div><h3>Chi phí mỗi câu (test)</h3><p>Độ trễ đầu–cuối gồm thời gian API thật · token LLM mỗi câu</p></div></div><div class="table-wrap short mt" id="ev-cost"></div></div>
          </div>
          <div class="card flush mt"><div class="card-head"><div><h3>Phân loại lỗi theo phương pháp</h3><p>Số câu theo kiểu sai. Thiếu từ điển và ví dụ (llm_schema, llm_dict), LLM chủ yếu <b>lấy sai tập dòng</b>; có đủ ngữ cảnh (llm_full), lỗi còn lại gần như chỉ là <b>quyết định từ chối/hỏi lại</b> — đúng chỗ bộ luật mạnh, nên bản lai kết hợp được cả hai.</p></div></div><div class="table-wrap short mt" id="ev-errors"></div></div>`;
      }
      const r = d.risk || {};
      html += `<div class="section-title">Cảnh báo sớm: tập test đóng băng (bước 09)</div>`;
      if (r.metrics) {
        html += `<div class="grid g-2">
          <div class="card"><div class="card-head"><div><h3>PR-AUC trên test, kèm KTC 95%</h3><p>Bootstrap theo doanh nghiệp (1000 lần). Đường dọc: tỷ lệ nền.</p></div></div><div id="ev-risk-forest"></div></div>
          <div class="card"><div class="card-head"><div><h3>Ablation: chênh lệch PR-AUC ghép cặp</h3><p>Xanh: tốt hơn có ý nghĩa · đỏ: kém hơn · xám: KTC chứa 0</p></div></div><div id="ev-ablation"></div></div>
        </div>
        <div class="card flush mt"><div class="card-head"><div><h3>Bảng chỉ số đầy đủ</h3><p>Ngưỡng cố định từ validation; không có huấn luyện hay tinh chỉnh trên test</p></div></div><div class="table-wrap short mt" id="ev-risk-table"></div></div>
        <div class="grid g-2 mt">
          <div class="card flush"><div class="card-head"><div><h3>Theo ngành (mô hình đã chọn)</h3></div></div><div class="table-wrap short mt" id="ev-risk-ind"></div></div>
          <div class="card flush"><div class="card-head"><div><h3>Theo nhóm mẫu & quý đích</h3></div></div><div class="table-wrap short mt" id="ev-risk-role"></div><div class="table-wrap short" id="ev-risk-period"></div></div>
        </div>`;
      } else html += `<div class="card"><div class="empty">Chưa đánh giá trên test.</div></div>`;
      root.innerHTML = html;

      const drawNlp = (split) => {
        $$("#ev-split button").forEach((b) => b.classList.toggle("active", b.dataset.s === split));
        const s = d.nlp[split].summary.methods;
        const ms = Object.keys(s);
        C.bars($("#ev-methods"), { labels: ms, unit: "%", height: 260, digits: 1,
          series: [{ name: "Execution acc.", values: ms.map((m) => s[m].execution_accuracy * 100) }, { name: "Action acc.", values: ms.map((m) => s[m].action_accuracy * 100), colorIndex: 2 }, { name: "Overall", values: ms.map((m) => s[m].overall_accuracy * 100), colorIndex: 6 }] });
        const cols = ["method", "questions", "execution_accuracy", "action_accuracy", "overall_accuracy", "runtime_error_rate", "mean_latency_ms"];
        Object.assign(state.labels, { method: "Phương pháp", questions: "Số câu", execution_accuracy: "Exec. acc", action_accuracy: "Action acc", overall_accuracy: "Overall", runtime_error_rate: "Lỗi chạy", mean_latency_ms: "Độ trễ TB (ms)", query_type: "Loại truy vấn" });
        wireTable($("#ev-summary"), { kind: "table", columns: cols, rows: ms.map((m) => [m, ...cols.slice(1).map((c) => s[m][c] ?? null)]) },
          { cell: (col, v) => (col.endsWith("accuracy") || col === "runtime_error_rate") ? (v === null ? "–" : nfmt(v * 100, 1) + "%") : (col === "mean_latency_ms" ? nfmt(v, 0) : (col === "questions" ? String(v) : undefined)) });
        const bt = d.nlp[split].by_type;
        wireTable($("#ev-types"), bt, { cell: (col, v) => col === "query_type" ? esc(QTYPE[v] || v) : (typeof v === "number") ? `<span style="display:inline-block;min-width:54px;padding:2px 6px;border-radius:5px;background:color-mix(in srgb, var(--series-1) ${Math.round(v * 55)}%, transparent)">${nfmt(v * 100, 0)}%</span>` : undefined });
      };
      if (nlpSplits.length) {
        $$("#ev-split button").forEach((b) => b.addEventListener("click", () => drawNlp(b.dataset.s)));
        drawNlp(nlpSplits.includes("test") ? "test" : nlpSplits[0]);
      }
      if (d.nlp_lexicon) {
        const L = d.nlp_lexicon.splits, vs = Object.keys(d.nlp_lexicon.variants);
        const VN = { full: "Đầy đủ", no_synonyms: "Bỏ đồng nghĩa/viết tắt", no_aliases: "Bỏ alias DN/ngành", no_lexicon: "Bỏ cả hai" };
        const SPL = { dev: "Dev (60)", test: "Test (60)", stress: "Stress v1 (36)", stress_v2: "Stress v2 (38)" };
        const sp = Object.keys(L);
        C.bars($("#ev-lexicon"), { labels: vs.map((v) => VN[v] || v), unit: "%", height: 240, digits: 1,
          series: sp.map((s, i) => ({ name: SPL[s] || s, values: vs.map((v) => L[s][v].overall_accuracy * 100), colorIndex: [0, 2, 6, 3][i] })) });
        const cols = ["variant", ...sp];
        Object.assign(state.labels, { variant: "Biến thể", ...SPL });
        wireTable($("#ev-lexicon-table"), { kind: "table", columns: cols, rows: vs.map((v) => [VN[v] || v, ...sp.map((s) => L[s][v])]) },
          { cell: (col, v) => (v && typeof v === "object") ? `${nfmt(v.overall_accuracy * 100, 1)}%${v.vs_full.p_value < 0.05 && v.vs_full.lost ? ` <span class="muted">* −${v.vs_full.lost} câu, p=${nfmt(v.vs_full.p_value, 3)}</span>` : ""}` : undefined });
      }
      if (rb.before && rb.after) {
        const P = { original: "Gốc", no_diacritics: "Bỏ dấu", lowercase: "Chữ thường", typo: "Lỗi gõ", filler: "Từ đệm", teencode: "Viết tắt", chat_style: "Kiểu chat", chat_style_typo: "Chat + lỗi gõ" };
        const B = envToObjects(rb.before), A = envToObjects(rb.after), Lm = rb.llm ? envToObjects(rb.llm) : [];
        const keys = Object.keys(P).filter((k) => B.some((x) => x.perturbation === k));
        const get = (arr, k, m) => { const x = arr.find((o) => o.perturbation === k && (!m || o.method === m)); return x ? x.accuracy * 100 : null; };
        const series = [{ name: "Luật – trước khi sửa", values: keys.map((k) => get(B, k)) },
                        { name: "Luật – sau khi sửa (nhiễu mới)", values: keys.map((k) => get(A, k)), colorIndex: 2 }];
        [...new Set(Lm.map((x) => x.method))].forEach((m, i) => series.push({ name: `${m} (mẫu 40)`, values: keys.map((k) => get(Lm, k, m)), colorIndex: [6, 3][i] ?? 4 }));
        C.bars($("#ev-robust"), { labels: keys.map((k) => P[k]), unit: "%", height: 290, digits: 1, series, values: false });
      }
      if (an.cost) {
        const cost = envToObjects(an.cost).filter((x) => x.split === "test");
        const cols = ["method", "llm_share", "latency_p50_ms", "latency_p95_ms", "input_tokens_per_q", "output_tokens_per_q"];
        Object.assign(state.labels, { llm_share: "Gọi LLM", latency_p50_ms: "p50 (ms)", latency_p95_ms: "p95 (ms)", input_tokens_per_q: "Token vào/câu", output_tokens_per_q: "Token ra/câu" });
        wireTable($("#ev-cost"), { kind: "table", columns: cols, rows: cost.map((x) => cols.map((c) => x[c])) },
          { cell: (col, v) => col === "llm_share" ? nfmt(v * 100, 0) + "%" : (col === "method" ? undefined : nfmt(v, 0)) });
      }
      if (an.errors) {
        const ERR = { correct: "Đúng", over_refusal: "Từ chối câu trả lời được", unsupported_answer: "Trả lời câu lẽ ra từ chối", wrong_refusal_type: "Từ chối sai loại", runtime_error: "Mã lỗi", llm_unavailable: "LLM lỗi", wrong_rows: "Sai tập dòng", wrong_values: "Sai giá trị", wrong_scalar: "Sai số đơn", other: "Khác" };
        const SPL = { dev: "Dev", test: "Test", stress_v1: "Stress v1", stress_v2: "Stress v2", stress_v3: "Chat v3" };
        const rows = envToObjects(an.errors).filter((x) => x.split !== "dev");
        const cols = ["split", "method", ...Object.keys(ERR).filter((k) => an.errors.columns.includes(k))];
        Object.assign(state.labels, { split: "Bộ câu hỏi" }, ERR);
        wireTable($("#ev-errors"), { kind: "table", columns: cols, rows: rows.map((x) => cols.map((c) => x[c])) },
          { cell: (col, v) => col === "split" ? esc(SPL[v] || v) : (col === "correct" ? `<b>${Math.round(v)}</b>` : (typeof v === "number" ? (v ? `<span class="badge high">${Math.round(v)}</span>` : `<span class="subtle">0</span>`) : undefined)) });
      }
      if (r.metrics) {
        const m = envToObjects(r.metrics);
        C.forest($("#ev-risk-forest"), { labels: m.map((x) => `${x.method_id} · ${x.label}`), est: m.map((x) => x.pr_auc), lo: m.map((x) => x.pr_auc_lo), hi: m.map((x) => x.pr_auc_hi), ref: m[0]?.base_rate ?? 0 });
        const a = envToObjects(r.ablation);
        if (a.length) C.forest($("#ev-ablation"), { labels: a.map((x) => x.comparison), est: a.map((x) => x.delta_pr_auc), lo: a.map((x) => x.ci_low), hi: a.map((x) => x.ci_high), ref: 0, notes: a.map((x) => `${x.question} · P(Δ≤0) = ${nfmt(x.p_delta_le_0, 3)}`) });
        const cols = ["method_id", "label", "pr_auc", "roc_auc", "f1", "precision", "recall", "brier", "alerts", "threshold"];
        wireTable($("#ev-risk-table"), { kind: "table", columns: cols, rows: m.map((x) => cols.map((c) => x[c])) }, { cell: (col, v) => ["pr_auc", "roc_auc", "f1", "precision", "recall", "brier", "threshold"].includes(col) ? nfmt(v, 3) : undefined });
        const metricCell = (col, v) => ["pr_auc", "roc_auc", "f1", "precision", "recall", "brier"].includes(col) ? nfmt(v, 3) : (col === "base_rate" ? nfmt(v * 100, 1) + "%" : undefined);
        const pick = (env, keep) => env ? { kind: "table", columns: keep, rows: envToObjects(env).map((x) => keep.map((c) => x[c] ?? null)) } : null;
        if (r.by_industry) wireTable($("#ev-risk-ind"), pick(r.by_industry, ["industry", "n", "positives", "base_rate", "pr_auc", "recall", "precision"]), { cell: metricCell });
        if (r.by_role) wireTable($("#ev-risk-role"), pick(r.by_role, ["sample_role", "n", "positives", "base_rate", "pr_auc", "recall"]), { cell: (c, v) => c === "sample_role" ? (ROLE[v] || v) : metricCell(c, v) });
        if (r.by_period) wireTable($("#ev-risk-period"), pick(r.by_period, ["target_period", "n", "positives", "base_rate", "pr_auc", "recall"]), { cell: metricCell });
      }
    } catch (e) { root.innerHTML = errorBox(e); }
  }

  // ------------------------------------------------------------------ methodology
  async function renderMethod() {
    const root = $("#page-method");
    root.innerHTML = loading();
    try {
      const d = await cached("method", "/api/methodology");
      const fm = d.features_manifest || {};
      const rc = d.risk_config || {};
      const steps = [
        ["Môi trường", "Python 3.10–3.13, cấu hình YAML, kiểm tra phiên bản và đường dẫn dự án."],
        ["Thu thập", "API công khai CafeF (BCTC quý 2021–2025) và VNDirect (ICB). Lưu snapshot thô có checksum, không ghi đè."],
        ["Chuẩn hóa", "Ánh xạ chỉ tiêu, kiểm tra cân đối kế toán, chọn một cơ sở báo cáo cho mỗi DN, đánh dấu chất lượng."],
        ["Đặc trưng", "Bảng df (quý) và dfy (năm), tỷ số tài chính, độ trễ theo period_index, ngày khả dụng ước tính."],
        ["Benchmark NLP", "180 câu hỏi từ 60 họ mẫu, 20 loại truy vấn; mã vàng độc lập; tách examples/dev/test theo họ."],
        ["Text-to-Pandas", "Hiểu câu hỏi (luật + schema linking) và/hoặc LLM (Gemini) với schema, từ điển, ví dụ truy hồi, tự sửa lỗi."],
        ["Tập rủi ro", state.meta?.risk?.dataset_text || "Cửa sổ 4 quý, nhãn LNST<0 và CFO<0 quý sau; chia theo thời gian với embargo."],
        ["Khai phá mẫu", state.meta?.risk?.mining_text || "Mã hóa 3 bit theo phân vị ngành; liệt kê mẫu liên tiếp dài 2–3; growth rate rủi ro/bình thường."],
        ["Chọn mô hình", state.meta?.risk?.models_text || "P0, B0–B4, C1: hồi quy logistic + đặc trưng mẫu; chọn bằng PR-AUC validation; ngưỡng F1."],
        ["Kiểm định cuối", "Chỉ nạp bundle đã lưu; PR-AUC với KTC bootstrap theo DN; ablation ghép cặp."],
        ["Ứng dụng", "FastAPI + giao diện web: hỏi đáp, hồ sơ DN, cảnh báo, mẫu, đánh giá. Không huấn luyện khi chat."],
      ];
      root.innerHTML = `
        <div class="steps">${steps.map(([h, p]) => `<div class="step"><h4>${esc(h)}</h4><p>${esc(p)}</p></div>`).join("")}</div>
        <div class="grid g-2 mt">
          <div class="card prose">
            <div class="card-head"><div><h3>Giao thức cảnh báo sớm</h3></div></div>
            <dl class="kv">
              <dt>Nhãn</dt><dd>Quý t+1 có LNST &lt; 0 và CFO &lt; 0</dd>
              <dt>Cửa sổ</dt><dd>${esc(rc.window || 4)} quý liên tiếp kết thúc tại t</dd>
              <dt>Thời điểm quyết định</dt><dd>Ngày khả dụng ước tính của quý t (hạn công bố + 15 ngày đệm = 45 ngày, Thông tư 96/2020/TT-BTC), trước khi quý t+1 kết thúc</dd>
              <dt>Mốc chia</dt><dd>Train fit &lt; ${esc(rc.splits?.train_fit_cutoff || "")}; chọn mô hình &lt; ${esc(rc.splits?.selection_cutoff || "")}; test đánh giá đến ${esc(rc.splits?.evaluation_as_of || "")}</dd>
              <dt>Embargo</dt><dd>Mẫu có nhãn chưa khả dụng tại mốc cắt bị loại khỏi tập trước</dd>
              <dt>Tín hiệu mẫu</dt><dd>CFO âm · nợ/TS &gt; phân vị ${Math.round((rc.encoder?.q_high || 0.75) * 100)} · biên LN &lt; phân vị ${Math.round((rc.encoder?.q_low || 0.25) * 100)}</dd>
              <dt>Thống kê</dt><dd>Bootstrap ${esc(rc.bootstrap?.resamples || 1000)} lần theo doanh nghiệp (các cửa sổ cùng DN phụ thuộc nhau)</dd>
            </dl>
          </div>
          <div class="card prose">
            <div class="card-head"><div><h3>Giới hạn cần biết</h3></div></div>
            <ul>
              <li>Ngày công bố thực tế không có trong nguồn; dùng hạn luật định làm proxy nên kết quả là <b>backtest hồi cứu</b>, không phải point-in-time.</li>
              <li>Phân ngành ICB là phân ngành hiện hành, không phải lịch sử ngành.</li>
              <li>Nhóm ứng viên rủi ro được chọn có chủ đích; nhóm đối chứng và tổng thể thị trường giúp giảm thiên lệch, kết quả theo nhóm được báo cáo riêng.</li>
              <li>Ngân hàng, bảo hiểm, chứng khoán (ICB 8300/8500/8700) bị loại vì cấu trúc báo cáo khác.</li>
              <li>Điểm rủi ro dùng để xếp hạng, không phải xác suất đã hiệu chỉnh; không phải khuyến nghị đầu tư.</li>
              <li>Trợ lý chỉ trả lời trên dữ liệu đã đóng băng; câu hỏi ngoài phạm vi được từ chối thay vì đoán.</li>
            </ul>
          </div>
        </div>
        ${d.coverage ? `<div class="card flush mt"><div class="card-head"><div><h3>Độ phủ dữ liệu theo ngành</h3><p>${esc(fm.feature_version || "")} · ${esc(fm.created_at || "")}</p></div></div><div class="table-wrap short mt" id="m-cov"></div></div>` : ""}
        <div class="card flush mt"><div class="card-head"><div><h3>Từ điển dữ liệu</h3><p>Các cột trong df/dfy mà trợ lý và LLM được phép dùng</p></div></div><div class="table-wrap short mt" id="m-dict"></div></div>`;
      if (d.coverage) wireTable($("#m-cov"), d.coverage);
      const dict = d.dictionary || {};
      const rows = Object.entries(dict).map(([k, v]) => [k, typeof v === "string" ? v : (v.description || v.label || ""), typeof v === "object" ? (v.unit || "") : "", typeof v === "object" ? (v.table || "") : ""]);
      wireTable($("#m-dict"), { kind: "table", columns: ["column", "description", "unit", "table"], rows });
    } catch (e) { root.innerHTML = errorBox(e); }
  }

  // ------------------------------------------------------------------ global search & theme
  function initSearch() {
    const input = $("#global-search"), box = $("#search-results");
    let timer, items = [], focus = -1;
    const close = () => { box.classList.add("hidden"); focus = -1; };
    const paint = () => {
      box.innerHTML = items.map((r, i) => `<button class="${i === focus ? "focus" : ""}" data-t="${esc(r.ticker)}"><span class="tk">${esc(r.ticker)}</span><span>${esc(r.short_name || "")}</span><span class="subtle small" style="margin-left:auto">${esc(r.industry || "")}</span></button>`).join("") || `<div class="empty" style="padding:14px">Không tìm thấy</div>`;
      box.classList.remove("hidden");
    };
    input.addEventListener("input", () => {
      clearTimeout(timer);
      const q = input.value.trim();
      if (!q) { close(); return; }
      timer = setTimeout(async () => {
        const d = await api(`/api/companies?q=${encodeURIComponent(q)}&limit=8`);
        items = envToObjects(d.table); focus = items.length ? 0 : -1; paint();
      }, 160);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { focus = Math.min(items.length - 1, focus + 1); paint(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { focus = Math.max(0, focus - 1); paint(); e.preventDefault(); }
      else if (e.key === "Enter" && items[focus]) { go(`#/company/${items[focus].ticker}`); input.value = ""; close(); input.blur(); }
      else if (e.key === "Escape") { close(); input.blur(); }
    });
    box.addEventListener("mousedown", (e) => { const b = e.target.closest("[data-t]"); if (b) { go(`#/company/${b.dataset.t}`); input.value = ""; close(); } });
    input.addEventListener("blur", () => setTimeout(close, 150));
    document.addEventListener("keydown", (e) => { if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) { e.preventDefault(); input.focus(); } });
  }
  function initTheme() {
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      localStorage.setItem("fa-theme", next);
      // Redraw visible charts with the new tokens.
      $$(".chart").forEach((c) => c._ro && c._ro.disconnect());
      Object.keys(rendered).forEach((k) => { if (k !== "assistant") delete rendered[k]; });
      route();
    });
  }

  async function init() {
    initTheme();
    initSearch();
    $$("#nav button").forEach((b) => b.addEventListener("click", () => go(`#/${b.dataset.page}`)));
    try {
      state.meta = await api("/api/meta");
    } catch (e) {
      $("#page-overview").innerHTML = errorBox(e); $("#page-overview").classList.add("active"); return;
    }
    for (const m of state.meta.metrics) { state.labels[m.id] = m.label; state.units[m.id] = m.unit; }
    state.units.net_income_quarter_sum = "tỷ đồng";
    const v = state.meta.versions;
    $("#sidebar-foot").innerHTML = `
      <div class="row"><span>Dữ liệu</span><code>${esc(v.features)}</code></div>
      <div class="row"><span>Mô hình</span><code>${esc(v.risk || "–")}</code></div>
      <div class="row"><span>Kỳ mới nhất</span><code>${esc(state.meta.latest_period)}</code></div>
      <div class="row"><span>LLM</span><span>${state.meta.llm_available ? `${llmName(state.meta)} ✓` : "luật (chưa có khóa)"}</span></div>`;
    window.addEventListener("hashchange", route);
    route();
  }
  init();
})();
