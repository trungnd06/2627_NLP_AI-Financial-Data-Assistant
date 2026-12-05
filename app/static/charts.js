// Small SVG chart kit: line, bar (vertical/horizontal), grouped bar, forest (CI) plot.
// Thin marks, recessive grid, one y-axis, hover tooltips, colors from CSS tokens in fixed order.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const SLOTS = 8;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const color = (i) => css(`--series-${(i % SLOTS) + 1}`);
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const nf = (d) => new Intl.NumberFormat("vi-VN", { maximumFractionDigits: d, minimumFractionDigits: 0 });
  function fmt(v, unit = "", digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    const a = Math.abs(v);
    const d = digits ?? (a >= 1000 ? 0 : a >= 100 ? 1 : 2);
    const s = nf(d).format(v);
    if (!unit) return s;
    if (unit === "%") return s + "%";
    return s + " " + unit;
  }
  function compact(v) {
    const a = Math.abs(v);
    if (a >= 1e6) return nf(1).format(v / 1e6) + " tr";
    if (a >= 1e4) return nf(1).format(v / 1e3) + "K";
    return nf(a < 10 ? 2 : 0).format(v);
  }
  function niceTicks(min, max, count = 5) {
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const step0 = Math.pow(10, Math.floor(Math.log10(span / count)));
    const err = (count * step0) / span;
    const step = step0 * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
    const lo = Math.floor(min / step) * step, hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let t = lo; t <= hi + step / 2; t += step) ticks.push(+t.toFixed(10));
    return ticks;
  }

  // ------------------------------------------------------------- tooltip
  let tip;
  function showTip(evt, html) {
    if (!tip) { tip = document.createElement("div"); tip.className = "tooltip"; document.body.appendChild(tip); }
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14, r = tip.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const row = (c, k, v) => `<div class="t-row"><span class="k">${c ? `<i style="background:${c}"></i>` : ""}${esc(k)}</span><b>${esc(v)}</b></div>`;

  function legend(container, items, square) {
    if (items.length < 2) return;
    const lg = document.createElement("div");
    lg.className = "legend";
    lg.innerHTML = items.map((it) => `<span><i class="${square ? "sq" : ""}" style="background:${it.color}"></i>${esc(it.name)}</span>`).join("");
    container.appendChild(lg);
  }

  function frame(container, height) {
    container.innerHTML = "";
    container.classList.add("chart");
    const width = Math.max(container.clientWidth || 600, 280);
    return { width, height };
  }

  function observe(container, draw) {
    draw();
    if (container._ro) container._ro.disconnect();
    let last = container.clientWidth;
    const ro = new ResizeObserver(() => {
      const w = container.clientWidth;
      if (Math.abs(w - last) > 4) { last = w; draw(); }
    });
    ro.observe(container);
    container._ro = ro;
  }

  // ------------------------------------------------------------- line
  // opts: {labels:[x], series:[{name, values, colorIndex}], unit, height, zero, digits}
  function line(container, opts) {
    observe(container, () => drawLine(container, opts));
  }
  function drawLine(container, opts) {
    const H = opts.height || 260;
    const { width } = frame(container, H);
    const series = opts.series.filter((s) => s.values.some((v) => v !== null && !Number.isNaN(v)));
    legend(container, series.map((s, i) => ({ name: s.name, color: color(s.colorIndex ?? i) })));
    if (!series.length) { container.insertAdjacentHTML("beforeend", `<div class="empty">Không có dữ liệu</div>`); return; }
    const labels = opts.labels;
    const vals = series.flatMap((s) => s.values).filter((v) => v !== null && !Number.isNaN(v));
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (opts.zero !== false) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const ticks = niceTicks(lo, hi, 5);
    lo = ticks[0]; hi = ticks[ticks.length - 1];
    const tickLabels = ticks.map((t) => compact(t) + (opts.unit === "%" ? "%" : ""));
    const left = Math.max(...tickLabels.map((t) => t.length)) * 6.6 + 14, right = 16, top = 10, bottom = 26;
    const svg = el("svg", { viewBox: `0 0 ${width} ${H}`, height: H, role: "img", "aria-label": opts.title || "line chart" }, container);
    const iw = width - left - right, ih = H - top - bottom;
    const x = (i) => left + (labels.length === 1 ? iw / 2 : (i * iw) / (labels.length - 1));
    const y = (v) => top + ih - ((v - lo) / (hi - lo)) * ih;
    ticks.forEach((t, i) => {
      el("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), class: t === 0 ? "axis-line" : "grid-line" }, svg);
      el("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = tickLabels[i];
    });
    const every = Math.max(1, Math.ceil(labels.length / Math.floor(iw / 62)));
    const lastIdx0 = labels.length - 1, lastRegular = lastIdx0 - (lastIdx0 % every);
    labels.forEach((l, i) => {
      const isLast = i === lastIdx0;
      if (i % every && !(isLast && lastIdx0 - lastRegular >= Math.max(2, every * 0.75))) return;
      el("text", { x: x(i), y: H - 6, "text-anchor": isLast && labels.length > 1 ? "end" : (i === 0 && labels.length > 1 ? "start" : "middle"), class: "tick" }, svg).textContent = l;
    });
    series.forEach((s, si) => {
      const c = color(s.colorIndex ?? si);
      let d = "", pen = false;
      s.values.forEach((v, i) => {
        if (v === null || Number.isNaN(v)) { pen = false; return; }
        d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`; pen = true;
      });
      if (series.length === 1 && opts.area !== false) {
        const first = s.values.findIndex((v) => v !== null), lastI = s.values.length - 1 - [...s.values].reverse().findIndex((v) => v !== null);
        const base = y(Math.max(lo, Math.min(0, hi)));
        el("path", { d: `${d}L${x(lastI)},${base}L${x(first)},${base}Z`, fill: c, opacity: 0.1 }, svg);
      }
      el("path", { d, fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      const lastIdx = s.values.length - 1 - [...s.values].reverse().findIndex((v) => v !== null && !Number.isNaN(v));
      el("circle", { cx: x(lastIdx), cy: y(s.values[lastIdx]), r: 4, fill: c, stroke: css("--surface-1"), "stroke-width": 2 }, svg);
      if (series.length <= 4 && opts.endLabels !== false) {
        el("text", { x: Math.min(x(lastIdx) + 7, width - 2), y: y(s.values[lastIdx]) - 8, "text-anchor": "end", class: "dlabel" }, svg)
          .textContent = fmt(s.values[lastIdx], opts.unit, opts.digits);
      }
    });
    // crosshair
    const hl = el("line", { y1: top, y2: top + ih, class: "hover-line", visibility: "hidden" }, svg);
    const dots = series.map((s, si) => el("circle", { r: 4.5, fill: color(s.colorIndex ?? si), stroke: css("--surface-1"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: left, y: top, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * width;
      const i = Math.max(0, Math.min(labels.length - 1, Math.round(((px - left) / iw) * (labels.length - 1))));
      hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.setAttribute("visibility", "visible");
      let html = `<div class="t-title">${esc(labels[i])}</div>`;
      series.forEach((s, si) => {
        const v = s.values[i];
        const dot = dots[si];
        if (v === null || Number.isNaN(v)) { dot.setAttribute("visibility", "hidden"); }
        else { dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(v)); dot.setAttribute("visibility", "visible"); }
        html += row(color(s.colorIndex ?? si), s.name, fmt(v, opts.unit, opts.digits));
      });
      showTip(e, html);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); hl.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
  }

  // ------------------------------------------------------------- vertical bars (single or grouped)
  // opts: {labels, series:[{name, values}], unit, height, colorBy:'series'|'sign', highlight:index}
  function bars(container, opts) {
    observe(container, () => drawBars(container, opts));
  }
  function drawBars(container, opts) {
    const H = opts.height || 260;
    const { width } = frame(container, H);
    const series = opts.series;
    if (series.length > 1) legend(container, series.map((s, i) => ({ name: s.name, color: color(s.colorIndex ?? i) })), true);
    const labels = opts.labels;
    const vals = series.flatMap((s) => s.values).filter((v) => v !== null && !Number.isNaN(v));
    if (!vals.length) { container.insertAdjacentHTML("beforeend", `<div class="empty">Không có dữ liệu</div>`); return; }
    const ticks = niceTicks(Math.min(0, ...vals), Math.max(0, ...vals), 5);
    const lo = ticks[0], hi = ticks[ticks.length - 1];
    const tickLabels = ticks.map((t) => compact(t) + (opts.unit === "%" ? "%" : ""));
    const left = Math.max(...tickLabels.map((t) => t.length)) * 6.6 + 14, right = 10, top = 16, bottom = 28;
    const svg = el("svg", { viewBox: `0 0 ${width} ${H}`, height: H, role: "img" }, container);
    const iw = width - left - right, ih = H - top - bottom;
    const y = (v) => top + ih - ((v - lo) / (hi - lo)) * ih;
    ticks.forEach((t, i) => {
      el("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), class: t === 0 ? "axis-line" : "grid-line" }, svg);
      el("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = tickLabels[i];
    });
    const band = iw / labels.length;
    const groupW = Math.min(band * 0.72, 24 * series.length + 2 * (series.length - 1));
    const bw = Math.min(24, (groupW - 2 * (series.length - 1)) / series.length);
    const every = Math.max(1, Math.ceil(labels.length / Math.floor(iw / 46)));
    labels.forEach((l, i) => {
      if (i % every) return;
      el("text", { x: left + band * (i + 0.5), y: H - 8, "text-anchor": "middle", class: "tick" }, svg).textContent = l;
    });
    const showValues = labels.length * series.length <= 14 && opts.values !== false;
    labels.forEach((l, i) => {
      const gx = left + band * (i + 0.5) - (bw * series.length + 2 * (series.length - 1)) / 2;
      series.forEach((s, si) => {
        const v = s.values[i];
        if (v === null || Number.isNaN(v)) return;
        let c = color(s.colorIndex ?? si);
        if (opts.colorBy === "sign") c = v < 0 ? css("--critical") : color(0);
        if (opts.highlight !== undefined && opts.highlight !== i && series.length === 1) c = css("--line-strong");
        const x0 = gx + si * (bw + 2), y0 = y(Math.max(0, v)), y1 = y(Math.min(0, v));
        const h = Math.max(1, y1 - y0), r = Math.min(4, h / 2, bw / 2);
        const d = v >= 0
          ? `M${x0},${y1}V${y0 + r}Q${x0},${y0} ${x0 + r},${y0}H${x0 + bw - r}Q${x0 + bw},${y0} ${x0 + bw},${y0 + r}V${y1}Z`
          : `M${x0},${y0}V${y1 - r}Q${x0},${y1} ${x0 + r},${y1}H${x0 + bw - r}Q${x0 + bw},${y1} ${x0 + bw},${y1 - r}V${y0}Z`;
        el("path", { d, fill: c }, svg);
        if (showValues) {
          el("text", { x: x0 + bw / 2, y: v >= 0 ? y0 - 5 : y1 + 12, "text-anchor": "middle", class: "dlabel" }, svg).textContent = compact(v);
        }
      });
      const hit = el("rect", { x: left + band * i, y: top, width: band, height: ih, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (e) => {
        let html = `<div class="t-title">${esc(opts.tipLabels ? opts.tipLabels[i] : l)}</div>`;
        series.forEach((s, si) => { html += row(series.length > 1 ? color(s.colorIndex ?? si) : null, s.name, fmt(s.values[i], opts.unit, opts.digits)); });
        showTip(e, html);
      });
      hit.addEventListener("mouseleave", hideTip);
      if (opts.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onClick(i)); }
    });
  }

  // ------------------------------------------------------------- horizontal bars
  // opts: {labels, values, unit, max, colors:[css color per row], sub:[text], onClick}
  function hbars(container, opts) {
    observe(container, () => drawHbars(container, opts));
  }
  function drawHbars(container, opts) {
    const rowH = 30;
    const n = opts.labels.length;
    const H = n * rowH + 8;
    const { width } = frame(container, H);
    if (!n) { container.innerHTML = `<div class="empty">Không có dữ liệu</div>`; return; }
    const labelW = Math.min(170, Math.max(...opts.labels.map((l) => String(l).length)) * 7.2 + 10);
    const valueW = 70;
    const svg = el("svg", { viewBox: `0 0 ${width} ${H}`, height: H, role: "img" }, container);
    const vals = opts.values.map((v) => (v === null ? 0 : v));
    const lo = Math.min(0, ...vals), hi = opts.max ?? Math.max(0, ...vals);
    const iw = width - labelW - valueW;
    const x = (v) => labelW + ((v - lo) / (hi - lo || 1)) * iw;
    if (lo < 0) el("line", { x1: x(0), x2: x(0), y1: 0, y2: H, class: "axis-line" }, svg);
    opts.labels.forEach((l, i) => {
      const yc = i * rowH + rowH / 2 + 4;
      el("text", { x: labelW - 10, y: yc + 4, "text-anchor": "end", class: "tick", style: "font-size:12px;fill:var(--ink)" }, svg).textContent = l;
      const v = opts.values[i];
      if (v !== null && !Number.isNaN(v)) {
        const x0 = x(Math.min(0, v)), x1 = x(Math.max(0, v)), h = 14, w = Math.max(1, x1 - x0), r = Math.min(4, w / 2);
        const yt = yc - h / 2;
        const c = opts.colors ? opts.colors[i] : color(0);
        const d = v >= 0
          ? `M${x0},${yt}H${x1 - r}Q${x1},${yt} ${x1},${yt + r}V${yt + h - r}Q${x1},${yt + h} ${x1 - r},${yt + h}H${x0}Z`
          : `M${x1},${yt}H${x0 + r}Q${x0},${yt} ${x0},${yt + r}V${yt + h - r}Q${x0},${yt + h} ${x0 + r},${yt + h}H${x1}Z`;
        el("path", { d, fill: c }, svg);
        el("text", { x: (v >= 0 ? x1 : x0) + (v >= 0 ? 6 : -6), y: yc + 4, "text-anchor": v >= 0 ? "start" : "end", class: "dlabel" }, svg)
          .textContent = fmt(v, opts.unit, opts.digits);
      }
      const hit = el("rect", { x: 0, y: i * rowH + 4, width, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (e) => showTip(e, `<div class="t-title">${esc(l)}</div>${row(null, opts.name || "Giá trị", fmt(v, opts.unit, opts.digits))}${opts.sub ? `<div class="muted small">${esc(opts.sub[i])}</div>` : ""}`));
      hit.addEventListener("mouseleave", hideTip);
      if (opts.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onClick(i)); }
    });
  }

  // ------------------------------------------------------------- forest plot (estimate + CI)
  // opts: {labels, est, lo, hi, unit, ref: 0}
  function forest(container, opts) {
    observe(container, () => drawForest(container, opts));
  }
  function drawForest(container, opts) {
    const rowH = 34, n = opts.labels.length, H = n * rowH + 30;
    const { width } = frame(container, H);
    const labelW = Math.min(260, Math.max(...opts.labels.map((l) => String(l).length)) * 6.8 + 12);
    const all = [...opts.lo, ...opts.hi, ...opts.est, opts.ref ?? 0].filter((v) => v !== null && !Number.isNaN(v));
    const ticks = niceTicks(Math.min(...all), Math.max(...all), 5);
    const lo = ticks[0], hi = ticks[ticks.length - 1];
    const svg = el("svg", { viewBox: `0 0 ${width} ${H}`, height: H }, container);
    const iw = width - labelW - 20;
    const x = (v) => labelW + ((v - lo) / (hi - lo)) * iw;
    ticks.forEach((t) => {
      el("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 24, class: t === (opts.ref ?? 0) ? "axis-line" : "grid-line" }, svg);
      el("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "tick" }, svg).textContent = fmt(t, "", 2);
    });
    const ref = opts.ref ?? 0;
    el("line", { x1: x(ref), x2: x(ref), y1: 0, y2: H - 24, stroke: css("--ink-3"), "stroke-width": 1.5 }, svg);
    opts.labels.forEach((l, i) => {
      const yc = i * rowH + rowH / 2;
      el("text", { x: labelW - 10, y: yc + 4, "text-anchor": "end", class: "tick", style: "font-size:12px;fill:var(--ink)" }, svg).textContent = l;
      const ok = opts.lo[i] !== null && opts.hi[i] !== null;
      const sig = ok && (opts.lo[i] > (opts.ref ?? 0) || opts.hi[i] < (opts.ref ?? 0));
      const c = sig ? (opts.est[i] > 0 ? css("--good") : css("--critical")) : css("--ink-3");
      if (ok) el("line", { x1: x(opts.lo[i]), x2: x(opts.hi[i]), y1: yc, y2: yc, stroke: c, "stroke-width": 2, "stroke-linecap": "round" }, svg);
      el("circle", { cx: x(opts.est[i]), cy: yc, r: 5, fill: c, stroke: css("--surface-1"), "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y: i * rowH, width, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (e) => showTip(e, `<div class="t-title">${esc(l)}</div>${row(null, "Ước lượng", fmt(opts.est[i], "", 4))}${row(null, "KTC 95%", ok ? `[${fmt(opts.lo[i], "", 4)}; ${fmt(opts.hi[i], "", 4)}]` : "–")}${opts.notes ? `<div class="muted small">${esc(opts.notes[i])}</div>` : ""}`));
      hit.addEventListener("mouseleave", hideTip);
    });
  }

  window.Charts = { line, bars, hbars, forest, fmt, compact, color, css, showTip, hideTip };
})();
