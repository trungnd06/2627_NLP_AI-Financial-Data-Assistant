// Run: node tests/app/test_conversation_ui.cjs
// Offline UI behavior: IDs across turns, reset, busy controls, and HTML escaping.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../../app/static/app.js"), "utf8");
const lifecycle = source.slice(source.indexOf("  function resetChat()"), source.indexOf("  const ACTION_TEXT"));
const renderer = source.slice(source.indexOf("  function renderAnswer("), source.indexOf("  const methodLabel"));
assert(lifecycle.includes("conversation_id: state.conversationId"));
const requests = [];
const nodes = {
  "#chat-send": { disabled: false }, "#chat-reset": { disabled: false },
  "#chat-method": { value: "rule_based" }, "#welcome": { remove() {} },
  "#chat-text": { value: "", style: {}, focus() {} },
  "#chat-scroll": { innerHTML: "old history", scrollHeight: 100, offsetTop: 0,
    insertAdjacentHTML() {}, appendChild() {}, scrollTo() {} },
};
const state = { chatBusy: false, conversationId: null, chatWelcome: "fresh welcome" };
const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const context = vm.createContext({ state, rendered: { assistant: true },
  $: (selector, root) => root ? root.answer : nodes[selector], $$: () => [], esc: escape,
  document: { createElement: () => ({ answer: { innerHTML: "" }, offsetTop: 0 }) },
  api: async (url, options) => {
    requests.push({ url, options });
    if (options.method === "DELETE") return null;
    const input = JSON.parse(options.body);
    return { action: "explain", frame: {}, method: "rule_based", source: "conversation",
      explanation: "Xin chào", latency_ms: 0, conversation: { id: input.conversation_id || `session-${requests.length}` } };
  },
  renderAnswer() {}, renderAssistant() {},
});
vm.runInContext(lifecycle, context);

(async () => {
  await context.ask("Doanh thu HPG năm 2024");
  assert.equal(JSON.parse(requests[0].options.body).conversation_id, null);
  const firstId = state.conversationId;
  await context.ask("Còn lợi nhuận?");
  assert.equal(JSON.parse(requests[1].options.body).conversation_id, firstId);
  assert.equal(nodes["#chat-reset"].disabled, false);
  state.chatBusy = true;
  context.resetChat();
  assert.equal(state.conversationId, firstId);
  state.chatBusy = false;
  context.resetChat();
  assert.equal(state.conversationId, null);
  assert.equal(nodes["#chat-scroll"].innerHTML, "fresh welcome");
  assert.equal(requests[2].options.method, "DELETE");
  await context.ask("Còn ROE?");
  assert.equal(JSON.parse(requests[3].options.body).conversation_id, null);

  Object.assign(context, { ACTION_TEXT: { clarify: ["Cần làm rõ", "watch"] }, INTENT_TEXT: {},
    badge: () => "", label: (x) => x, frameRows: () => "", methodLabel: () => "luật",
    nfmt: (x) => String(x), riskMini: () => "", provenanceHTML: () => "",
  });
  vm.runInContext(renderer, context);
  const box = { innerHTML: "" };
  context.renderAnswer(box, { action: "clarify", frame: {}, method: "rule_based", latency_ms: 0,
    conversation: { used_context: true, resolved_question: "<script>bad()</script>", reset: true } });
  assert(box.innerHTML.includes("&lt;script&gt;"));
  assert(!box.innerHTML.includes("<script>"));
  assert(box.innerHTML.includes("Phiên trước đã kết thúc"));
  context.renderAnswer(box, { action: "clarify", frame: {}, method: "rule_based", latency_ms: 0,
    conversation: { result_scope: { count: 1, source_turn: 2, tickers: ["<img onerror=bad()>"], period: "2024" } } });
  assert(box.innerHTML.includes("Đang xét 1 doanh nghiệp"));
  assert(box.innerHTML.includes("&lt;img"));
  assert(!box.innerHTML.includes("<img"));
  const tableRenderer = source.slice(source.indexOf("  function tableHTML("), source.indexOf("  function wireTable("));
  Object.assign(context, { isNum: () => false, headLabel: (x) => x, fmtCell: (col, x) => String(x) });
  vm.runInContext(tableRenderer, context);
  const originalOrder = new Map([["HPG", 1], ["FPT", 2]]);
  const reversed = context.tableHTML({ kind: "table", columns: ["ticker"], rows: [["FPT"], ["HPG"]] },
    { companyOrder: originalOrder });
  assert(reversed.includes("Thứ tự DN"));
  assert(reversed.indexOf("<td>2</td>") < reversed.indexOf("<td>1</td>"), "Original company positions must survive table sorting");
  console.log("Conversation UI: session continuity, reset, busy guard, and escaping passed.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
