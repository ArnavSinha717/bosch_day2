// Shared state, formatting, API access, context bar, overlays and chart helpers for every view.
// One context (system, horizon, mode, replay cursor, view range, selection) lives in the URL hash, so views can be
// linked and Back returns to the previous view.
/* global echarts */

// ------------------------------------------------------------------ helpers
export const $ = (s, el = document) => el.querySelector(s);
export const $$ = (s, el = document) => [...el.querySelectorAll(s)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const pad = (n) => String(n).padStart(2, "0");
export const BIN = 300;
export function fmtT(t) {
  if (t == null) return "–";
  const d = new Date(t * 1000);
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}
export const fmtHM = (t) => { const d = new Date(t * 1000); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const fmtDay = (t) => { const d = new Date(t * 1000); return `${MON[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()}`; };
export const fmtShort = (t) => { const d = new Date(t * 1000); return `${MON[d.getUTCMonth()]} ${d.getUTCDate()} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
export function fmtDur(min) {
  if (min == null) return "–";
  if (min < 1) return "<1 min";
  if (min < 60) return `${Math.round(min)} min`;
  if (min < 48 * 60) return Math.round(min % 60) === 0 ? `${Math.round(min / 60)} h` : `${Math.floor(min / 60)} h ${pad(Math.round(min % 60))} min`;
  return `${(min / 1440).toFixed(1)} days`;
}
export const fmtN = (n) => (n == null ? "–" : Number(n).toLocaleString("en-US"));
export const f2 = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));
export const pct = (x, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const ratioTxt = (e) => (e.usual_per_hour === 0 ? "new" : `${e.ratio >= 10 ? Math.round(e.ratio).toLocaleString("en-US") : f2(e.ratio, 1)}×`);
export const HLAB = { 30: "30 min", 60: "1 h", 120: "2 h", 360: "6 h" };
export const HLONG = { 30: "next 30 minutes", 60: "next hour", 120: "next 2 hours", 360: "next 6 hours" };
export const CAT = {
  memory_error: "Memory errors", network_comm: "Network errors", timeout: "Timeouts", storage_io: "Storage I/O errors",
  resource_exhaustion: "Resource exhaustion", hardware_fault: "Hardware faults", process_crash: "Process crashes",
  kernel_system: "Kernel errors", job_scheduler: "Scheduler errors", auth_security: "Auth failures",
  data_corruption: "Data corruption", retry_recovery: "Retries", service_lifecycle: "Service restarts",
  dependency_service: "Supporting-service errors", config_state: "Config changes", info_other: "Other messages",
};
export const cat = (c) => CAT[c] || String(c || "unknown").replace(/_/g, " ");
export const SEV = ["info", "warning", "error", "fatal"];
export const firstSentence = (t) => { const s = String(t || "").split(/(?<=\.)\s/)[0]; return s.endsWith(".") ? s : s + "."; };
export const compact = (v) => (v >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${+(v / 1e3).toFixed(1)}k` : `${+v.toFixed(2)}`);
export const timeFmt = { year: "{yyyy}", month: "{MMM} {d}", day: "{MMM} {d}", hour: "{HH}:{mm}", minute: "{HH}:{mm}", second: "{HH}:{mm}:{ss}" };
export const niceMax = (v) => Math.min(1, Math.ceil((v * 1.15) / 0.05) * 0.05);
export function debounce(fn, wait) { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), wait); }; }

// chart palette (light, validated on white: teal / blue / orange categorical; status colours reserved)
export const C = {
  ink: "#0E1A26", ink2: "#344453", ink3: "#66778A", grid: "#EDF1F5", axis: "#CBD5DF", surface: "#FFFFFF",
  teal: "#0F9D8F", blue: "#2a78d6", orange: "#e0742a", gray: "#A9B4BF",
  crit: "#D33A3A", critInk: "#B42626", warn: "#E0742A", amber: "#C98A00", good: "#12805C",
};
export const SERIES = [C.teal, C.blue, C.orange];
export const SEVCOL = [C.gray, C.amber, C.warn, C.crit];

// ------------------------------------------------------------------ api
const inflight = new Map();
export async function api(path, params = {}, key = null) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== ""));
  if (key && inflight.has(key)) inflight.get(key).abort();
  const ctl = new AbortController();
  if (key) inflight.set(key, ctl);
  const r = await fetch(`/api/${path}?${q}`, { signal: ctl.signal });
  if (key && inflight.get(key) === ctl) inflight.delete(key);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}
export const aborted = (e) => e && e.name === "AbortError";

// ------------------------------------------------------------------ state (URL hash)
export let META = null;
export function setMeta(m) { META = m; }
// replay only: every view shows what was known at the cursor S.t; rs/re = a region marked on the chart
export const S = { page: "overview", sys: "thunderbird", h: 120, m: null, mode: "replay", t: null, from: null, to: null, g: null, tab: null, sel: null, rs: null, re: null };
// anomaly models per system (home chart): loaded once
export const AM = {};
export async function loadModels(sys) { if (!AM[sys]) AM[sys] = await api("anomaly_models", { system: sys }); return AM[sys]; }
export const modelId = () => (AM[S.sys]?.models.some((m) => m.id === S.m) ? S.m : AM[S.sys]?.default);
export const region = () => (S.rs != null && S.re != null ? { start: S.rs, end: Math.min(S.re, S.t) } : null);
const KEYS = ["sys", "h", "m", "t", "from", "to", "g", "tab", "sel", "rs", "re"];
const NUM = new Set(["h", "t", "from", "to", "sel", "rs", "re"]);
export const ui = { playing: false, speed: 300, timer: null, busy: false, again: false };
let _refresh = () => {};
export function onRefresh(fn) { _refresh = fn; }

export function parseHash() {
  const [p, q] = location.hash.replace(/^#\/?/, "").split("?");
  const out = { page: p || "overview" };
  new URLSearchParams(q || "").forEach((v, k) => { if (KEYS.includes(k)) out[k] = NUM.has(k) ? Number(v) : v; });
  return out;
}
export function hashOf(st) {
  const q = new URLSearchParams();
  KEYS.forEach((k) => { if (st[k] != null && st[k] !== "") q.set(k, st[k]); });
  return `#/${st.page}?${q}`;
}
// navigate: push a history entry (Back works); patch: replace (replay ticks, zoom while playing)
export function go(patch, push = true) {
  const next = { ...S, ...patch };
  const h = hashOf(next);
  if (push) location.hash = h;
  else { history.replaceState(null, "", h); Object.assign(S, next); _refresh(); }
}
export const link = (patch) => hashOf({ ...S, ...patch });
export const sysMeta = () => META.systems.find((s) => s.id === S.sys);
export const rmeta = () => sysMeta()?.replay?.[String(S.h)];
export const asof = () => (S.mode === "replay" ? S.t : null);
export const isTS = () => S.sys === "bgl" || S.sys === "thunderbird";
export const ent = (n = 2) => (sysMeta()?.entity_kind === "midplane" ? (n === 1 ? "midplane" : "midplanes") : n === 1 ? "node" : "nodes");

export function defaults() {
  const sm = sysMeta();
  if (!sm || sm.rootcause_only) return;
  if (!sm.horizons.includes(S.h)) S.h = sm.horizons.includes(120) ? 120 : sm.horizons[0];
  const rm = rmeta();
  if (S.t == null && rm) {
    const c = rm.cases.warned[0];
    if (c) { S.t = Math.floor((c.onset - S.h * 60 - 40 * 60) / BIN) * BIN; S.from = c.onset - 10 * 3600; S.to = c.onset + 3 * 3600; }
    else { S.t = rm.window[0] + 86400; }
  }
  if (S.from == null || S.to == null) { S.from = (S.t || sm.range[0]) - 8 * 3600; S.to = (S.t || sm.range[0]) + 4 * 3600; }
}

// ------------------------------------------------------------------ context bar
const ICON = {
  play: '<svg viewBox="0 0 16 16"><path d="M4 2l10 6-10 6z"/></svg>',
  pause: '<svg viewBox="0 0 16 16"><rect x="3" y="2" width="3.5" height="12"/><rect x="9.5" y="2" width="3.5" height="12"/></svg>',
  back: '<svg viewBox="0 0 16 16"><path d="M12 2 4 8l8 6z"/><rect x="2" y="2" width="2" height="12"/></svg>',
  fwd: '<svg viewBox="0 0 16 16"><path d="M4 2l8 6-8 6z"/><rect x="12" y="2" width="2" height="12"/></svg>',
};
export function renderCtx() {
  const sm = sysMeta();
  const opts = META.systems.map((s) => `<option value="${s.id}" ${s.id === S.sys ? "selected" : ""}>${esc(s.name)}</option>`).join("");
  const rm = rmeta();
  const ts = isTS();
  const win = rm ? rm.window : null;
  $("#ctx").innerHTML = `
    <label class="dataset-pick"><span>Dataset</span><select id="sysSel" aria-label="Dataset">${opts}</select></label>
    ${ts && S.page === "overview" && AM[S.sys] ? `<label class="dataset-pick" data-tip="Which model marks the anomalies on the plot"><span>Model</span><select id="modelSel" aria-label="Anomaly model">${
      [...new Set(AM[S.sys].models.map((m) => m.group))].map((g) => `<optgroup label="${esc(g)}">${AM[S.sys].models.filter((m) => m.group === g).map((m) =>
        `<option value="${m.id}" ${m.id === modelId() ? "selected" : ""}>${esc(m.name.replace(" (rule)", ""))}${m.ap != null ? ` · AP ${f2(m.ap)}` : ""}${m.id === AM[S.sys].default ? " ★" : ""}</option>`).join("")}</optgroup>`).join("")}</select></label>` : ""}
    ${ts ? `
    <div class="transport">
      <button class="btn icon play" id="playBtn" aria-label="${ui.playing ? "Pause replay" : "Play replay"}" data-tip="${ui.playing ? "Pause" : "Play the logs forward"}">${ui.playing ? ICON.pause : ICON.play}</button>
      <button class="btn icon" id="backBtn" aria-label="Back 5 minutes" data-tip="Back 5 min">${ICON.back}</button>
      <button class="btn icon" id="fwdBtn" aria-label="Forward 5 minutes" data-tip="Forward 5 min">${ICON.fwd}</button>
      <select id="speedSel" aria-label="Replay speed">${[[300, "5 min/s"], [1200, "20 min/s"], [3600, "1 h/s"]].map(([v, l]) => `<option value="${v}" ${v === ui.speed ? "selected" : ""}>${l}</option>`).join("")}</select>
    </div>
    <div class="cursor-box">
      <input type="range" id="curRange" min="${win ? win[0] : sm.range[0]}" max="${win ? win[1] : sm.range[1]}" step="${BIN}" value="${S.t ?? 0}" aria-label="Replay time">
      <span class="cursor-time" id="curTime">${fmtShort(S.t)}, ${new Date(S.t * 1000).getUTCFullYear()}</span>
    </div>
    <label class="dataset-pick"><span>Horizon</span><select id="hSel" aria-label="Forecast horizon">${sm.horizons.map((h) => `<option value="${h}" ${h === S.h ? "selected" : ""}>${HLAB[h] || h + " min"}</option>`).join("")}</select></label>
    ` :
    `<span class="status ok"><i></i>Root-cause analysis of labelled application runs</span>`}`;
  $("#sysSel").onchange = (e) => { stop(); go({ sys: e.target.value, m: null, t: null, from: null, to: null, g: null, sel: null, rs: null, re: null, page: e.target.value === "hadoop" ? "evaluation" : S.page }); };
  if (!ts) return;
  if ($("#modelSel")) $("#modelSel").onchange = (e) => go({ m: e.target.value });
  $("#playBtn").onclick = () => (ui.playing ? stop() : play());
  $("#backBtn").onclick = () => { stop(); step(-1); };
  $("#fwdBtn").onclick = () => { stop(); step(1); };
  $("#speedSel").onchange = (e) => { ui.speed = Number(e.target.value); if (ui.playing) { stop(); play(); } };
  $("#hSel").onchange = (e) => go({ h: Number(e.target.value) });
  const rr = $("#curRange");
  rr.oninput = () => { $("#curTime").textContent = fmtShort(Number(rr.value)); };
  rr.onchange = () => { stop(); setCursor(Number(rr.value), true); };
}
export function setCursor(t, push = false) {
  t = Math.floor(t / BIN) * BIN;
  const span = S.to - S.from;
  let { from, to } = S;
  if (t > to - span * 0.15 || t < from) { to = t + span * 0.2; from = to - span; }
  go({ t, from: Math.round(from), to: Math.round(to), sel: null }, push);
}
export function step(dir) { setCursor(S.t + dir * BIN, false); }
export function play() {
  if (S.mode !== "replay") return;
  ui.playing = true;
  renderCtx();
  const msTick = Math.max(60, (BIN / ui.speed) * 1000);
  ui.timer = setInterval(() => {
    const rm = rmeta();
    if (rm && S.t + BIN >= rm.window[1]) { stop(); return; }
    step(1);
  }, msTick);
}
export function stop() {
  if (!ui.playing) return;
  ui.playing = false;
  clearInterval(ui.timer);
  history.replaceState(null, "", hashOf(S));
  renderCtx();
}

// ------------------------------------------------------------------ overlays: detail card, hover tips
export function closeLayer() { $("#layer").innerHTML = ""; }
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLayer(); });
document.addEventListener("mousedown", (e) => { const p = $(".pop"); if (p && !p.contains(e.target)) closeLayer(); });
// A small card next to what was clicked: the details of one marker, never a page of text.
export function card(x, y, html) {
  charts.forEach((c) => c.dispatchAction({ type: "hideTip" }));
  $("#layer").innerHTML = `<div class="pop" role="dialog"><button class="x" aria-label="Close">×</button>${html}</div>`;
  const p = $(".pop");
  $(".x", p).onclick = closeLayer;
  const w = p.offsetWidth, hgt = p.offsetHeight;
  p.style.left = `${Math.max(12, Math.min(x + 12, innerWidth - w - 12))}px`;
  p.style.top = `${Math.max(12, Math.min(y + 12, innerHeight - hgt - 12))}px`;
  $$("a", p).forEach((a) => a.addEventListener("click", closeLayer));
  return p;
}
export const info = (text) => `<span class="info" tabindex="0" role="note" aria-label="${esc(text)}" data-tip="${esc(text)}">i</span>`;
// one floating tooltip for every [data-tip] element (explanations live here instead of on the page)
const tip = document.createElement("div");
tip.className = "tipbox";
tip.setAttribute("role", "tooltip");
document.body.appendChild(tip);
function showTip(el) {
  const t = el.getAttribute("data-tip");
  if (!t) return;
  tip.textContent = t;
  tip.style.display = "block";
  const r = el.getBoundingClientRect();
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let top = r.bottom + 8;
  if (top + h > innerHeight - 8) top = r.top - h - 8;
  tip.style.left = `${Math.max(8, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 8))}px`;
  tip.style.top = `${top}px`;
}
const hideTip = () => { tip.style.display = "none"; };
document.addEventListener("mouseover", (e) => { const el = e.target.closest?.("[data-tip]"); if (el) showTip(el); else hideTip(); });
document.addEventListener("focusin", (e) => { const el = e.target.closest?.("[data-tip]"); if (el) showTip(el); });
document.addEventListener("focusout", hideTip);
document.addEventListener("scroll", hideTip, true);

// ------------------------------------------------------------------ badges
export const tierBadge = (t) => `<span class="tier ${t || "none"}">${t || "n/a"}</span>`;
export const sevChip = (s) => `<span class="sev s${s}">${SEV[s] ?? "–"}</span>`;
export const dot = (color) => `<span class="dotc" style="background:${color}"></span>`;
export const AGENT = {
  correlation: { name: "Correlation Agent", short: "Correlate", color: "#0F9D8F", ask: "Group the errors here and find what came first" },
  prediction: { name: "Prediction Agent", short: "Predict", color: "#2a78d6", ask: "Was an incident predicted here, and why?" },
  recommendation: { name: "Recommendation Agent", short: "Recommend", color: "#7a5af5", ask: "What should an operator do about it?" },
};
export const ICONS = {
  correlate: '<svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="2.4"/><circle cx="18" cy="8" r="2.4"/><circle cx="9" cy="18" r="2.4"/><path d="M8 7l8 1M7 8l2 8M16.5 10 10.5 16"/></svg>',
  predict: '<svg viewBox="0 0 24 24"><path d="M3 18 9 12l4 3 8-9"/><path d="M15 6h6v6"/></svg>',
  recommend: '<svg viewBox="0 0 24 24"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9zM9 12l2 2 4-4"/></svg>',
  health: '<svg viewBox="0 0 24 24"><path d="M3 12h4l2-5 4 10 2-5h6"/></svg>',
  prediction: '<svg viewBox="0 0 24 24"><path d="M3 18 9 12l4 3 8-9"/><path d="M15 6h6v6"/></svg>',
  correlation: '<svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="2.4"/><circle cx="18" cy="8" r="2.4"/><circle cx="9" cy="18" r="2.4"/><path d="M8 7l8 1M7 8l2 8M16.5 10 10.5 16"/></svg>',
  recommendation: '<svg viewBox="0 0 24 24"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9zM9 12l2 2 4-4"/></svg>',
  run: '<svg viewBox="0 0 24 24"><path d="M7 4l12 8-12 8z"/></svg>',
  chevron: '<svg viewBox="0 0 24 24" class="chev"><path d="m9 6 6 6-6 6"/></svg>',
};

// ------------------------------------------------------------------ charts
export const charts = new Set();
export function chart(el) {
  const c = echarts.init(el, null, { renderer: "canvas" });
  charts.add(c);
  return c;
}
window.addEventListener("resize", () => charts.forEach((c) => c.resize()));
export function disposeCharts() { charts.forEach((c) => c.dispose()); charts.clear(); }
export const axisCommon = {
  axisLine: { lineStyle: { color: C.axis } }, axisTick: { lineStyle: { color: C.axis } },
  axisLabel: { color: C.ink3, fontSize: 11.5 }, splitLine: { lineStyle: { color: C.grid } },
  nameTextStyle: { color: C.ink3, fontSize: 11.5 },
};
export const tipCommon = { backgroundColor: "#FFFFFF", borderColor: "#E2E8EE", textStyle: { color: C.ink, fontSize: 12.5 }, confine: true, extraCssText: "box-shadow:0 8px 24px rgba(14,26,38,.12);border-radius:10px" };
export const ms = (t) => t * 1000;
export function lineData(ts, vs, maxGap) {
  const out = [];
  for (let i = 0; i < ts.length; i++) {
    if (i && ts[i] - ts[i - 1] > maxGap) out.push([ms(ts[i - 1] + 1), null]);
    out.push([ms(ts[i]), vs[i]]);
  }
  return out;
}
export function thrData(segs, key) {
  const out = [];
  segs.forEach((s) => { out.push([ms(s.start), s[key]], [ms(s.end), s[key]], [ms(s.end), null]); });
  return out;
}
export function cursorLine() {
  if (S.mode !== "replay" || S.t == null) return [];
  return [{ xAxis: ms(S.t), lineStyle: { color: "#344453", width: 1.2, type: "solid" }, label: { show: true, formatter: "now", position: "end", color: C.ink3, fontSize: 11 } }];
}
export const evPos = (p) => { const e = p.event?.event || p.event || {}; return [e.clientX ?? innerWidth / 2, e.clientY ?? 200]; };
