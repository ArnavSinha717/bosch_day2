// Agents: the three standalone agents (Correlation, Prediction, Recommendation) as tabs. By default they run as one
// LangGraph pipeline on the marked region (or the 6 h before the replay time); each can also run alone.
import {
  $, $$, AGENT, BIN, C, ICONS, S, api, aborted, axisCommon, card, cat, chart, cursorLine, esc, f2, fmtDur, fmtHM, fmtN,
  fmtShort, go, info, lineData, link, ms, niceMax, ratioTxt, region, sysMeta, thrData, timeFmt, tierBadge, tipCommon,
} from "./core.js";
import { renderCards } from "./cards.js";
import { askWhy } from "./advisor.js";
import { drawCatalog } from "./catalog.js";
import { drawServiceHealth } from "./health.js";

const IDS = ["correlation", "prediction", "recommendation"];
const AG = { key: null, data: null, alone: {}, view: "graph", busy: null };
const tab = () => (IDS.includes(S.tab) ? S.tab : "correlation");
const ctxParams = () => { const r = region(); return { system: S.sys, horizon: S.h, asof: r ? r.end : S.t, start: r ? r.start : null }; };

export function pageAgents(root) {
  const r = region();
  root.innerHTML = `
  <div class="page-head">
    <div><h1>Agents</h1><p>Three standalone agents read the logs known at ${fmtShort(S.t)} UTC through read-only tools. Run together, a LangGraph pipeline hands each result to the next agent.</p></div>
    <div class="tools">
      ${r ? `<span class="region-chip">Region ${fmtShort(r.start)} → ${fmtHM(r.end)}<button class="x" id="agClear" aria-label="Clear the region" data-tip="Use the 6 hours before the replay time instead">×</button></span>`
    : `<span class="chip" data-tip="Mark a region on the Overview plot to focus the agents on it">6 h before the replay time</span>`}
      <button class="btn primary" id="agRun">${ICONS.run} Run all three</button>
    </div>
  </div>
  <div class="flow" id="agFlow" role="tablist"></div>
  <div id="agBody"><div class="loading">Running the agents…</div></div>
  <section class="panel" id="agCatalog"></section>`;
  if ($("#agClear")) $("#agClear").onclick = () => go({ rs: null, re: null, g: null });
  $("#agRun").onclick = () => { AG.key = null; AG.alone = {}; updateAgents(); };
  updateAgents();
  drawCatalog($("#agCatalog"));
}

export async function updateAgents() {
  const p = ctxParams();
  const key = JSON.stringify(p);
  drawFlow();
  if (AG.key !== key) {
    AG.alone = {};
    try {
      AG.data = await api("agents/run", { agent: "pipeline", ...p }, "ag-run");
      AG.key = key;
    } catch (e) { if (!aborted(e)) $("#agBody").innerHTML = `<div class="err">${esc(e.message)}</div>`; return; }
  }
  drawFlow();
  drawBody();
}

function result(id) { return AG.alone[id] || AG.data?.[id]; }

function drawFlow() {
  const el = $("#agFlow");
  if (!el) return;
  el.innerHTML = IDS.map((id, i) => {
    const r = result(id);
    return `${i ? `<div class="arrow" aria-hidden="true">${ICONS.chevron}</div>` : ""}
    <button class="stage" role="tab" data-id="${id}" aria-selected="${tab() === id}">
      <span class="top"><span class="ai" style="background:${AGENT[id].color}">${ICONS[id]}</span><b>${AGENT[id].name}</b>
        <span class="st ${r ? "ok" : ""}">${r ? `✓ ${r.ms < 1000 ? Math.round(r.ms) + " ms" : f2(r.ms / 1000, 1) + " s"}` : "running…"}</span></span>
      <span class="hl">${r ? esc(r.headline) : "&nbsp;"}</span>
    </button>`;
  }).join("");
  $$(".stage", el).forEach((b) => (b.onclick = () => go({ tab: b.dataset.id }, false)));
}

function drawBody() {
  const id = tab();
  const r = result(id);
  const el = $("#agBody");
  if (!r || !el) return;
  el.innerHTML = `
  <section class="panel">
    <div class="panel-head">
      <div><h2><span class="ai" style="background:${AGENT[id].color};width:30px;height:30px;border-radius:9px;display:inline-flex;align-items:center;justify-content:center;color:#fff">${ICONS[id]}</span>${AGENT[id].name}</h2>
        <p class="sub">${esc(r.role)}</p></div>
      <div class="tools"><span class="muted" style="font-size:13.5px">${AG.alone[id] ? "ran alone" : "ran in the pipeline"} · ${r.trace.length} tool call${r.trace.length === 1 ? "" : "s"}</span>
        <button class="btn" id="agAlone" data-tip="Run only this agent, without the other agents' results">${ICONS.run} Run alone</button></div>
    </div>
    <div class="callout what"><p class="headline">${esc(r.headline)}</p>${r.findings.length ? `<ul class="findings">${r.findings.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>` : ""}</div>
  </section>
  <div id="agDetail" class="stack" style="margin-top:18px"></div>
  <section class="panel" style="margin-top:18px">
    <details class="more" style="margin:0;border:0;padding:0"><summary>How the agent worked (${r.trace.length} read-only tool calls, ${r.ms < 1000 ? Math.round(r.ms) + " ms" : f2(r.ms / 1000, 1) + " s"})</summary>
      <table class="t" style="margin-top:10px"><thead><tr><th>Tool</th><th>Arguments</th><th>Result</th><th class="num">Time</th></tr></thead><tbody>
      ${r.trace.map((x) => `<tr><td class="mono">${esc(x.tool)}</td><td class="mono" style="color:var(--muted)">${esc(Object.entries(x.args).filter(([k]) => k !== "system").map(([k, v]) => `${k}=${v}`).join(", "))}</td><td>${esc(x.result)}${x.status !== "ok" ? ` <span class="chip bad">${esc(x.status)}</span>` : ""}</td><td class="num">${f2(x.ms, 0)} ms</td></tr>`).join("")}</tbody></table>
      <p class="muted" style="font-size:13px;margin:10px 0 0">Inputs: replay time ${fmtShort(r.inputs.asof)}${r.inputs.start ? `, region from ${fmtShort(r.inputs.start)}` : `, ${r.inputs.lookback_h} h look-back`}, horizon ${r.inputs.horizon} min. Agents only read; nothing is changed.</p>
    </details>
  </section>`;
  $("#agAlone").onclick = async () => {
    $("#agAlone").disabled = true;
    try { AG.alone[id] = await api("agents/run", { agent: id, ...ctxParams() }); drawFlow(); drawBody(); }
    catch (e) { $("#agAlone").disabled = false; }
  };
  ({ correlation: detailCorrelation, prediction: detailPrediction, recommendation: detailRecommendation })[id](r, $("#agDetail"));
}

// ================================================================== correlation
import { renderInvestigation } from "./investigation.js";  // Build 1: investigation report above the incident view
function detailCorrelation(r, el) {
  renderInvestigation(r, el);
  const o = r.output;
  const kind = sysMeta().entity_kind;
  if (!o.incidents?.length) { el.innerHTML = `<section class="panel"><div class="empty">No error-level incident group in this window.</div></section>`; return; }
  const sel = o.incidents.find((i) => i.key === S.g) || o.incidents[0];
  el.innerHTML = `
  <section class="panel">
    <div class="panel-head"><div><h2>Incidents found</h2><p class="sub">${fmtN(o.groups_total)} groups of related error lines in the window; the largest are shown.</p></div>
      ${o.services?.length ? `<div class="tools"><span class="muted" style="font-size:13.5px">Unhealthy services</span>${o.services.map((s) => `<span class="chip ${s.status === "critical" ? "bad" : "warn"}" data-tip="${esc(`${fmtN(s.last_hour)} error-like lines in the last hour; usual ${f2(s.usual_per_hour, 1)} per hour`)}">${esc(s.service)} ${f2(s.ratio, 1)}×</span>`).join("")}</div>` : ""}</div>
    <div class="inc-cards">${o.incidents.map((i) => `<button class="inc-card" data-k="${i.key}" aria-selected="${i.key === sel.key}">
      <div class="l1"><span>${esc(i.name)}</span>${tierBadge(i.impact)}</div>
      <div class="l2">${fmtShort(i.start)} → ${fmtHM(i.end)}${i.ongoing ? " · active" : ""} · ${fmtN(i.entities)} ${kind}${i.entities === 1 ? "" : "s"} · ${fmtN(i.lines)} lines</div>
      ${i.root_cause ? `<div class="rc">First: <b>${esc(i.root_cause.name)}</b> on ${esc(i.root_cause.first_entity)}</div>` : ""}</button>`).join("")}</div>
    <div class="grid-main">
      <div>
        <div class="ctrls"><div class="seg" role="group"><button data-v="graph" aria-pressed="${AG.view === "graph"}">Evidence graph</button><button data-v="lanes" aria-pressed="${AG.view === "lanes"}">Timeline</button></div>
          <span id="corrInfo"></span></div>
        <div id="corrChart" style="height:440px"></div>
        <div class="legend" id="corrLegend"></div>
      </div>
      <div class="stack">
        <div class="callout why" id="corrRC"><div class="loading">Ranking root-cause candidates…</div></div>
        <div><h3>Context</h3><dl class="kv">
          <dt>Services</dt><dd>${sel.services.length ? sel.services.map((s) => `<span class="chip">${esc(s)}</span>`).join("") : '<span class="muted">not named in the messages</span>'}</dd>
          <dt>Depends on</dt><dd>${sel.dependencies.length ? sel.dependencies.map((s) => `<span class="chip teal">${esc(s)}</span>`).join("") : '<span class="muted">–</span>'}</dd>
          <dt>${kind === "node" ? "Host groups" : "Racks"}</dt><dd>${sel.locations.map((l) => `<span class="chip">${esc(l.name)} · ${fmtN(l.count)}</span>`).join("")}</dd>
          <dt>Environment</dt><dd>${esc(sysMeta().name)} production cluster</dd>
          <dt>Version</dt><dd class="muted">not recorded in these logs</dd>
        </dl></div>
      </div>
    </div>
  </section>`;
  $$(".inc-card", el).forEach((b) => (b.onclick = () => go({ g: b.dataset.k }, false)));
  $$(".seg [data-v]", el).forEach((b) => (b.onclick = () => { AG.view = b.dataset.v; detailCorrelation(r, el); }));
  const [lo, hi] = o.window;
  const q = { system: S.sys, start: lo, end: hi, asof: hi, key: sel.key };
  api("evidence_graph", q, "ag-eg").then((E) => {
    const c = E.candidates;
    $("#corrRC").innerHTML = `<h3>Root-cause candidate ${info(E.method)}</h3>
      ${c.length ? `<p style="margin:0 0 6px;font-weight:650">${esc(c[0].name)}</p><ul class="findings" style="font-size:14px">${c[0].why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
      ${c.length > 1 ? `<p class="muted" style="font-size:13px;margin:8px 0 0">Next: ${c.slice(1).map((x) => esc(x.name)).join(", ")}</p>` : ""}
      <div id="rcLine" style="margin-top:10px"></div>` : '<p class="muted">Single category: nothing to rank.</p>'}`;
    if (c.length) api("line", { system: S.sys, line_no: c[0].first_line }).then((L) => { if ($("#rcLine") && L.text) $("#rcLine").innerHTML = `<div class="muted" style="font-size:12.5px;margin-bottom:4px">First line, ${esc(c[0].first_entity)}</div><div class="rawline">${esc(L.text)}</div>`; }).catch(() => {});
    if (AG.view === "graph") drawGraph(E);
  }).catch((e) => { if (!aborted(e)) $("#corrRC").innerHTML = `<div class="err">${esc(e.message)}</div>`; });
  if (AG.view === "lanes") api("group", q, "ag-grp").then(drawLanes).catch(() => {});
}

function drawGraph(E) {
  const el = $("#corrChart");
  if (!el) return;
  const kind = E.entity_kind;
  const cats = E.categories;
  const byLines = [...cats].sort((a, b) => b.lines - a.lines).map((x) => x.category);
  const col = (c) => { const i = byLines.indexOf(c); return i < 3 ? [C.teal, C.blue, C.orange][i] : C.gray; };
  const rc = E.candidates[0]?.category;
  const ys = (n, i) => (n <= 1 ? 50 : 6 + (88 * i) / (n - 1));
  const maxL = Math.max(...cats.map((x) => x.lines), 1);
  const nodes = [
    ...E.services.map((s, i) => ({ id: `s:${s.service}`, name: s.service, x: 0, y: ys(E.services.length, i), symbol: "roundRect", symbolSize: [14, 14],
      itemStyle: { color: "#EDF1F5", borderColor: "#9AA8B6", borderWidth: 1.2 }, label: { show: true, position: "left", color: C.ink2, fontSize: 12 }, tip: `${s.service}: ${fmtN(s.lines)} lines` })),
    ...cats.map((x, i) => ({ id: `c:${x.category}`, name: x.name, x: 50, y: ys(cats.length, i), symbolSize: 16 + 26 * Math.log1p(x.lines) / Math.log1p(maxL),
      itemStyle: { color: col(x.category), borderColor: x.category === rc ? C.crit : "#fff", borderWidth: x.category === rc ? 3.5 : 1.5 },
      label: { show: true, position: "right", distance: 10, color: C.ink, fontSize: 12.5, fontWeight: 600, formatter: `${x.name}\n{t|first ${fmtHM(x.first_seen)} · ${fmtN(x.entities)} ${kind}${x.entities === 1 ? "" : "s"}}${x.category === rc ? "  {r|first: candidate}" : ""}`,
        rich: { t: { color: C.ink3, fontSize: 11.5, fontWeight: 400 }, r: { color: C.critInk, fontSize: 11.5, fontWeight: 600 } } },
      tip: `${x.name}: ${fmtN(x.lines)} lines on ${fmtN(x.entities)} ${kind}s, first at ${fmtShort(x.first_seen)} on ${x.first_entity}` })),
    ...E.entities.map((e, i) => ({ id: `e:${e.entity}`, name: e.entity, x: 100, y: ys(E.entities.length, i), symbolSize: 9,
      itemStyle: { color: "#fff", borderColor: col(Object.entries(e.categories).sort((a, b) => b[1] - a[1])[0][0]), borderWidth: 2 },
      label: { show: true, position: "right", color: C.ink2, fontSize: 11.5 }, tip: `${e.entity} (${e.location}): ${fmtN(e.lines)} lines` })),
  ];
  const links = [
    ...E.services.flatMap((s) => Object.entries(s.categories).map(([c, v]) => ({ source: `s:${s.service}`, target: `c:${c}`, lineStyle: { color: "#CBD5DF", width: 1 + 2 * Math.log10(1 + v) / 5, curveness: 0 }, tip: `${s.service} → ${cat(c)}: ${fmtN(v)} lines` }))),
    ...E.entities.flatMap((e) => Object.entries(e.categories).map(([c, v]) => ({ source: `c:${c}`, target: `e:${e.entity}`, lineStyle: { color: "#E2E8EE", width: 1, curveness: 0 }, tip: `${cat(c)} on ${e.entity}: ${fmtN(v)} lines` }))),
    ...E.precedence.slice(0, 5).map((p) => ({ source: `c:${p.from}`, target: `c:${p.to}`, symbol: ["none", "arrow"], symbolSize: 9,
      lineStyle: { color: C.critInk, width: 1.2 + Math.log2(1 + p.count) / 2, curveness: -0.35, opacity: 0.85 },
      label: { show: false }, tip: `${cat(p.from)} came before ${cat(p.to)} on the same ${kind} ${p.count} times` })),
  ];
  const c = chart(el);
  c.setOption({
    animation: false,
    tooltip: { ...tipCommon, trigger: "item", formatter: (p) => esc(p.data.tip || p.name) },
    graphic: [
      { type: "text", left: "4%", top: 0, style: { text: "Services", fill: C.ink3, font: "600 12px Segoe UI" } },
      { type: "text", left: "44%", top: 0, style: { text: "Error categories (first seen at top)", fill: C.ink3, font: "600 12px Segoe UI" } },
      { type: "text", right: "8%", top: 0, style: { text: `Top ${kind}s`, fill: C.ink3, font: "600 12px Segoe UI" } },
    ],
    series: [{ type: "graph", layout: "none", left: 150, right: 150, top: 34, bottom: 20, roam: false, data: nodes, links,
      emphasis: { focus: "adjacency", lineStyle: { width: 3 } }, lineStyle: { opacity: 0.9 } }],
  }, true);
  $("#corrLegend").innerHTML = `<span class="li"><span class="sw dot" style="background:${C.teal}"></span>Category (size = lines)</span>
    <span class="li"><span class="sw dot" style="background:#fff;border:3px solid ${C.crit}"></span>Root-cause candidate</span>
    <span class="li"><span class="sw" style="background:${C.critInk}"></span>Came before, same ${kind} (thicker = more often; hover for counts)</span>
    ${E.other_entities ? `<span class="li muted">+${fmtN(E.other_entities)} more ${kind}s</span>` : ""}`;
  $("#corrInfo").innerHTML = info("Left: the programs that wrote the lines. Middle: the error categories, earliest at the top. Right: the busiest entities. Red arrows: one category came before another on the same entity, counted over the merge links.");
}

function drawLanes(G) {
  const el = $("#corrChart");
  if (!el) return;
  const cats = Object.entries(G.category_lines).sort((a, b) => b[1] - a[1]).map(([c]) => c);
  const col = (c) => { const i = cats.indexOf(c); return i < 3 ? [C.teal, C.blue, C.orange][i] : C.gray; };
  const lanes = [...G.lanes].reverse();
  const li = (l) => lanes.indexOf(l ?? "other entities");
  const bars = G.streams_detail.map((s) => ({ value: [li(G.lanes.includes(s.entity) ? s.entity : "other entities"), ms(s.start), ms(Math.max(s.end, s.start + 60))], itemStyle: { color: col(s.category) }, s }));
  const marks = G.marks.map((m) => ({ value: [ms(m.t), li(m.lane), m.n], m, itemStyle: { color: col(m.category) } }));
  const pad = Math.max(10 * 60, (G.end - G.start) * 0.06);
  const c = chart(el);
  c.setOption({
    useUTC: true, animation: false, grid: { left: 130, right: 20, top: 10, bottom: 30 },
    tooltip: { ...tipCommon, trigger: "item", formatter: (p) => {
      if (p.data.m) { const m = p.data.m, t = G.templates[m.tpl] || {}; return `<b>${fmtShort(m.t)}</b> · ${esc(m.lane || "")}<br>${esc(cat(m.category))}: ${fmtN(m.n)} line${m.n === 1 ? "" : "s"}<br><span style="font-family:Cascadia Mono,monospace;font-size:11.5px">${esc((t.template || "").slice(0, 90))}</span><br><span style="color:${C.ink3}">click for the log line</span>`; }
      const s = p.data.s; return `<b>${esc(s.entity)}</b> · ${esc(cat(s.category))}<br>${fmtShort(s.start)} → ${fmtHM(s.end)} · ${fmtN(s.lines)} lines`;
    } },
    xAxis: { type: "time", min: ms(G.start - pad), max: ms(G.end + pad), ...axisCommon, axisLabel: { color: C.ink3, formatter: timeFmt, hideOverlap: true }, splitLine: { show: true, lineStyle: { color: C.grid } } },
    yAxis: { type: "category", data: lanes, ...axisCommon, axisLabel: { color: C.ink2, fontSize: 12, width: 110, overflow: "truncate" }, splitLine: { show: false } },
    series: [
      { type: "custom", renderItem: (params, a) => { const y = a.value(0), p0 = a.coord([a.value(1), y]), p1 = a.coord([a.value(2), y]); return { type: "rect", shape: { x: p0[0], y: p0[1] - 3, width: Math.max(2, p1[0] - p0[0]), height: 6, r: 3 }, style: { fill: a.visual("color"), opacity: 0.3 } }; },
        encode: { x: [1, 2], y: 0 }, data: bars },
      { type: "scatter", symbol: "rect", symbolSize: (v) => [3, Math.min(22, 6 + 3 * Math.log2(1 + v[2]))], data: marks },
    ],
  }, true);
  c.on("click", (p) => {
    if (!p.data?.m) return;
    const m = p.data.m, t = G.templates[m.tpl] || {};
    const [x, y] = [p.event.event.clientX, p.event.event.clientY];
    const pop = card(x, y, `<div class="pt"><b>${esc(cat(m.category))} on ${esc(m.lane === "other entities" ? "another entity" : m.lane)}</b><span class="muted">${fmtShort(m.t)} · ${fmtN(m.n)} line${m.n === 1 ? "" : "s"}${t.component ? ` · ${esc(t.component)}` : ""}</span></div>
      <div id="evRaw" style="padding:6px 4px"><div class="loading">Loading the log line…</div></div>`);
    api("line", { system: S.sys, line_no: m.first_line }).then((L) => { if ($("#evRaw", pop)) $("#evRaw", pop).innerHTML = L.text ? `<div class="rawline">${esc(L.text)}</div><div class="muted" style="font-size:12px;margin-top:6px">${esc(sysMeta().name)} log, line ${fmtN(m.first_line)}</div>` : `<p class="muted">${esc(L.unavailable)}</p>`; }).catch(() => {});
  });
  $("#corrLegend").innerHTML = cats.slice(0, 3).map((x) => `<span class="li"><span class="sw" style="background:${col(x)}"></span>${esc(cat(x))}</span>`).join("") + `<span class="li muted">bar = run of errors · tick = lines in 5 min · click a tick</span>`;
  $("#corrInfo").innerHTML = info(`One row per ${G.entity_kind}${G.other_entities ? ` (top ${G.lanes.length - 1}; the rest combined)` : ""}. Each run is one ${G.entity_kind}'s errors of one category with no gap over 30 minutes.`);
}

// ================================================================== prediction
function detailPrediction(r, el) {
  const o = r.output;
  if (!o.available) { el.innerHTML = `<section class="panel"><div class="empty">${esc(r.headline)}</div></section>` + patternPanel(o.pattern_warnings) + watchlistPanel(o.watchlist); return; }
  const conf = o.confidence;
  el.innerHTML = `
  <div class="grid-main">
    <section class="panel"><div class="panel-head"><div><h2>Risk of a new incident within ${fmtDur(o.horizon)}</h2><p class="sub">Explained ${esc(o.focus)}.</p></div><span id="prInfo"></span></div>
      <div id="prChart" style="height:330px"></div>
      <div class="legend"><span class="li"><span class="sw" style="background:${C.blue}"></span>Forecast probability</span>
        <span class="li"><span class="sw dash" style="color:${C.crit}"></span>High</span><span class="li"><span class="sw dash" style="color:${C.warn}"></span>Medium</span>
        <span class="li"><span class="sw box" style="background:rgba(224,116,42,.18)"></span>Alarm</span>
        <span class="li"><span class="sw dash" style="color:${C.critInk};width:2px;height:12px;border-top:0;border-left:2px dashed"></span>Labelled incident</span></div>
    </section>
    <section class="panel">
      <div class="tierblock ${o.tier}">${o.tier}<small>p = ${f2(o.probability)}</small></div>
      ${askWhy(`Why is risk ${o.tier.toLowerCase()}?`, `R${o.horizon}`)}
      <dl class="kv">
        <dt>Scored at</dt><dd>${fmtShort(o.at)}</dd>
        <dt>Confidence</dt><dd><b>${esc(conf.level)}</b> ${info(conf.text || "")}<div class="muted" style="font-size:13px">${conf.hit_rate != null ? `${f2(conf.hit_rate * 100, 0)}% of past ${o.tier} forecasts were right (all: ${f2(conf.base_rate * 100, 0)}%)` : ""}</div></dd>
        <dt>Patterns</dt><dd>${o.patterns.map((p) => `<span class="chip warn" data-tip="${esc(p.top)}">${esc(p.name)}</span>`).join("") || "–"}</dd>
        <dt>Model</dt><dd>LightGBM · fold ${o.model.fold + 1} ${info(`${o.model.id}. Trained on data up to ${fmtShort(o.model.trained_on[1])}; thresholds set on ${fmtShort(o.model.validated_on[0])} → ${fmtShort(o.model.validated_on[1])}. Explanation recomputed from the same model: ${o.consistency.match ? "matches the replay score" : "MISMATCH"}.`)}</dd>
      </dl>
      <h3 style="margin-top:16px">Time to incident (estimate) ${info("An estimate, not a countdown. The same question at every horizon: will a new incident start within 30 min, 1 h, 2 h, 6 h? One model per horizon.")}</h3>
      ${o.horizons.map((h) => `<div class="hz"><span>${fmtDur(h.horizon_min)}</span>${h.available ? tierBadge(h.tier) : '<span class="muted">–</span>'}
        <span class="bar"><i style="width:${h.available ? Math.min(100, 100 * h.probability / Math.max(...o.horizons.filter((x) => x.available).map((x) => x.probability), 0.01)) : 0}%;background:${h.tier === "High" ? C.crit : h.tier === "Medium" ? C.warn : C.good}"></i></span>
        <span style="text-align:right">${h.available ? f2(h.probability) : ""}</span></div>`).join("")}
      ${o.time_to_incident ? `<p style="margin:10px 0 0;font-weight:600">${esc(o.time_to_incident.text)}</p>` : ""}
      <div id="prHealth" class="health"></div>
    </section>
  </div>
  <div class="grid-2">
    <section class="panel"><div class="panel-head"><div><h2>Why: top contributors</h2></div>${info("Shapley contributions: how much each feature pushed this forecast's raw score up (red) or down (blue), from the same LightGBM fold model.")}</div><div id="shapChart" style="height:${Math.max(180, o.drivers.length * 34 + 30)}px"></div></section>
    <section class="panel"><div class="panel-head"><div><h2>Log evidence</h2><p class="sub">Messages above their usual rate in the hour before.</p></div>${info("At least 3 lines in the hour and at least 2× the usual hourly rate over the previous day; ranked by ratio and severity.")}</div>
      ${o.evidence.length ? `<table class="t"><tbody>${o.evidence.map((e, i) => `<tr class="click" data-i="${i}"><td style="max-width:0;width:70%"><span class="tpl clamp1" data-tip="${esc(e.template)}">${esc(e.template)}</span><span class="muted" style="font-size:12.5px">${esc(cat(e.category))}${e.component ? ` · ${esc(e.component)}` : ""}</span></td><td class="num"><span class="ratio ${e.usual_per_hour === 0 ? "new" : ""}">${ratioTxt(e)}</span><div class="muted" style="font-size:12.5px">${fmtN(e.last_hour)} in 1 h</div></td></tr>`).join("")}</tbody></table><div id="evLine"></div>` : '<div class="empty">Nothing in the last hour is at 2× its usual rate.</div>'}
    </section>
  </div>${patternPanel(o.pattern_warnings)}${watchlistPanel(o.watchlist)}`;
  $$("tr[data-i]", el).forEach((tr) => (tr.onclick = () => {
    const e = o.evidence[Number(tr.dataset.i)];
    $$("tr[data-i]", el).forEach((x) => x.removeAttribute("aria-selected"));
    tr.setAttribute("aria-selected", "true");
    api("line", { system: S.sys, line_no: e.example_line_no }).then((L) => { $("#evLine").innerHTML = L.text ? `<div class="muted" style="font-size:12.5px;margin:10px 0 4px">First occurrence (line ${fmtN(e.example_line_no)})</div><div class="rawline">${esc(L.text)}</div>` : ""; }).catch(() => {});
  }));
  $("#prInfo").innerHTML = info("Calibrated probability that a new incident starts within the horizon, scored every 5 minutes by the fold model that never saw that period. Gaps: no forecast (no logs, or an incident already running).");
  drawShap(o);
  drawServiceHealth($("#prHealth"), ctxParams());
  const [lo, hi] = o.window;
  api("risk_series", { system: S.sys, horizon: S.h, start: lo, end: hi + 60 * 60, asof: hi }, "ag-risk").then((risk) => drawRisk(risk, o, lo, hi + 30 * 60)).catch(() => {});
}

function drawRisk(risk, o, lo, hi) {
  const el = $("#prChart");
  if (!el) return;
  const thr = risk.thresholds;
  const ymax = niceMax(Math.max(0.15, ...(risk.prob.length ? risk.prob : [0]), ...thr.map((x) => x.high)));
  const ons = risk.onsets.map((x) => ({ xAxis: ms(x.onset), lineStyle: { color: C.critInk, type: [4, 3], width: 1.4 },
    label: { show: true, position: "insideEndTop", color: C.critInk, fontSize: 11.5, fontWeight: 600, formatter: `Incident ${fmtHM(x.onset)}` } }));
  const lead = risk.onsets.filter((x) => x.warned && x.lead_min).map((x) => [
    { coord: [ms(x.onset - x.lead_min * 60), ymax * 0.1], symbol: "none", lineStyle: { color: C.ink2, width: 1.2, type: "solid" },
      label: { show: true, formatter: `warned ${Math.round(x.lead_min)} min ahead`, position: "middle", color: C.ink2, fontSize: 11.5, fontWeight: 600 } },
    { coord: [ms(x.onset), ymax * 0.1], symbol: "arrow" }]);
  const c = chart(el);
  c.setOption({
    useUTC: true, animation: false, grid: { left: 50, right: 20, top: 20, bottom: 30 },
    tooltip: { ...tipCommon, trigger: "axis", formatter: (ps) => { const p = ps.find((x) => x.seriesName === "risk" && x.value[1] != null); return p ? `<b>${fmtShort(p.value[0] / 1000)}</b><br>probability ${f2(p.value[1], 3)}` : ""; } },
    xAxis: { type: "time", min: ms(lo), max: ms(hi), ...axisCommon, axisLabel: { color: C.ink3, formatter: timeFmt, hideOverlap: true }, splitLine: { show: false } },
    yAxis: { type: "value", min: 0, max: ymax, ...axisCommon, splitNumber: 4 },
    series: [
      { name: "risk", type: "line", showSymbol: false, lineStyle: { width: 2, color: C.blue }, itemStyle: { color: C.blue }, areaStyle: { color: "rgba(42,120,214,0.08)" },
        data: lineData(risk.e, risk.prob, 900),
        markArea: { silent: true, itemStyle: { color: "rgba(224,116,42,0.13)" }, data: risk.alarm_episodes.map((a) => [{ xAxis: ms(a.start) }, { xAxis: ms(a.end + BIN) }]) },
        markLine: { silent: true, symbol: "none", data: [...ons, ...lead, ...cursorLine()] },
        markPoint: { silent: true, data: [{ coord: [ms(o.at), o.probability], symbol: "circle", symbolSize: 11, itemStyle: { color: C.blue, borderColor: "#fff", borderWidth: 2 },
          label: { show: true, formatter: "explained", position: "top", color: C.ink2, fontSize: 11.5 } }] } },
      { name: "High", type: "line", showSymbol: false, silent: true, lineStyle: { width: 1.2, color: C.crit, type: [6, 4] }, data: thrData(thr, "high"), tooltip: { show: false } },
      { name: "Medium", type: "line", showSymbol: false, silent: true, lineStyle: { width: 1.2, color: C.warn, type: [6, 4] }, data: thrData(thr, "medium"), tooltip: { show: false } },
    ],
  }, true);
}

function drawShap(o) {
  const el = $("#shapChart");
  if (!el) return;
  const rows = [...o.drivers].reverse();
  const c = chart(el);
  c.setOption({
    animation: false, grid: { left: 230, right: 110, top: 4, bottom: 4 },
    tooltip: { ...tipCommon, formatter: (p) => `${esc(rows[p.dataIndex].meaning)}<br>contribution +${f2(p.value, 3)}` },
    xAxis: { type: "value", show: false },
    yAxis: { type: "category", data: rows.map((x) => x.short), ...axisCommon, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: C.ink, fontSize: 12.5, width: 218, overflow: "truncate" } },
    series: [{ type: "bar", barWidth: 13, data: rows.map((x) => ({ value: x.contribution, itemStyle: { color: C.crit, borderRadius: [0, 4, 4, 0] } })),
      label: { show: true, position: "right", color: C.ink2, fontSize: 12, formatter: (p) => rows[p.dataIndex].value_text } }],
  }, true);
}

// ================================================================== recommendation
const ackKey = (a) => `lp-ack:${S.sys}:${a.category}:${S.t}`;
function detailRecommendation(r, el) {
  const o = r.output;
  const kind = sysMeta().entity_kind;
  if (!o.actions?.length) { el.innerHTML = `<section class="panel"><div class="empty">Nothing to act on in this window.</div></section>`; return; }
  el.innerHTML = `<section class="panel"><div class="panel-head"><div><h2>Recommended actions</h2><p class="sub">Ranked by priority, then root-cause and forecast links, then impact. An operator decides; LogPulse never restarts, scales or changes anything.</p></div></div>
  ${o.actions.map((a, i) => {
    const rec = a.expected_recovery;
    const done = JSON.parse(localStorage.getItem(ackKey(a)) || "[]");
    return `<div class="act-card">
      <div class="l1"><b style="font-size:13px;color:var(--muted)">#${i + 1}</b>${tierBadge(a.priority)}<b>${esc(a.title)}</b>
        ${a.sources.map((s) => `<span class="chip">${s === "forecast" ? "predicted" : "observed now"}</span>`).join("")}
        ${a.groups.length ? `<a style="margin-left:auto;font-size:13.5px" href="${link({ tab: "correlation", g: a.groups[0] })}">See the incident</a>` : ""}</div>
      <div class="na">${esc(a.next_action)}</div>
      <div class="metrics">
        <div class="metric"><div class="k">Confidence ${info(a.confidence.text)}</div><div class="v">${esc(a.confidence.level)}</div><div class="s">${a.confidence.hit_rate != null ? `${f2(a.confidence.hit_rate * 100, 0)}% of past ${esc(a.priority)} forecasts right` : esc(a.confidence.kind === "observed" ? "errors are happening now" : "")}</div></div>
        <div class="metric"><div class="k">Impact ${info(a.impact.rule + (a.impact.via ? `. Inherited from incident ${a.impact.via}, which this category came before.` : ""))}</div><div class="v">${esc(a.impact.level)}</div><div class="s">${a.impact.scope ? `${fmtN(a.impact.scope)} ${kind}${a.impact.scope === 1 ? "" : "s"}` : "system-wide forecast"}</div></div>
        <div class="metric"><div class="k">Expected recovery ${info(rec ? rec.text + ". Measured on past runs before this moment; not a promise for this case." : "Too few past runs of this category to measure.")}</div><div class="v">${rec ? `~${fmtDur(rec.median_min)}` : "Not measured"}</div><div class="s">${rec ? `3 in 4 within ${fmtDur(rec.p75_min)}` : ""}</div></div>
      </div>
      ${a.why.length ? `<div class="muted" style="font-size:13.5px"><b style="color:var(--ink-2)">Why:</b> ${a.why.map(esc).join(" · ")}</div>` : ""}
      ${a.checks.length ? `<div style="margin-top:10px">${a.checks.map((c, k) => `<label class="check"><input type="checkbox" data-a="${i}" data-k="${k}" ${done.includes(k) ? "checked" : ""}> ${esc(c)}</label>`).join("")}</div>` : ""}
      <details class="more"><summary>Playbook detail</summary><p style="margin:8px 0 0;color:var(--ink-2)">${esc(a.action)}</p></details>
    </div>`;
  }).join("")}</section>`;
  if (o.cards?.length) el.insertAdjacentHTML("afterbegin", renderCards(o.cards, { kind }));
  $$("input[data-a]", el).forEach((cb) => (cb.onchange = () => {
    const a = o.actions[Number(cb.dataset.a)];
    const s = new Set(JSON.parse(localStorage.getItem(ackKey(a)) || "[]"));
    cb.checked ? s.add(Number(cb.dataset.k)) : s.delete(Number(cb.dataset.k));
    localStorage.setItem(ackKey(a), JSON.stringify([...s]));
  }));
}


// ================================================================== node watchlist and pattern warnings (BGL)
function percentOrDash(x) {
  return x == null ? "–" : `${Math.round(x * 100)}%`;
}

function secondsOrDash(x) {
  return x == null ? "–" : `${Math.round(x)} s`;
}

function experimentalChip(status) {
  return status ? `<span class="chip warn">${esc(status)}</span>` : "";
}

function watchlistVerdict(versusRandom) {
  if (!versusRandom) return "";
  const comparison = versusRandom.beats_random ? ` (${versusRandom.times_random}× random)` : ": no better than a random node";
  return `On validation, ${percentOrDash(versusRandom.precision_at_10)} of the top 10 alerted within 24 h, against ${percentOrDash(versusRandom.random_node)} for a random node${comparison}.`;
}

// Nodes most likely to alert in the next 24 h (lp2/noderisk.py), with each tier's measured hit rates.
function watchlistPanel(watchlist) {
  if (!watchlist) return "";
  const when = watchlist.available ? `Ranked at ${fmtShort(watchlist.at)} from lines up to then. ` : `${esc(watchlist.reason || "")}. `;
  const help = `${watchlist.scope || ""} Tiers: ${watchlist.tier_rule || ""}. Hit rate = share of past node-hours at that tier followed by an alert within 24 h, measured on test and on validation. All node-hours: ${percentOrDash(watchlist.base_rate?.test)} on test, ${percentOrDash(watchlist.base_rate?.val)} on validation.`;
  const head = `<div class="panel-head"><div><h2>Node watchlist: alert in the next 24 h ${experimentalChip(watchlist.status)}</h2><p class="sub">${when}${esc(watchlistVerdict(watchlist.versus_random_on_validation))}</p></div>${info(help)}</div>`;
  if (!watchlist.available) return `<section class="panel" style="margin-top:16px">${head}</section>`;
  const rows = watchlist.nodes.map((node) => `<tr><td>${esc(node.node)}</td><td>${esc(node.location)}</td><td>${tierBadge(node.tier)}</td><td class="num">${percentOrDash(node.hit_rate)}</td><td class="num">${percentOrDash(node.hit_rate_val)}</td><td>${node.reasons.map(esc).join("; ")}</td></tr>`).join("");
  return `<section class="panel" style="margin-top:16px">${head}
    <table class="t"><thead><tr><th>Node</th><th>Location</th><th>Tier</th><th class="num">Hit rate, test</th><th class="num">Hit rate, validation</th><th>Reasons</th></tr></thead><tbody>
    ${rows}
    </tbody></table></section>`;
}

function patternSubtitle(patterns, active) {
  if (!patterns.available) return `${esc(patterns.reason || "")}.`;
  if (active) return `Error categories seen in the last ${patterns.window_min} min that were followed by an alert on the same node.`;
  const watched = (patterns.pairs || []).map((pair) => `${pair.a_category} → ${pair.b_alert} (${percentOrDash(pair.hit_rate_test)} of ${pair.cases_test} test cases, median ${secondsOrDash(pair.median_delay_s_test)} later)`).join("; ");
  return `No warning active: none of these error categories appeared on a node in the last ${patterns.window_min} min. Watching for: ${esc(watched || "no pair passed the rule")}.`;
}

// "Error category A on a node, then alert B within 30 min" warnings active at the replay time (lp2/patterns.py).
function patternPanel(patterns) {
  if (!patterns) return "";
  const active = patterns.available && patterns.warnings.length;
  const windowMin = patterns.window_min || 30;
  const help = `Pairs counted on training and kept by this rule: ${patterns.keep_rule || ""}. Hit rate = share of cases where the alert followed on the same node within ${windowMin} min; the delay is the median time to that alert.`;
  const head = `<div class="panel-head"><div><h2>Pattern warnings: error, then alert within ${windowMin} min ${experimentalChip(patterns.status)}</h2><p class="sub">${patternSubtitle(patterns, active)} The alert usually follows within seconds, so this confirms a failure as it happens rather than giving advance notice.</p></div>${info(help)}</div>`;
  if (!active) return `<section class="panel" style="margin-top:16px">${head}</section>`;
  const rows = patterns.warnings.map((warning) => `<tr><td>${esc(warning.node)}</td><td>${esc(warning.a_category)}</td><td>${fmtShort(warning.seen_at)} (${warning.minutes_ago} min ago)</td><td>${esc(warning.b_alert)}</td><td class="num">${percentOrDash(warning.hit_rate_test)}</td><td class="num">${percentOrDash(warning.hit_rate_val)}</td><td class="num">${secondsOrDash(warning.median_delay_s_test)}</td></tr>`).join("");
  return `<section class="panel" style="margin-top:16px">${head}
    <table class="t"><thead><tr><th>Node</th><th>Error category</th><th>Seen</th><th>Expected alert</th><th class="num">Hit rate, test</th><th class="num">Hit rate, validation</th><th class="num">Median delay, test</th></tr></thead><tbody>
    ${rows}
    </tbody></table></section>`;
}
