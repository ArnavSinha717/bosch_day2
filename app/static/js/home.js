// Home: one plot. Error activity with the anomaly regions of the model chosen in the top bar. Click an anomaly or
// drag across the plot to mark a region; a menu offers the agents, and picking one opens its tab on that region.
import {
  $, AGENT, AM, BIN, C, ICONS, S, api, aborted, axisCommon, card, cat, chart, closeLayer, compact, cursorLine, debounce,
  esc, f2, fmtDur, fmtHM, fmtN, fmtShort, go, info, link, modelId, ms, sysMeta, timeFmt, tipCommon, ui,
} from "./core.js";
import { SKP, countsText, legendHtml, notesHtml, shown, skArea, skItem, skLabel } from "./skeptic.js";
import { askWhy } from "./advisor.js";

const HM = { chart: null, log: true, labels: false, data: null, mouse: [0, 0], brushedAt: 0 };

export function pageOverview(root) {
  root.innerHTML = `
  <div class="page-head"><div><h1>System overview</h1><p id="hmSub"></p></div></div>
  <section class="panel">
    <div class="panel-head">
      <div><h2>Error activity and anomalies <span id="hmInfo"></span></h2><p class="sub" id="hmNote"></p></div>
      <div class="tools"><span class="hint"><svg viewBox="0 0 24 24"><path d="M4 12h16M4 12l3-3M4 12l3 3M20 12l-3-3M20 12l-3 3"/></svg>Drag across the plot to mark a region</span>
        <button class="btn" id="hmFit">Around now</button></div>
    </div>
    <div id="hmChart" style="height:520px"></div>
    <div class="legend">
      <span class="li"><span class="sw" style="background:${C.teal}"></span>Error-like lines per 5 min</span>
      <span class="li"><span class="sw" style="background:${C.gray}"></span>All lines</span>
      <span class="li"><span class="sw box" style="background:rgba(211,58,58,.16);border:1px solid rgba(211,58,58,.5)"></span><span id="hmLegModel">Anomaly</span></span>
      <span class="li"><span class="sw dot" style="background:${C.crit}"></span>Strongest point</span>
      ${legendHtml()}
      <span style="flex:1"></span>
      <label><input type="checkbox" id="hmLog" ${HM.log ? "checked" : ""}> Log scale</label>
      <label data-tip="Benchmark alert labels: the incidents the admins tagged. Shown only once the replay passes them."><input type="checkbox" id="hmLab" ${HM.labels ? "checked" : ""}> Labelled incidents</label>
    </div>
  </section>`;
  $("#hmLog").onchange = (e) => { HM.log = e.target.checked; updateOverview(); };
  $("#hmLab").onchange = (e) => { HM.labels = e.target.checked; updateOverview(); };
  $("#hmRej").onchange = (e) => { SKP.hideRejected = e.target.checked; if (HM.data) draw(HM.data.act, HM.data.an, HM.data.risk); };
  $("#hmFit").onclick = () => go({ from: S.t - 9 * 3600, to: S.t + 3 * 3600 });
  const c = chart($("#hmChart"));
  HM.chart = c;
  c.getZr().on("mousemove", (ev) => { HM.mouse = [ev.event.clientX, ev.event.clientY]; });
  c.getZr().on("mouseup", (ev) => { HM.mouse = [ev.event.clientX, ev.event.clientY]; });
  c.on("brushEnd", (p) => {
    const a = p.areas?.[0];
    if (!a || !a.coordRange) return;
    let [x0, x1] = a.coordRange.map((v) => Math.round(v / 1000));
    x1 = Math.min(x1, S.t);
    if (x1 - x0 < BIN) return;
    HM.brushedAt = performance.now();
    agentMenu(HM.mouse[0], HM.mouse[1], { start: x0, end: x1, title: `Region ${fmtShort(x0)} → ${fmtHM(x1)}`, sub: `${fmtDur((x1 - x0) / 60)} marked` });
  });
  c.getZr().on("click", (ev) => {
    if (performance.now() - HM.brushedAt < 400 || !HM.data) return;
    const px = [ev.offsetX, ev.offsetY];
    if (!c.containPixel({ gridIndex: 0 }, px)) return;
    const t = c.convertFromPixel({ xAxisIndex: 0 }, ev.offsetX) / 1000;
    const tol = ((S.to - S.from) / c.getWidth()) * 8;
    const hit = shown(HM.data.an).filter((r) => t >= r.start - tol && t <= r.end + tol).sort((a, b) => Math.abs(t - a.peak_t) - Math.abs(t - b.peak_t))[0];
    if (hit) anomalyMenu(ev.event.clientX, ev.event.clientY, hit);
  });
  c.on("datazoom", debounce(() => {
    const o = c.getOption().dataZoom[0];
    if (o.startValue != null) go({ from: Math.round(o.startValue / 1000), to: Math.round(o.endValue / 1000) }, !ui.playing);
  }, 350));
  updateOverview();
}

function anomalyMenu(x, y, r) {
  const m = HM.data.an;
  const sub = m.kind === "groups"
    ? `${esc(cat(r.category))} · ${fmtN(r.entities)} ${r.entities === 1 ? sysMeta().entity_kind : sysMeta().entity_kind + "s"} · ${fmtN(r.peak_score)} lines${r.ongoing ? " · still active" : ""}`
    : m.kind === "forecast" ? `alarm, peak probability ${f2(r.peak_score)}` : `peak score ${f2(r.strength)}× the model's threshold · ${r.bins} bin${r.bins === 1 ? "" : "s"}`;
  agentMenu(x, y, { start: Math.max(S.from, r.start - 30 * 60), end: Math.min(r.end + BIN, S.t), g: r.key || null,
    title: `${m.kind === "groups" ? "Error group" : m.kind === "forecast" ? "Forecast alarm" : "Anomaly"} ${fmtShort(r.start)} → ${fmtHM(r.end)}`, sub, extra: notesHtml(r) + anomalyAskWhy(m, r) });
}

// Advisor (Build 4): ask about this anomaly, named by its start time. Only for the default detector, the one the
// Advisor's case file reads.
function anomalyAskWhy(m, r) {
  if (m.kind !== "detector" || modelId() !== AM[S.sys]?.default) return "";
  const question = r.verdict === "rejected" ? "Why was this rejected?" : "Is this a normal spike?";
  return `<div style="margin-top:8px">${askWhy(question, `t:${r.start}`)}</div>`;
}

function agentMenu(x, y, reg) {
  const base = { page: "agents", rs: reg.start, re: reg.end, g: reg.g || null, sel: null };
  card(x, y, `<div class="pt"><b>${esc(reg.title)}</b><span class="muted">${reg.sub}</span></div>${reg.extra || ""}
    <div class="lbl">Ask an agent about it</div>
    ${["correlation", "prediction", "recommendation"].map((a) => `<a class="agent-opt" href="${link({ ...base, tab: a })}">
      <span class="ai" style="background:${AGENT[a].color}">${ICONS[a]}</span><span><b>${AGENT[a].name}</b><span class="d">${AGENT[a].ask}</span></span></a>`).join("")}
    <a class="agent-opt all" href="${link({ ...base, tab: "correlation" })}"><span class="ai" style="background:#344453">${ICONS.run}</span>
      <span><b>All three, in order</b><span class="d">Correlate → predict → recommend, as one LangGraph pipeline</span></span></a>`);
  HM.chart?.dispatchAction({ type: "brush", areas: [] });
}

export async function updateOverview() {
  const sm = sysMeta();
  const model = modelId();
  const mm = AM[S.sys]?.models.find((m) => m.id === model);
  $("#hmSub").textContent = `${sm.name}, as known at ${fmtShort(S.t)} UTC. Click a shaded anomaly or mark a region to ask an agent what happened.`;
  try {
    const [act, an, risk] = await Promise.all([
      api("activity", { system: S.sys, start: S.from, end: S.to, asof: S.t, series: "total,err", points: 900 }, "hm-act"),
      api("anomalies", { system: S.sys, model, start: S.from, end: S.to, asof: S.t, horizon: S.h }, "hm-an"),
      HM.labels ? api("risk_series", { system: S.sys, horizon: S.h, start: S.from, end: S.to, asof: S.t }, "hm-risk") : null,
    ]);
    HM.data = { act, an, risk };
    $("#hmLegModel").textContent = `Anomaly (${mm ? mm.name.split(" · ")[0].split(" (")[0] : model})`;
    const tp = AM[S.sys]?.test_period;
    $("#hmNote").textContent = `${an.total} ${an.kind === "groups" ? "error group" : an.kind === "forecast" ? "alarm" : "anomal"}${an.kind === "detector" ? (an.total === 1 ? "y" : "ies") : an.total === 1 ? "" : "s"} in view · ${mm?.name || model}${mm?.ap != null ? ` · average precision ${f2(mm.ap)} on the test period` : ""}${countsText(an)}`;
    $("#hmSkLeg").style.display = an.kind === "detector" ? "" : "none";
    $("#hmInfo").innerHTML = info(`${an.rule}.${an.kind === "detector" && tp ? ` Detectors were fitted on the training period; scores from ${fmtShort(tp[0])} on are out-of-sample.` : ""} Changing the model in the top bar changes the shaded regions.`);
    draw(act, an, risk);
  } catch (e) { if (!aborted(e)) $("#hmNote").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}

function draw(act, an, risk) {
  const c = HM.chart;
  if (!c) return;
  const err = act.series.err || [], tot = act.series.total || [];
  const [r0, r1] = sysMeta().range || [-Infinity, Infinity];
  // a 5-minute bin with no log lines inside the log's range is 0 lines (drawn on the floor), not a gap in the line
  const val = (v, t) => (v == null && (t < r0 || t > r1) ? null : HM.log ? Math.max(v ?? 0, 1) : v ?? 0);   // quiet 5-minute bins sit on the log floor
  const posv = err.filter((v) => v > 0).sort((a, b) => a - b);
  const med = posv.length ? posv[Math.floor(posv.length / 2)] : 1;
  const yAt = (t) => {
    if (!act.t.length) return 1;
    const i = Math.min(act.t.length - 1, Math.max(0, Math.floor((t - act.t[0]) / act.step_s)));
    let v = 0;
    for (let k = Math.max(0, i - 1); k <= Math.min(err.length - 1, i + 1); k++) v = Math.max(v, err[k] || 0);
    return Math.max(v, HM.log ? 1 : 0);
  };
  const regs = shown(an);
  const pts = regs.map((r) => ({ r, y: yAt(r.peak_t) }));
  const top = new Set([...pts].sort((a, b) => b.y - a.y).slice(0, 3).map((p) => p.r));
  const label = (r, y) => (an.kind === "groups" ? `${cat(r.category)} · ${fmtN(r.entities)} ${sysMeta().entity_kind}${r.entities === 1 ? "" : "s"}`
    : y / med >= 2 ? `Anomaly ×${fmtN(Math.round(y / med))}` : "Anomaly");
  const onsets = (risk?.onsets || []).map((o) => ({ xAxis: ms(o.onset), lineStyle: { color: C.critInk, type: [4, 3], width: 1.4 },
    label: { show: true, formatter: "labelled incident", position: "insideEndTop", color: C.critInk, fontSize: 11 } }));
  c.setOption({
    useUTC: true, animation: false,
    grid: { left: 62, right: 28, top: 34, bottom: 34 },
    tooltip: { ...tipCommon, trigger: "axis", axisPointer: { type: "line", lineStyle: { color: "#9AA8B6" } },
      formatter: (ps) => {
        const ls = ps.filter((p) => p.seriesType === "line" && p.value[1] != null);
        if (!ls.length) return "";
        const t = ls[0].value[0] / 1000;
        const inA = regs.find((r) => t >= r.start && t < r.end);
        return `<b>${fmtShort(t)}</b><br>${ls.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${fmtN(Math.round(p.value[1]))}</b>`).join("<br>")}${inA ? `<br><span style="color:${C.critInk}">● inside an anomaly — click for agents</span>` : ""}`;
      } },
    xAxis: { type: "time", min: ms(S.from), max: ms(S.to), ...axisCommon, axisLabel: { color: C.ink3, fontSize: 11.5, formatter: timeFmt, hideOverlap: true }, splitLine: { show: false } },
    yAxis: { type: HM.log ? "log" : "value", min: HM.log ? 1 : 0, ...axisCommon, name: "lines per 5 min", nameLocation: "end", nameGap: 12, nameTextStyle: { color: C.ink3, align: "left" }, axisLabel: { color: C.ink3, fontSize: 11.5, formatter: compact } },
    dataZoom: [{ type: "inside", filterMode: "none", zoomOnMouseWheel: true, moveOnMouseMove: false, moveOnMouseWheel: "shift", startValue: ms(S.from), endValue: ms(S.to) }],
    brush: { xAxisIndex: 0, brushType: "lineX", brushMode: "single", transformable: false, removeOnClick: true,
      brushStyle: { color: "rgba(15,157,143,0.12)", borderColor: "rgba(15,157,143,0.7)", borderWidth: 1 }, outOfBrush: { colorAlpha: 1 }, throttleType: "debounce", throttleDelay: 150 },
    toolbox: { show: false, feature: { brush: { type: ["lineX"] } } },
    series: [
      { name: "All lines", type: "line", showSymbol: false, silent: true, lineStyle: { width: 1.1, color: C.gray }, itemStyle: { color: C.gray },
        data: act.t.map((t, j) => [ms(t), val(tot[j], t)]) },
      { name: "Error-like lines", type: "line", showSymbol: false, silent: true, lineStyle: { width: 1.8, color: C.teal }, itemStyle: { color: C.teal },
        areaStyle: { color: "rgba(15,157,143,0.10)", origin: "start" }, data: act.t.map((t, j) => [ms(t), val(err[j], t)]),
        markArea: { silent: true, itemStyle: { color: "rgba(211,58,58,0.10)", borderColor: "rgba(211,58,58,0.35)", borderWidth: 0.6 },
          data: regs.map((r) => [{ xAxis: ms(r.start), ...skArea(r) }, { xAxis: ms(Math.max(r.end, r.start + BIN)) }]) },
        markLine: { silent: true, symbol: "none", data: [...onsets, ...cursorLine()] } },
      { name: "anomaly", type: "scatter", symbolSize: 9, cursor: "pointer", z: 5, labelLayout: { hideOverlap: true },
        itemStyle: { color: C.crit, borderColor: "#fff", borderWidth: 1.5 },
        data: pts.map((p) => ({ value: [ms(p.r.peak_t), p.y], r: p.r, ...skItem(p.r),
          label: skLabel(p.r, top.has(p.r), { show: top.has(p.r), formatter: label(p.r, p.y), position: "top", distance: 8, color: C.ink, fontWeight: 600, fontSize: 12.5 }) })),
        tooltip: { show: false } },
    ],
  }, true);
  c.dispatchAction({ type: "takeGlobalCursor", key: "brush", brushOption: { brushType: "lineX", brushMode: "single" } });
  c.off("click");
  c.on("click", { seriesName: "anomaly" }, (p) => { HM.brushedAt = performance.now(); anomalyMenu(p.event.event.clientX, p.event.event.clientY, p.data.r); });
  if (!regs.length && !act.t.length) closeLayer();
}
