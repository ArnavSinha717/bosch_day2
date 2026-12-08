// Evaluation: every number read from the saved evaluation reports (no recomputation in the browser).
import { $, $$, C, S, api, axisCommon, chart, esc, f2, fmtDur, fmtN, fmtShort, info, ms, pct, tipCommon } from "./core.js";

const MODEL = {
  B0_persistence: "B0 Persistence (rule)", B1_error_rate: "B1 Error rate (rule)", B2_novelty: "B2 Novelty (rule)",
  M3_logreg_U: "M3 Logistic · stats", M3s_logreg_US: "M3s Logistic · stats + semantic", M4_lgbm_P: "M4 LightGBM · templates",
  M5_lgbm_U: "M5 LightGBM · stats", M5s_lgbm_US: "M5s LightGBM · stats + semantic", A1_lgbm_S: "A1 LightGBM · semantic only",
  M6_lgbm_USP: "M6 LightGBM · all features", N1_gru_stat: "N1 GRU · stats", N1s_gru_statsem: "N1s GRU · stats + semantic",
  N2_xattn: "N2 Cross-attention", E1_ens_trees_gru: "E1 Ensemble · trees + GRU", E2_ens_all: "E2 Ensemble · all",
  D0_error_ratio: "D0 Error ratio (rule)", D1_novelty: "D1 Novelty (rule)", D2_iforest_stat: "D2 Isolation forest · stats",
  D3_iforest_sem: "D3 Isolation forest · semantic", D4_knn_sem: "D4 kNN · semantic",
  D5_iforest_sem_normal_only: "D5 Isolation forest · normal-only", D6_knn_stat_sem_normal_only: "D6 kNN · stats + semantic, normal-only",
};
const mname = (m) => MODEL[m] || m;
const isRule = (m) => /^(B\d|D0|D1)/.test(m);
const HLAB = { 30: "30 min", 60: "1 h", 120: "2 h", 360: "6 h" };
const HNAME = { R0_majority: "R0 Majority class", R1_keyword_categories: "R1 Keyword categories", R2_zero_shot_semantic: "R2 Zero-shot semantic", R3_logreg_loao: "R3 Logistic (leave-one-app-out)", R4_lgbm_loao: "R4 LightGBM (leave-one-app-out)" };
const SYSN = { bgl: "BGL", thunderbird: "Thunderbird" };
const EV = { tab: "prediction", sys: "bgl", h: "120", metric: "ap", dir: "bgl_to_thunderbird", rc: "R3_logreg_loao", view: "share", R: null };
const sysOpts = (v) => ["bgl", "thunderbird"].map((s) => `<option value="${s}" ${s === v ? "selected" : ""}>${SYSN[s]}</option>`).join("");
const bar = (color) => ({ color, borderRadius: [0, 4, 4, 0] });

export async function pageEvaluation(root) {
  if (S.sys === "hadoop") EV.tab = "rootcause";
  root.innerHTML = `<div class="page-head"><div><h1>Evaluation</h1><p>How well each part works, read from the saved evaluation reports. Gray bars are simple rules to beat.</p></div></div>
  <div class="tabs" role="tablist">${[["prediction", "Prediction"], ["detection", "Detection"], ["correlation", "Correlation"], ["transfer", "Transfer"], ["rootcause", "Root cause"]].map(([k, l]) => `<button role="tab" data-t="${k}" aria-selected="${EV.tab === k}">${l}</button>`).join("")}</div>
  <div id="evBody"><div class="loading">Loading…</div></div>`;
  $$(".tabs [data-t]", root).forEach((b) => (b.onclick = () => { EV.tab = b.dataset.t; pageEvaluation(root); }));
  EV.R = EV.R || (await api("evaluation"));
  ({ prediction: evPrediction, detection: evDetection, transfer: evTransfer, correlation: evCorrelation, rootcause: evRoot })[EV.tab]($("#evBody"));
}

function bars(el, rows, key, fmt, color, extra = {}) {
  const data = [...rows].reverse();
  chart(el).setOption({ animation: false, grid: { left: 18, right: 70, top: 6, bottom: 24, containLabel: true }, tooltip: { ...tipCommon, ...(extra.tooltip || {}) },
    xAxis: { type: "value", ...axisCommon, max: extra.max ?? null }, yAxis: { type: "category", data: data.map((r) => r.label), ...axisCommon, axisLabel: { color: C.ink, fontSize: 12.5 } },
    series: [{ type: "bar", barWidth: 13, data: data.map((r) => ({ value: r[key], itemStyle: bar(color(r)) })),
      label: { show: true, position: "right", color: C.ink2, fontSize: 12, formatter: (p) => fmt(p.value) }, markLine: extra.markLine }] }, true);
}

function evPrediction(el) {
  const P = EV.R.prediction[EV.sys];
  if (!P[EV.h]) EV.h = "120";
  const H = P[EV.h];
  const rows = [...H.rows].sort((a, b) => (EV.metric === "recall" ? b.recall - a.recall : b.ap - a.ap)).map((r) => ({ ...r, label: mname(r.model) }));
  el.innerHTML = `<div class="ctrls"><label>System</label><select id="eS">${sysOpts(EV.sys)}</select>
    <label>Horizon</label><select id="eH">${Object.keys(P).map((h) => `<option value="${h}" ${h === EV.h ? "selected" : ""}>${HLAB[h]}</option>`).join("")}</select>
    <div class="seg"><button data-m="ap" aria-pressed="${EV.metric === "ap"}">Average precision</button><button data-m="recall" aria-pressed="${EV.metric === "recall"}">Incidents warned</button><button data-m="pr" aria-pressed="${EV.metric === "pr"}">PR curve</button></div></div>
  <section class="panel"><div class="panel-head"><div><h2>${EV.metric === "recall" ? "Incidents warned at 1 false alarm per day" : EV.metric === "pr" ? "Precision and recall" : "Average precision"}</h2><p class="sub">Will a new incident start within ${HLAB[EV.h]}? ${SYSN[EV.sys]}, rolling-origin test folds.</p></div>
    ${info("Rolling-origin evaluation: the timeline is cut into 10 blocks; each of the last 5 is predicted by models trained only on earlier blocks, with thresholds set on the block just before it. A model that guesses scores the base rate.")}</div>
    <div id="evChart" style="height:${EV.metric === "pr" ? 340 : Math.max(300, rows.length * 26 + 40)}px"></div></section>
  <section class="panel"><div class="panel-head"><div><h2>All models</h2><p class="sub">Best simple rule: ${esc(mname(H.best_baseline))}</p></div>${info("Warned = an alarm 0 to " + HLAB[EV.h] + " before the onset, at thresholds that allowed 1 false alarm/day on validation. Significance: paired day-block bootstrap against the best simple rule (n.s. = interval includes 0).")}</div>
    <table class="t"><thead><tr><th>Model</th><th class="num">AP</th><th class="num">Base rate</th><th class="num">ROC-AUC</th><th class="num">Warned</th><th class="num">False alarms/day</th><th class="num">Median lead</th><th>vs best rule</th></tr></thead>
    <tbody>${rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="num">${f2(r.ap, 3)}</td><td class="num">${f2(r.base_rate, 3)}</td><td class="num">${f2(r.roc_auc, 3)}</td><td class="num">${r.detected}/${r.onsets} (${pct(r.recall)})</td><td class="num">${f2(r.fa_per_day)}</td><td class="num">${r.median_lead_min == null ? "–" : fmtDur(r.median_lead_min)}</td>
      <td style="font-size:13px">${r.model === H.best_baseline || r.d_ap_ci == null ? '<span class="muted">–</span>' : [r.beats_best_baseline_ap ? "AP higher ✓" : "AP n.s.", r.beats_best_baseline_recall ? "recall higher ✓" : "recall n.s."].join(" · ")}</td></tr>`).join("")}</tbody></table></section>`;
  $("#eS").onchange = (e) => { EV.sys = e.target.value; evPrediction(el); };
  $("#eH").onchange = (e) => { EV.h = e.target.value; evPrediction(el); };
  $$("[data-m]", el).forEach((b) => (b.onclick = () => { EV.metric = b.dataset.m; evPrediction(el); }));
  if (EV.metric === "pr") {
    const c = chart($("#evChart"));
    Promise.all(["M5s_lgbm_US", H.best_baseline].filter(Boolean).map((m) => api("pr_curve", { system: EV.sys, horizon: EV.h, model: m }).catch(() => null))).then((cs) => {
      const ok = cs.filter(Boolean);
      c.setOption({ animation: false, grid: { left: 56, right: 20, top: 30, bottom: 44 }, legend: { top: 0, textStyle: { color: C.ink2 } }, tooltip: { ...tipCommon, trigger: "axis" },
        xAxis: { type: "value", name: "recall (samples)", nameLocation: "middle", nameGap: 28, min: 0, max: 1, ...axisCommon }, yAxis: { type: "value", name: "precision", nameLocation: "middle", nameGap: 40, min: 0, ...axisCommon },
        series: ok.map((p, i) => ({ name: mname(p.model), type: "line", showSymbol: false, lineStyle: { width: 2, color: [C.blue, C.gray][i] }, itemStyle: { color: [C.blue, C.gray][i] }, data: p.recall.map((r, j) => [r, p.precision[j]]),
          markLine: i === 0 ? { silent: true, symbol: "none", data: [{ yAxis: p.base_rate, lineStyle: { color: C.ink3, type: "dashed" }, label: { formatter: `base rate ${f2(p.base_rate, 3)}`, color: C.ink3 } }] } : undefined })) }, true);
    });
  } else {
    const key = EV.metric;
    bars($("#evChart"), rows, key, (v) => (key === "ap" ? f2(v, 3) : pct(v)), (r) => (isRule(r.model) ? C.gray : C.blue), {
      max: key === "recall" ? 1 : null,
      tooltip: { formatter: (p) => { const r = [...rows].reverse()[p.dataIndex]; return `<b>${esc(r.label)}</b><br>AP ${f2(r.ap, 3)} (base rate ${f2(r.base_rate, 3)})<br>warned ${r.detected}/${r.onsets} at ${f2(r.fa_per_day)} false alarms/day`; } },
      markLine: key === "ap" ? { silent: true, symbol: "none", data: [{ xAxis: rows[0].base_rate, lineStyle: { color: C.ink3, type: "dashed" }, label: { formatter: "base rate", color: C.ink3, position: "end" } }] } : undefined });
  }
}

function evDetection(el) {
  const D = EV.R.detection[EV.sys];
  const rows = Object.entries(D.detectors).map(([k, v]) => ({ k, label: mname(k), ...v })).sort((a, b) => b.ap - a.ap);
  el.innerHTML = `<div class="ctrls"><label>System</label><select id="eS">${sysOpts(EV.sys)}</select></div>
  <section class="panel"><div class="panel-head"><div><h2>Anomaly detectors: average precision</h2><p class="sub">Is the current 5-minute bin part of a labelled alert? Base rate ${f2(D.base_rate, 3)}. These are the models on the Overview plot.</p></div>
    ${info(`Fitted on the training period without labels; scored on the chronological test split (${fmtN(D.test_alert_bins)} alert bins of ${fmtN(D.test_bins)}).`)}</div>
    <div id="evChart" style="height:${rows.length * 34 + 50}px"></div></section>
  <section class="panel"><table class="t"><thead><tr><th>Detector</th><th class="num">ROC-AUC</th><th class="num">AP</th><th class="num">Precision in top 5%</th><th class="num">Recall in top 5%</th></tr></thead><tbody>
  ${rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="num">${f2(r.roc_auc, 3)}</td><td class="num">${f2(r.ap, 3)}</td><td class="num">${pct(r.precision_top5pct)}</td><td class="num">${pct(r.recall_top5pct)}</td></tr>`).join("")}</tbody></table></section>`;
  $("#eS").onchange = (e) => { EV.sys = e.target.value; evDetection(el); };
  bars($("#evChart"), rows, "ap", (v) => f2(v, 3), (r) => (isRule(r.k) ? C.gray : C.teal), { max: 1,
    markLine: { silent: true, symbol: "none", data: [{ xAxis: D.base_rate, lineStyle: { color: C.ink3, type: "dashed" }, label: { formatter: "base rate", color: C.ink3 } }] } });
}

function evTransfer(el) {
  const X = EV.R.transfer[EV.dir];
  const Hs = Object.keys(X.horizons);
  if (!Hs.includes(EV.h)) EV.h = Hs.includes("120") ? "120" : Hs[0];
  const H = X.horizons[EV.h];
  const methods = ["Z0", "Z1", "F1", "F3", "F7"];
  const ML = { Z0: "Z0 source thresholds", Z1: "Z1 label-free target thresholds", F1: "F1 1 labelled target day", F3: "F3 3 days", F7: "F7 7 days" };
  const rows = Object.entries(H).map(([m, v]) => ({ m, label: mname(m), ap: v.ranking.ap, base: v.ranking.base_rate, z1: v.Z1?.["1.0"]?.recall ?? 0, ...Object.fromEntries(methods.map((k) => [k, v[k]?.["1.0"]])) }));
  rows.sort((a, b) => b.z1 - a.z1);
  el.innerHTML = `<div class="ctrls"><label>Direction</label><select id="eD">${Object.keys(EV.R.transfer).map((k) => `<option value="${k}" ${k === EV.dir ? "selected" : ""}>${k.replace("_to_", " → ").replace("bgl", "BGL").replace("thunderbird", "Thunderbird")}</option>`).join("")}</select>
    <label>Horizon</label><select id="eH">${Hs.map((h) => `<option value="${h}" ${h === EV.h ? "selected" : ""}>${HLAB[h]}</option>`).join("")}</select></div>
  <section class="panel"><div class="panel-head"><div><h2>Trained on ${SYSN[X.source]}, tested on ${SYSN[X.target]}</h2><p class="sub">Incidents warned at 1 false alarm/day with label-free target thresholds (Z1). ${fmtN(X.target_test_onsets)} test incidents over ${f2(X.target_test_days, 0)} days.</p></div>
    ${info(methods.map((k) => `${k}: ${ML[k]}`).join(" · ") + ". Thunderbird → BGL shows no skill; it is reported as measured.")}</div>
    <div id="evChart" style="height:${rows.length * 28 + 50}px"></div></section>
  <section class="panel"><table class="t"><thead><tr><th>Model</th><th class="num">AP (base ${f2(rows[0]?.base, 3)})</th>${methods.map((k) => `<th class="num" data-tip="${ML[k]}">${k} warned · FA/day</th>`).join("")}</tr></thead><tbody>
  ${rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="num">${f2(r.ap, 3)}</td>${methods.map((k) => `<td class="num">${r[k] ? `${pct(r[k].recall)} · ${f2(r[k].false_alarms_per_day, 1)}` : "–"}</td>`).join("")}</tr>`).join("")}</tbody></table></section>`;
  $("#eD").onchange = (e) => { EV.dir = e.target.value; evTransfer(el); };
  $("#eH").onchange = (e) => { EV.h = e.target.value; evTransfer(el); };
  bars($("#evChart"), rows, "z1", (v) => pct(v), (r) => (isRule(r.m) ? C.gray : C.blue), { max: 1 });
}

function evCorrelation(el) {
  const K = EV.R.correlation[EV.sys];
  const ML = { C0_time: "C0 time only", C1_time_category: "C1 time + category", C2_time_entity: "C2 time + entity", C3_correlated: "C3 correlated (ours)" };
  const rows = Object.entries(K.methods).map(([k, v]) => ({ k, label: ML[k] || k, ...v }));
  el.innerHTML = `<div class="ctrls"><label>System</label><select id="eS">${sysOpts(EV.sys)}</select>
    <div class="seg"><button data-v="share" aria-pressed="${EV.view !== "p95"}">Largest group's share</button><button data-v="p95" aria-pressed="${EV.view === "p95"}">95th-percentile duration</button></div></div>
  <section class="panel"><div class="panel-head"><div><h2>Correlation methods</h2><p class="sub">${K.last_days ? `Last ${K.last_days} days` : "Whole log"}: ${fmtN(K.error_lines)} error-like lines. Lower is better on both views (no giant catch-all group).</p></div>
    ${info(`Chronic background templates excluded: ${fmtN(K.chronic_templates_excluded)}. These are grouping statistics, not a validated fault count; ground truth for correlation is limited to alert labels.`)}</div>
    <div id="evChart" style="height:220px"></div></section>
  <section class="panel"><table class="t"><thead><tr><th>Method</th><th class="num">Groups</th><th class="num">Median duration</th><th class="num">p95 duration</th><th class="num">Largest share</th><th class="num" data-tip="Share of a group's alert lines carrying its most common alert label">Label purity</th><th class="num" data-tip="Into how many groups one labelled incident is split (1 is ideal)">Fragmentation</th></tr></thead><tbody>
  ${rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="num">${fmtN(r.incidents)}</td><td class="num">${fmtDur(r.duration_min_median)}</td><td class="num">${fmtDur(r.duration_min_p95)}</td><td class="num">${pct(r.largest_incident_share_of_lines, 1)}</td><td class="num">${f2(r.purity, 3)}</td><td class="num">${f2(r.fragmentation_mean, 2)}</td></tr>`).join("")}</tbody></table></section>`;
  $("#eS").onchange = (e) => { EV.sys = e.target.value; evCorrelation(el); };
  $$("[data-v]", el).forEach((b) => (b.onclick = () => { EV.view = b.dataset.v; evCorrelation(el); }));
  const key = EV.view === "p95" ? "duration_min_p95" : "largest_incident_share_of_lines";
  bars($("#evChart"), rows, key, (v) => (key === "duration_min_p95" ? fmtDur(v) : pct(v, 1)), (r) => (r.k === "C3_correlated" ? C.teal : C.gray));
}

function evRoot(el) {
  const R = EV.R.rootcause;
  const m = R.methods[EV.rc];
  const L = R.labels;
  el.innerHTML = `<div class="ctrls"><label>Method</label><select id="eM">${Object.keys(R.methods).map((k) => `<option value="${k}" ${k === EV.rc ? "selected" : ""}>${esc(HNAME[k] || k)}</option>`).join("")}</select></div>
  <div class="grid-2">
  <section class="panel"><div class="panel-head"><div><h2>Hadoop root cause</h2><p class="sub">${R.applications} applications. Rows: benchmark label; columns: predicted.</p></div>${info("R0 always predicts the most common class. R2 uses no training labels; R3/R4 are trained leave-one-application-out.")}</div><div id="evChart" style="height:320px"></div></section>
  <section class="panel"><table class="t"><thead><tr><th>Method</th><th class="num">Accuracy</th><th class="num">Macro-F1</th></tr></thead><tbody>${Object.entries(R.methods).map(([k, v]) => `<tr ${k === EV.rc ? 'aria-selected="true"' : ""}><td>${esc(HNAME[k] || k)}</td><td class="num">${pct(v.accuracy)}</td><td class="num">${f2(v.macro_f1)}</td></tr>`).join("")}</tbody></table>
  <p class="muted" style="font-size:13.5px">Labels: ${Object.entries(R.label_counts).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", ")}.</p></section></div>`;
  $("#eM").onchange = (e) => { EV.rc = e.target.value; evRoot(el); };
  const data = [];
  m.confusion.forEach((row, i) => row.forEach((v, j) => data.push([j, L.length - 1 - i, v])));
  const mx = Math.max(...data.map((d) => d[2]));
  chart($("#evChart")).setOption({ animation: false, grid: { left: 130, right: 20, top: 10, bottom: 50 }, tooltip: { ...tipCommon, formatter: (p) => `label ${L[L.length - 1 - p.value[1]]}, predicted ${L[p.value[0]]}: ${p.value[2]}` },
    xAxis: { type: "category", data: L.map((x) => x.replace("_", " ")), ...axisCommon, name: "predicted", nameLocation: "middle", nameGap: 30, splitLine: { show: false } },
    yAxis: { type: "category", data: [...L].reverse().map((x) => x.replace("_", " ")), ...axisCommon, splitLine: { show: false } },
    visualMap: { show: false, min: 0, max: mx, inRange: { color: ["#F5F7FA", "#9cc3ee", "#2a78d6"] } },
    series: [{ type: "heatmap", data, label: { show: true, color: C.ink, fontSize: 13 }, itemStyle: { borderColor: "#fff", borderWidth: 2 } }] }, true);
}
