// Correlation investigation report (plan section 9), shown above the incident view on the Correlation tab.
// Reads output.report from the Correlation Agent (app/agents/investigation) and shows: the root-cause card with
// confidence, the four score components as bars and the first raw line; the ranked alternatives; affected nodes,
// services, consequences and the first-appearance timeline; evidence for and against with raw lines; limitations;
// and the step-by-step investigation trace. The incident view below keeps the timeline chart and evidence graph.
import { $, $$, S, api, esc, f2, fmtHM, fmtN, fmtShort, sysMeta } from "./core.js";
import { askWhy } from "./advisor.js";

const DECIDER_NAMES = { intake: "intake", rule: "rule controller", groq: "Groq", gemini: "Gemini", llm: "language model",
  limit: "limit", ranking: "ranking", evidence: "evidence", context: "context", fallback: "fallback" };
const COMPONENTS = [["precedence", "Precedence", "came first in its incident, and before other categories on the same node"],
  ["cross_node", "Cross-node", "share of multi-category nodes where it came first"],
  ["transformer", "Transformer", "a transformer alarm began 15 min before to 60 min after its first line"],
  ["support", "Support", "lines, nodes reached and same-category spread links, against the other candidates"]];
const TIME_ARGS = new Set(["start", "end"]);
const CONFIDENCE_CHIP = { High: "teal", Medium: "", Low: "warn" };

const plural = (n, word) => `${fmtN(n)} ${word}${n === 1 ? "" : "s"}`;
const rawLineSlot = (line) => `<div class="inv-raw" data-line="${line}"><span class="muted" style="font-size:12.5px">line ${fmtN(line)}…</span></div>`;

function componentBars(components, weights) {
  return COMPONENTS.map(([key, label, meaning]) => {
    const value = components[key];
    const weight = weights[key];
    const bar = value == null
      ? '<span class="muted">not used: no recorded transformer scores here</span>'
      : `<span style="display:inline-block;width:160px;height:9px;border-radius:5px;background:var(--line,#e4e4e7);vertical-align:middle;overflow:hidden">
           <span style="display:block;height:100%;width:${Math.round(value * 100)}%;background:var(--teal,#0f766e)"></span></span>
         <span class="mono" style="margin-left:8px">${f2(value)}</span>`;
    return `<div class="inv-bar" style="display:grid;grid-template-columns:110px 1fr 90px;gap:8px;align-items:center;font-size:13.5px;margin:3px 0" data-tip="${esc(meaning)}">
      <span>${label}</span><span>${bar}</span><span class="muted">weight ${weight == null ? "–" : f2(weight)}</span></div>`;
  }).join("");
}

function rootCauseCard(report) {
  const rootCause = report.root_cause, confidence = report.confidence, investigation = report.investigation;
  if (!rootCause) {
    const questions = investigation.open_questions || [];
    return `<div class="callout why"><h3>Insufficient evidence: no root cause named</h3>
      ${report.incident ? `<p style="margin:0">Main incident: ${esc(report.incident.title)}</p>` : ""}
      ${questions.length ? `<ul class="findings" style="font-size:14px">${questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}</div>`;
  }
  const precursor = rootCause.precursor_incident ? ' <span class="chip" data-tip="The initiator of an earlier incident that shares nodes or categories with the main one">earlier incident</span>' : "";
  return `<div class="callout why">
    <h3>Root cause: ${esc(rootCause.name)}${precursor} <span class="chip ${CONFIDENCE_CHIP[confidence.level] ?? ""}">${esc(confidence.level)} confidence</span>
      <span class="muted" style="font-size:13.5px">score ${f2(rootCause.score)}</span> ${askWhy("Why did this happen?", "RC")}</h3>
    ${componentBars(rootCause.components, report.weights)}
    <p style="margin:10px 0 4px">First appearance: <b>${esc(rootCause.first_entity)}</b> at ${fmtShort(rootCause.first_seen)}</p>
    ${rawLineSlot(rootCause.first_line)}
    <p class="muted" style="font-size:12.5px;margin:8px 0 0">${esc(confidence.rule)}</p></div>`;
}

function alternativesTable(report) {
  if (!report.alternatives?.length) return "";
  const rows = report.alternatives.map((alt) => `<tr><td>${esc(alt.name)}${alt.precursor_incident ? ' <span class="chip">earlier incident</span>' : ""}</td>
    <td class="num">${f2(alt.score)}</td><td class="num muted">${f2(alt.score_without_transformer)}</td>
    <td class="muted" style="font-size:13px">${COMPONENTS.map(([key, label]) => `${label} ${alt.components[key] == null ? "–" : f2(alt.components[key])}`).join(" · ")}</td></tr>`).join("");
  return `<h3 style="margin-top:16px">${report.root_cause ? "Alternatives" : "Candidates"}</h3>
    <table class="t"><thead><tr><th>Category</th><th class="num">Score</th><th class="num">Without transformer</th><th>Components</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function affectedBlock(report, kind) {
  const incident = report.incident;
  if (!incident) return "";
  const chips = (items) => items.map((x) => `<span class="chip">${esc(x)}</span>`).join("");
  const timelineRows = report.timeline.map((row) => `<tr><td class="mono">${fmtHM(row.t)}</td><td>${esc(row.entity)}</td>
    <td>${esc(row.name)}</td><td class="muted">${esc(row.what)}</td><td>${rawLineSlot(row.line)}</td></tr>`).join("");
  return `<h3 style="margin-top:16px">Affected ${kind}s and services</h3>
    <p style="margin:0 0 6px;font-size:14px"><b>${esc(incident.title)}</b> · ${fmtShort(incident.start)} → ${fmtHM(incident.end)}${incident.ongoing ? " · active" : ""}
      · ${plural(incident.nodes, kind)} · ${fmtN(incident.lines)} lines</p>
    <dl class="kv" style="font-size:14px">
      <dt>Services</dt><dd>${incident.services.length ? chips(incident.services) : '<span class="muted">not named in the messages</span>'}</dd>
      <dt>Consequences</dt><dd>${incident.consequences.length ? chips(incident.consequences) : '<span class="muted">–</span>'}</dd>
      ${incident.locations?.length ? `<dt>Where</dt><dd>${incident.locations.map((l) => `<span class="chip">${esc(l.name)} · ${fmtN(l.count)}</span>`).join("")}</dd>` : ""}
    </dl>
    <details class="more"><summary>First appearances across ${kind}s (${report.timeline.length}); the timeline chart is in the incident view below</summary>
      <table class="t" style="margin-top:8px"><thead><tr><th>Time</th><th>${kind[0].toUpperCase() + kind.slice(1)}</th><th>Category</th><th>What</th><th>Raw line</th></tr></thead>
      <tbody>${timelineRows}</tbody></table></details>`;
}

function evidenceList(title, items, emptyText) {
  const body = items.length
    ? `<ul class="findings" style="font-size:14px">${items.map((item) => `<li>${esc(item.text)}${item.lines.map(rawLineSlot).join("")}</li>`).join("")}</ul>`
    : `<p class="muted">${emptyText}</p>`;
  return `<div><h3>${title}</h3>${body}</div>`;
}

function argValueText(key, value) {
  if (TIME_ARGS.has(key) && typeof value === "number") return fmtShort(value);
  if (Array.isArray(value)) return value.map((v) => (typeof v === "number" ? fmtHM(v) : v)).join("–");
  return value;
}

function argsText(args) {
  return Object.entries(args || {})
    .filter(([key]) => key !== "open_questions" && key !== "reason")
    .map(([key, value]) => `${key}=${argValueText(key, value)}`)
    .join(", ");
}

function traceTable(trace) {
  const rows = trace.map((row, i) => `<tr>
    <td class="num">${i + 1}</td>
    <td><b>${esc(DECIDER_NAMES[row.decided_by] || row.decided_by)}</b></td>
    <td style="max-width:320px">${esc(row.reason || "")}</td>
    <td><span class="mono">${esc(row.tool)}</span>${argsText(row.args) ? `<br><span class="muted" style="font-size:12.5px">${esc(argsText(row.args))}</span>` : ""}</td>
    <td style="max-width:380px">${row.summary !== row.reason ? esc(row.summary) : ""}${row.status !== "ok" ? ` <span class="chip bad">${esc(row.status)}</span>` : ""}</td>
    <td>${row.cached ? '<span class="chip">cached</span>' : ""}</td>
    <td class="num muted">${f2(row.ms, 0)} ms</td></tr>`).join("");
  return `<h3 style="margin-top:16px">How the investigation went</h3>
    <table class="t inv-trace" style="font-size:13.5px"><thead><tr><th class="num">#</th><th>Decided by</th><th>Reason</th><th>Tool and arguments</th><th>Result</th><th></th><th class="num">Time</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

async function fillRawLines(panel) {
  for (const slot of $$(".inv-raw", panel)) {
    try {
      const line = await api("line", { system: S.sys, line_no: slot.dataset.line });
      slot.innerHTML = `<div class="rawline" style="margin:4px 0">${esc(line.text || line.unavailable || "not available")}</div>`;
    } catch (e) {
      slot.innerHTML = `<div class="err">${esc(e.message)}</div>`;
    }
  }
}

export function renderInvestigation(result, el) {
  $("#invPanel")?.remove();
  const report = result?.output?.report;
  if (!report || !el?.parentNode) return;
  const investigation = report.investigation;
  const kind = sysMeta()?.entity_kind || "node";
  const panel = document.createElement("section");
  panel.className = "panel";
  panel.id = "invPanel";
  panel.style.marginTop = "18px";
  panel.innerHTML = `
    <div class="panel-head"><div><h2>Investigation</h2>
      <p class="sub">${plural(investigation.steps, "step")}, decided by: ${esc(investigation.decided_by.map((d) => DECIDER_NAMES[d] || d).join(" / "))}
        · look-back ${f2(investigation.lookback_h, 1)} h (${fmtShort(investigation.region[0])} → ${fmtHM(investigation.region[1])})
        · stopped: ${esc(investigation.stop_reason || "–")}</p></div></div>
    ${rootCauseCard(report)}
    ${alternativesTable(report)}
    ${affectedBlock(report, kind)}
    <div class="grid-main" style="margin-top:16px">
      ${evidenceList("Supporting evidence", report.supporting, "None.")}
      ${evidenceList("Contradicting evidence", report.contradicting, "None found.")}
    </div>
    <h3 style="margin-top:16px">Limitations</h3>
    <ul class="findings" style="font-size:13.5px">${report.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>
    ${traceTable(report.trace)}`;
  el.parentNode.insertBefore(panel, el);
  fillRawLines(panel);
}
