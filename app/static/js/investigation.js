// Correlation investigation report (Build 1), shown above the incident view on the Correlation tab:
// root cause with confidence, alternatives, evidence for and against with raw log lines, limitations, and the
// investigation trace as a numbered list. Every value comes from output.report (app/agents/investigation).
import { $, $$, S, api, esc, f2, fmtHM, fmtN, fmtShort } from "./core.js";

const WHO = { intake: "intake", rule: "rule controller", gemini: "Gemini", limit: "limit", ranking: "ranking", evidence: "evidence", context: "context", fallback: "fallback" };
const COMP = [["precedence", "Precedence"], ["cross_node", "Cross-node"], ["transformer", "Transformer"], ["support", "Support"]];

const lineLinks = (lines) => (lines || []).map((n) => `<button class="chip inv-line" data-line="${n}" data-tip="Show the raw log line">line ${fmtN(n)}</button>`).join("");
const comps = (c) => COMP.map(([k, n]) => `${n} ${c[k] == null ? "–" : f2(c[k])}`).join(" · ");

export function renderInvestigation(r, el) {
  $("#invPanel")?.remove();
  const rep = r?.output?.report;
  if (!rep || !el?.parentNode) return;
  const rc = rep.root_cause, inc = rep.incident, conf = rep.confidence, inv = rep.investigation;
  const panel = document.createElement("section");
  panel.className = "panel";
  panel.id = "invPanel";
  panel.style.marginTop = "18px";
  panel.innerHTML = `
    <div class="panel-head"><div><h2>Investigation</h2>
      <p class="sub">${inv.steps} step${inv.steps === 1 ? "" : "s"} by the ${esc(inv.decided_by.join(" / "))} controller · look-back ${f2(inv.lookback_h, 1)} h (${fmtShort(inv.region[0])} → ${fmtHM(inv.region[1])}) · stopped: ${esc(inv.stop_reason || "–")}</p></div></div>
    <div class="callout why">
      ${rc ? `<h3>Root cause: ${esc(rc.name)} <span class="chip ${conf.level === "High" ? "teal" : conf.level === "Low" ? "warn" : ""}">${esc(conf.level)} confidence</span> <span class="muted" style="font-size:13.5px">score ${f2(rc.score)}</span></h3>
        <p style="margin:0 0 6px">First seen on <b>${esc(rc.first_entity)}</b> at ${fmtShort(rc.first_seen)} ${lineLinks([rc.first_line])}</p>
        <p class="muted" style="font-size:13px;margin:0">${esc(comps(rc.components))}</p>`
      : `<h3>Insufficient evidence: no root cause named</h3>${inc ? `<p style="margin:0">Main incident: ${esc(inc.title)}</p>` : ""}
        ${inv.open_questions?.length ? `<ul class="findings" style="font-size:14px">${inv.open_questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}`}
      <p class="muted" style="font-size:12.5px;margin:8px 0 0">Confidence levels are rule-of-thumb thresholds, not measured accuracy: these logs carry no root-cause labels.</p>
    </div>
    ${inc ? `<p style="margin:12px 0 0;font-size:14px"><b>${esc(inc.title)}</b> · ${fmtShort(inc.start)} → ${fmtHM(inc.end)}${inc.ongoing ? " · active" : ""} · ${fmtN(inc.lines)} lines
      ${inc.services?.length ? ` · services: ${inc.services.map(esc).join(", ")}` : ""}${inc.consequences?.length ? ` · consequences: ${inc.consequences.map(esc).join(", ")}` : ""}</p>` : ""}
    ${rep.alternatives?.length ? `<h3 style="margin-top:16px">${rc ? "Alternatives" : "Candidates"}</h3>
      <table class="t"><thead><tr><th>Category</th><th class="num">Score</th><th class="num">Without transformer</th><th>Components</th></tr></thead><tbody>
      ${rep.alternatives.map((a) => `<tr><td>${esc(a.name)}</td><td class="num">${f2(a.score)}</td><td class="num">${f2(a.score_without_transformer)}</td><td class="muted" style="font-size:13px">${esc(comps(a.components))}</td></tr>`).join("")}</tbody></table>` : ""}
    <div class="grid-main" style="margin-top:16px">
      <div><h3>Supporting evidence</h3>${rep.supporting.length ? `<ul class="findings" style="font-size:14px">${rep.supporting.map((s) => `<li>${esc(s.text)} ${lineLinks(s.lines)}</li>`).join("")}</ul>` : '<p class="muted">None.</p>'}</div>
      <div><h3>Contradicting evidence</h3>${rep.contradicting.length ? `<ul class="findings" style="font-size:14px">${rep.contradicting.map((s) => `<li>${esc(s.text)} ${lineLinks(s.lines)}</li>`).join("")}</ul>` : '<p class="muted">None found.</p>'}</div>
    </div>
    <h3 style="margin-top:16px">Limitations</h3>
    <ul class="findings" style="font-size:13.5px">${rep.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>
    <details class="more" style="margin-top:12px"><summary>How the investigation went (${rep.trace.length} steps)</summary>
      <ol style="font-size:13.5px;margin:10px 0 0;padding-left:22px">${rep.trace.map((t) => `<li style="margin-bottom:6px">
        <b>${esc(WHO[t.decided_by] || t.decided_by)}</b> · <span class="mono">${esc(t.tool)}</span>${t.cached ? ' <span class="chip">cached</span>' : ""}${t.status !== "ok" ? ` <span class="chip bad">${esc(t.status)}</span>` : ""}
        <span class="muted">${f2(t.ms, 0)} ms</span><br>
        ${t.reason ? `<span class="muted">${esc(t.reason)}</span>` : ""}${t.summary !== t.reason ? `${t.reason ? "<br>" : ""}→ ${esc(t.summary)}` : ""}</li>`).join("")}</ol>
    </details>`;
  el.parentNode.insertBefore(panel, el);
  $$(".inv-line", panel).forEach((b) => (b.onclick = async () => {
    const host = b.closest("li") || b.closest(".callout");
    let box = $(`.inv-raw[data-line="${b.dataset.line}"]`, host);
    if (box) { box.remove(); return; }       // a second click hides the line again
    box = document.createElement("div");
    box.className = "inv-raw";
    box.dataset.line = b.dataset.line;
    box.style.margin = "6px 0";
    host.appendChild(box);
    try {
      const L = await api("line", { system: S.sys, line_no: b.dataset.line });
      box.innerHTML = `<div class="rawline">${esc(L.text || L.unavailable || "not available")}</div>`;
    } catch (e) { box.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
  }));
}
