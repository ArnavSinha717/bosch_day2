// Agents catalog: the six agents (Detector, Skeptic, Correlation, Prediction, Recommendation, Advisor) from
// /api/agents, each with its role, its tools and when it runs. Reads only that route; draws into the given element.
import { api, esc } from "./core.js";

const WHEN = {
  detector: "Day 1 · every view",
  skeptic: "Day 1 · every anomaly",
  correlation: "Pipeline · step 1",
  prediction: "Pipeline · step 2",
  recommendation: "Pipeline · step 3",
  advisor: "On demand · its own graph",
};

export async function drawCatalog(el) {
  if (!el) return;
  try {
    const out = await api("agents", {}, "ag-catalog");
    el.innerHTML = `<div class="panel-head"><div><h2>Agent catalog</h2>
      <p class="sub">All ${out.agents.length} agents. The pipeline runs ${out.pipeline.join(" → ")} as one
      ${esc(out.framework)}; the Advisor answers questions from its results.</p></div></div>
      <div class="catalog">${out.agents.map(agentCard).join("")}</div>`;
  } catch (error) {
    el.innerHTML = `<p class="err">${esc(error.message)}</p>`;
  }
}

function agentCard(agent) {
  const tools = agent.tools.map((tool) => `<span class="chip mono">${esc(tool)}</span>`).join("");
  return `<article class="catalog-card">
    <div class="catalog-top"><b>${esc(agent.name)}</b><span class="muted">${esc(WHEN[agent.id] || "")}</span></div>
    <p>${esc(agent.role)}</p>
    <div class="catalog-tools">${tools}</div>
  </article>`;
}
