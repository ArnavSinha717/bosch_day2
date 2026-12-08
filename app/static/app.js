// LogPulse Day 2 dashboard: router. Views live in js/: home (one plot with anomaly regions), agents (the three
// standalone agents and their LangGraph pipeline), evaluation (saved reports). Shared state is the URL hash.
import { $, $$, META, S, closeLayer, defaults, disposeCharts, esc, hashOf, isTS, loadModels, onRefresh, parseHash, renderCtx, rmeta, setMeta, api, ui } from "./js/core.js";
import { pageOverview, updateOverview } from "./js/home.js";
import { pageAgents, updateAgents } from "./js/agents.js";
import { pageEvaluation } from "./js/evaluation.js";
import { initAdvisor } from "./js/advisor.js";

const PAGES = { overview: pageOverview, agents: pageAgents, evaluation: pageEvaluation };
const UPDATES = { overview: updateOverview, agents: updateAgents };
// older links (incidents / prediction / actions pages) open the matching agent tab
const LEGACY = { incidents: "correlation", prediction: "prediction", actions: "recommendation" };
let lastKey = null;

function refresh() {
  // light update (replay tick, zoom, incident selection) when the page structure is unchanged
  const key = [S.page, S.sys, S.h, S.m, S.page === "agents" ? [S.tab, S.rs, S.re, S.g].join(":") : ""].join("|");
  renderCtx();
  if (key === lastKey && UPDATES[S.page]) {
    if (ui.busy) { ui.again = true; return; }
    ui.busy = true;
    Promise.resolve(UPDATES[S.page]()).finally(() => { ui.busy = false; if (ui.again) { ui.again = false; refresh(); } });
    return;
  }
  lastKey = key;
  closeLayer();
  disposeCharts();
  $$(".nav a[data-page]").forEach((a) => a.setAttribute("aria-current", a.dataset.page === S.page ? "page" : "false"));
  const root = $("#page");
  if (S.page !== "evaluation" && !isTS()) { S.page = "evaluation"; history.replaceState(null, "", hashOf(S)); return refresh(); }
  if (S.page !== "evaluation" && !rmeta()) { root.innerHTML = `<div class="empty">The forecast replay for ${esc(S.sys)} is not built yet. Run <code>python -m lp2.uidata folds ${esc(S.sys)}</code>.</div>`; return; }
  (PAGES[S.page] || pageOverview)(root);
}
onRefresh(refresh);

function onHash() {
  const p = parseHash();
  if (LEGACY[p.page]) { p.tab = LEGACY[p.page]; p.page = "agents"; }
  const prev = { ...S };
  Object.keys(S).forEach((k) => { if (k !== "page") S[k] = p[k] ?? (["sys", "h", "mode"].includes(k) ? prev[k] : null); });
  S.page = PAGES[p.page] ? p.page : "overview";
  S.mode = "replay";
  if (!META.systems.find((s) => s.id === S.sys)) S.sys = "thunderbird";
  defaults();
  if (location.hash !== hashOf(S)) history.replaceState(null, "", hashOf(S));
  refresh();
}

(async function main() {
  try {
    setMeta(await api("meta"));
    await Promise.all(META.systems.filter((s) => !s.rootcause_only).map((s) => loadModels(s.id).catch(() => null)));
  } catch (e) { $("#page").innerHTML = `<div class="err">Could not load the dashboard data: ${esc(e.message)}</div>`; return; }
  window.addEventListener("hashchange", onHash);
  onHash();
  initAdvisor();
})();
