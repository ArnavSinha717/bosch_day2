// Advisor: a chat panel reachable from every page (the sidebar's Advisor button). A question goes to
// /api/advisor/ask with the current replay moment; the server keeps no conversation state. Each answer shows its
// citations as links (to the dashboard place, raw line or passage that backs them), the checker's verdict, the
// confidence of its weakest source, the actions it copied from a card, its limits and the graph's trace.
import { $, $$, S, api, card, esc, fmtShort, go, region } from "./core.js";

const MAX_QUESTION_CHARS = 300; // the route rejects longer questions
const ADVISOR_SYSTEMS = ["bgl"]; // the Advisor's passages are built for BGL only
const FOLLOW_UPS_SHOWN = 3; // follow-up chips under an answer; the full list is at the top of the panel
const state = { open: false, contextKey: null, busy: false };

const contextParams = () => {
  const marked = region();
  return { system: S.sys, horizon: S.h, asof: marked ? marked.end : S.t, start: marked ? marked.start : null };
};

export function initAdvisor() {
  const button = $("#advisorBtn");
  if (!button) return;
  button.onclick = () => toggle(!state.open);
  window.addEventListener("hashchange", () => { if (state.open) refreshContext(); });
  document.addEventListener("click", onAskWhy);
}

// An "Ask why" button for another page: asks `question` about the item `focus` (an evidence ID, or "t:<epoch>" for
// the anomaly covering that time). Empty for a dataset the Advisor does not cover.
export function askWhy(question, focus, label = "Ask why") {
  if (!ADVISOR_SYSTEMS.includes(S.sys)) return "";
  return `<button class="ask-why" type="button" data-ask="${esc(question)}" data-focus="${esc(focus)}"
    data-tip="Ask the Advisor: ${esc(question)}">${esc(label)}</button>`;
}

// Any element with data-ask="question" (and data-focus="ID") opens the panel and asks about that item.
function onAskWhy(event) {
  const trigger = event.target.closest?.("[data-ask]");
  if (!trigger) return;
  event.preventDefault();
  toggle(true);
  ask(trigger.dataset.ask, trigger.dataset.focus || null);
}

function toggle(open) {
  state.open = open;
  const panel = $("#advisor");
  panel.hidden = !open;
  $("#advisorBtn").setAttribute("aria-expanded", String(open));
  if (open) { drawShell(); refreshContext(); $("#advQ")?.focus(); }
}

function drawShell() {
  const panel = $("#advisor");
  if (panel.dataset.drawn) return;
  panel.dataset.drawn = "1";
  panel.innerHTML = `
    <div class="adv-head">
      <div><h2>Advisor</h2><p class="muted" id="advWhen"></p></div>
      <button class="x" id="advClose" aria-label="Close the Advisor">×</button>
    </div>
    <div class="adv-chips" id="advChips" aria-label="Suggested questions"></div>
    <div class="adv-log" id="advLog" aria-live="polite"></div>
    <form class="adv-form" id="advForm">
      <input id="advQ" type="text" maxlength="${MAX_QUESTION_CHARS}" aria-label="Question"
        placeholder="Ask about this moment, e.g. What's with your logs?">
      <button class="btn primary" type="submit">Ask</button>
    </form>
    <p class="adv-note muted">Answers come only from what the agents produced before the replay time.
      LogPulse never executes actions.</p>`;
  $("#advClose").onclick = () => toggle(false);
  $("#advForm").onsubmit = (event) => {
    event.preventDefault();
    const question = $("#advQ").value.trim();
    if (question) { $("#advQ").value = ""; ask(question, null); }
  };
}

async function refreshContext() {
  const params = contextParams();
  const key = JSON.stringify(params);
  if (key === state.contextKey) return;
  state.contextKey = key;
  $("#advWhen").textContent = `At ${fmtShort(params.asof)} UTC · ${params.system.toUpperCase()}`;
  if (!ADVISOR_SYSTEMS.includes(params.system)) {
    $("#advChips").innerHTML = `<p class="muted">The Advisor covers BGL. Switch the dataset to BGL to ask.</p>`;
    return;
  }
  $("#advChips").innerHTML = `<span class="muted">Reading the case file…</span>`;
  try {
    const out = await api("advisor/suggest", params, "adv-suggest");
    drawChips($("#advChips"), out.suggestions);
  } catch (error) {
    $("#advChips").innerHTML = `<p class="err">${esc(error.message)}</p>`;
  }
}

function drawChips(el, suggestions) {
  el.innerHTML = suggestions.map((s) => questionChip(s, "chip teal adv-chip")).join("");
  wireQuestionChips(el);
}

const questionChip = (suggestion, classes) =>
  `<button class="${classes}" data-q="${esc(suggestion.question)}" data-focus="${esc(suggestion.focus || "")}">` +
  `${esc(suggestion.question)}</button>`;

function wireQuestionChips(el) {
  $$(".adv-chip", el).forEach((chip) => (chip.onclick = () => ask(chip.dataset.q, chip.dataset.focus || null)));
}

async function ask(question, focus) {
  if (state.busy) return;
  const params = contextParams();
  if (!ADVISOR_SYSTEMS.includes(params.system)) return;
  state.busy = true;
  const log = $("#advLog");
  const asked = `<div class="adv-q">${esc(question)}</div><div class="adv-a pending">Checking the evidence…</div>`;
  log.insertAdjacentHTML("beforeend", asked);
  log.scrollTop = log.scrollHeight;
  const pending = $$(".adv-a.pending", log).pop();
  try {
    const answer = await api("advisor/ask", { ...params, question: question.slice(0, MAX_QUESTION_CHARS), focus });
    pending.classList.remove("pending");
    pending.innerHTML = answerHtml(answer);
    wireAnswer(pending, answer);
  } catch (error) {
    pending.classList.remove("pending");
    pending.innerHTML = `<p class="err">${esc(error.message)}</p>`;
  } finally {
    state.busy = false;
    log.scrollTop = log.scrollHeight;
  }
}

// ------------------------------------------------------------------ one answer
function answerHtml(answer) {
  const sentences = answer.sentences.map((s) => `${linkLineRefs(esc(s.text), answer)} ${s.cite.map(citeChip).join("")}`);
  const followUps = answer.suggestions.slice(0, FOLLOW_UPS_SHOWN).map((s) => questionChip(s, "chip adv-chip"));
  const traceTitle = `How the Advisor worked (${answer.trace.length} steps, ${Math.round(answer.ms)} ms)`;
  return `
    <p class="adv-text">${sentences.join(" ")}</p>
    ${metaHtml(answer)}
    ${actionsHtml(answer.actions)}
    ${nextStepHtml(answer)}
    ${limitsHtml(answer.limits)}
    <details class="adv-more"><summary>${traceTitle}</summary>${traceHtml(answer.trace)}</details>
    <div class="adv-follow">${followUps.join("")}</div>`;
}

// The checker's verdict (its failures on hover), the weakest source's confidence, and who wrote the answer.
function metaHtml(answer) {
  const check = answer.checked;
  const checkTip = check.failures.join("; ") ||
    "Every cited ID exists and every number, node and time is in the evidence it cites.";
  const authorTip = "Who wrote this answer: the rules (templates) or a language model, always behind the checker";
  const author = `by ${esc(answer.decided_by)}${answer.precomputed ? " · precomputed" : ""}`;
  return `
    <div class="adv-meta">
      <span class="chip ${check.passed ? "teal" : "bad"}" data-tip="${esc(checkTip)}">${esc(check.summary)}</span>
      <span class="chip" data-tip="${esc(answer.confidence.text)}">confidence: ${esc(answer.confidence.level)}</span>
      <span class="chip" data-tip="${authorTip}">${author}</span>
      <span class="muted">at ${fmtShort(answer.asof)}</span>
    </div>`;
}

function nextStepHtml(answer) {
  const step = answer.next_step;
  if (!step) return "";
  const opens = step.open && answer.evidence[step.open] ? ` ${citeChip(step.open)}` : "";
  return `<p class="adv-next">Next: ${esc(step.text)}${opens}</p>`;
}

function limitsHtml(limits) {
  if (!limits.length) return "";
  const rows = limits.map((limit) => `<li>${esc(limit)}</li>`).join("");
  return `<details class="adv-more"><summary>Limits (${limits.length})</summary><ul>${rows}</ul></details>`;
}

const citeChip = (id) =>
  `<button class="cite" data-cite="${esc(id)}" aria-label="Open evidence ${esc(id)}">${esc(id)}</button>`;

// "L:4282423" written inside a sentence becomes a link to the raw line, like a citation.
const linkLineRefs = (html, answer) =>
  html.replace(/\bL:\d+\b/g, (ref) => (answer.evidence[ref] ? citeChip(ref) : ref));

function actionsHtml(actions) {
  if (!actions.length) return "";
  const rows = actions.map((action) => {
    const approval = action.needs_approval
      ? `<span class="chip warn">needs approval</span>`
      : `<span class="chip ">no approval needed</span>`;
    return `<li>${esc(action.text)} ${approval}</li>`;
  });
  return `<div class="adv-actions"><b>Actions from card ${esc(actions[0].card)}</b><ol>${rows.join("")}</ol></div>`;
}

function traceHtml(trace) {
  const rows = trace.map((step) => {
    const status = step.status !== "ok" ? ` <span class="chip bad">${esc(step.status)}</span>` : "";
    return `<tr><td class="mono">${esc(step.step)}</td><td class="mono">${esc(step.tool || "")}</td>` +
      `<td>${esc(step.result)}${status}</td><td class="num">${Math.round(step.ms)} ms</td></tr>`;
  });
  const head = `<tr><th>Step</th><th>Tool</th><th>Result</th><th class="num">Time</th></tr>`;
  return `<table class="t adv-trace"><thead>${head}</thead><tbody>${rows.join("")}</tbody></table>`;
}

function wireAnswer(el, answer) {
  $$(".cite", el).forEach((button) => {
    button.onclick = (event) => openEvidence(answer.evidence[button.dataset.cite], event);
  });
  wireQuestionChips(el);
}

// ------------------------------------------------------------------ citations
// A citation opens the dashboard place that shows the item, else a card with the raw line or the passage.
async function openEvidence(item, event) {
  if (!item) return;
  const link = item.link || {};
  if (link.page) {
    go({ page: link.page, tab: link.tab ?? S.tab, g: link.g ?? null, m: link.m ?? S.m,
         from: link.from ?? S.from, to: link.to ?? S.to });
    return;
  }
  const where = [event.clientX, event.clientY];
  if (link.line != null) {
    card(...where, await rawLineHtml(item, link.line));
    return;
  }
  const title = `<div class="pt"><b>${esc(item.id)}</b> · ${esc(item.title)}</div>`;
  card(...where, `${title}<p style="font-size:13.5px;line-height:1.5">${esc(item.text)}</p>`);
}

async function rawLineHtml(item, lineNo) {
  const line = await api("line", { system: S.sys, line_no: lineNo }).catch(() => null);
  const body = line?.text
    ? `<div class="rawline">${esc(line.text)}</div>`
    : `<p class="muted">${esc(line?.unavailable || "This line's text is not indexed.")}</p>`;
  return `<div class="pt"><b>${esc(item.title)}</b></div><p class="muted" style="font-size:13px">${esc(item.text)}</p>${body}`;
}
