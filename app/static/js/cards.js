// Recommendation cards: renders the Recommendation Agent's output.cards (already sorted by priority) as one
// fixed-format card per issue. Every card shows the same blocks in the same order; a missing value renders as "–",
// never as an error. Reads only the card objects; returns an HTML string for the Recommendation tab.
import { esc, f2, fmtDur, fmtN, info, link, tierBadge } from "./core.js";
import { askWhy } from "./advisor.js";

const LOCK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>';
const KNOWN_TIERS = new Set(["immediate", "investigate", "scheduled"]);

const number = (x) => (x == null || Number.isNaN(Number(x)) ? "–" : String(+Number(x).toFixed(2)));
const plural = (count, word) => `${word}${count === 1 ? "" : "s"}`;
const percent = (x) => `${f2(x * 100, 0)}%`;

function metric(label, tip, value, sub) {
  return `<div class="metric"><div class="k">${label}${tip ? ` ${info(tip)}` : ""}</div><div class="v">${value}</div><div class="s">${sub || ""}</div></div>`;
}

function head(card, index) {
  const priority = card.priority || {};
  const scale = (part) => `${part?.value ?? "–"}${part?.label ? ` (${part.label})` : ""}`;
  const formula = String(priority.formula || "risk x impact / effort").replace(/ x /g, " × ");
  const tip = `Priority = ${formula}: risk ${scale(priority.risk)} × impact ${scale(priority.impact)} / effort ${scale(priority.effort)} = ${number(priority.score)}. Higher goes first.`;
  return `<div class="rc-head">
      <span class="rc-rank">#${esc(priority.rank ?? index + 1)}</span>${tierBadge(esc(card.risk?.issue_priority || ""))}<b class="rc-title">${esc(card.title || "Untitled issue")}</b>
      ${card.component ? `<span class="chip">${esc(card.component)}</span>` : ""}
      <span class="rc-prio">Priority <b>${number(priority.score)}</b>${info(tip)}</span>
      ${askWhy("Why is this card recommended?", `C${index + 1}`)}
    </div>`;
}

function wording(say) {
  if (!say?.text && !say?.verb) {
    return `<div class="rc-say rc-none"><span class="rc-verb">–</span><span class="rc-say-text muted">No recommended wording</span></div>`;
  }
  const act = say.verb === "act";
  const verb = act ? "Act" : say.verb ? say.verb.charAt(0).toUpperCase() + say.verb.slice(1) : "Monitor and verify";
  // the text starts with the verb ("Act: ...", "Monitor and verify: ..."); the badge already says it
  const body = String(say.text || "").replace(/^\s*(act|monitor and verify)\s*:\s*/i, "");
  const rule = say.rule ? `<div class="rc-rule">Why "${esc(verb.toLowerCase())}": ${esc(say.rule)}</div>` : "";
  return `<div class="rc-say ${act ? "rc-act" : "rc-monitor"}"><span class="rc-verb">${esc(verb)}</span><div><span class="rc-say-text">${esc(body || say.text || "")}</span>${rule}</div></div>`;
}

function recoveryMetric(recovery) {
  if (!recovery.measured) {
    const note = String(recovery.text || "").replace(/^Not measured[^.]*\.\s*/i, "");
    return metric("Expected recovery", recovery.text || null, "Not measured", esc(note));
  }
  const tip = recovery.text ? `${recovery.text}. Measured on past runs before this moment; not a promise for this case.` : null;
  const approx = recovery.median_min >= 1 ? "~" : "";
  const runs = recovery.runs != null ? ` · ${fmtN(recovery.runs)} runs` : "";
  return metric("Expected recovery", tip, `${approx}${fmtDur(recovery.median_min)}`, `3 in 4 within ${fmtDur(recovery.p75_min)}${runs}`);
}

function confidenceMetric(confidence) {
  let sub = "";
  if (confidence.hit_rate != null) {
    const overall = confidence.base_rate != null ? ` (all: ${percent(confidence.base_rate)})` : "";
    sub = `${percent(confidence.hit_rate)} of past forecasts right${overall}`;
  } else if (confidence.kind === "observed") {
    sub = "errors are happening now";
  }
  return metric("Confidence", confidence.text || null, esc(confidence.level || "–"), sub);
}

function metrics(card, kind) {
  const predicted = card.predicted_incident || {}, risk = card.risk || {}, ttf = card.time_to_failure || {};
  const impact = card.impact || {};
  const impactTip = [impact.rule, impact.via ? `Inherited from incident ${impact.via}, which this category came before.` : ""].filter(Boolean).join(". ") || null;
  const scope = impact.scope ? `${fmtN(impact.scope)} ${esc(plural(impact.scope, kind))}` : "system-wide forecast";
  return `<div class="metrics rc-metrics">
      ${metric("Predicted incident", null, predicted.available ? `Within ${fmtDur(predicted.horizon_min)}` : "None", esc(predicted.text || ""))}
      ${metric("Risk", risk.source ? `Source: ${risk.source}` : null, esc(risk.level || "–"), risk.score != null ? `p = ${f2(risk.score)}` : "")}
      ${metric("Time to failure <span class=\"rc-est\">estimate</span>", ttf.basis || "An estimate from the forecast at each horizon, not a promise.",
        ttf.within_min != null ? `Within ${fmtDur(ttf.within_min)}` : "Not available", esc(ttf.text || ""))}
      ${metric("Impact", impactTip, esc(impact.level || "–"), scope)}
      ${recoveryMetric(card.expected_recovery || {})}
      ${confidenceMetric(card.confidence || {})}
    </div>`;
}

function actionItem(step, index) {
  const tier = String(step.tier || "");
  const tierChip = tier ? `<span class="rc-tier ${KNOWN_TIERS.has(tier) ? `rc-tier-${tier}` : ""}">${esc(tier)}</span>` : "";
  const approval = step.needs_approval
    ? `<span class="rc-appr rc-need">${LOCK_ICON}${esc(step.approval || "Needs approval")}</span>`
    : `<span class="rc-appr rc-free">✓ ${esc(step.approval || "No approval needed")}</span>`;
  return `<li><span class="rc-step">${esc(step.step ?? index + 1)}</span><span class="rc-act-text">${esc(step.text || "–")}</span>${tierChip}${approval}</li>`;
}

function actions(list, playbook) {
  const steps = (list || []).filter(Boolean);
  if (!steps.length) return `<div class="rc-sec"><div class="rc-h">Actions</div><p class="rc-note">No action in the matched playbook entry.</p></div>`;
  const checks = (playbook?.checks || []).filter(Boolean);
  const from = (playbook?.checks_from || []).join(" and ");
  const checkList = checks.length
    ? `<p class="rc-checks"><span class="rc-h-inline">Checks${from ? info(`From playbook entries ${from}`) : ""}</span> ${checks.map(esc).join(" · ")}</p>`
    : "";
  return `<div class="rc-sec"><div class="rc-h">Actions, in order</div><ol class="rc-actions">${steps.map(actionItem).join("")}</ol>${checkList}</div>`;
}

function firstWarning(warning) {
  const w = warning || {};
  if (!w.available) return `<div class="rc-sec"><div class="rc-h">First warning</div><p class="rc-note">${esc(w.text || "No forecast alarm before this moment")}</p></div>`;
  const tip = "The earliest forecast alarm whose horizon still covers this moment, and what the cards listed when it was raised. Measured the same way as the lead times in reports/demo_cases.json.";
  return `<div class="rc-sec"><div class="rc-h">First warning ${info(tip)}</div>
      <p class="rc-fw">${esc(w.text)}</p>
      ${w.issue_text ? `<p class="rc-note">${esc(w.issue_text)}</p>` : ""}
    </div>`;
}

function evidence(found) {
  const lines = (found?.lines || []).filter(Boolean), drivers = (found?.drivers || []).filter(Boolean);
  const list = (items) => (items.length ? `<ul class="rc-list">${items.map((item) => `<li>${esc(item.text || "–")}</li>`).join("")}</ul>` : "");
  const note = (text, empty) => (text ? `<p class="rc-note">${esc(text)}</p>` : empty ? `<p class="rc-note">${empty}</p>` : "");
  const driverTip = "Shapley contributions from the Prediction Agent's model: how much each feature pushed the risk score up.";
  return `<div class="rc-sec rc-ev">
      <div><div class="rc-h">Evidence: log lines</div>${list(lines)}${note(found?.lines_note, lines.length ? "" : "No log line above its usual rate.")}</div>
      <div><div class="rc-h">Evidence: model drivers ${info(driverTip)}</div>${list(drivers)}${note(found?.drivers_note, drivers.length ? "" : "No model driver.")}</div>
    </div>`;
}

function rootCause(cause) {
  const found = cause || {};
  const confidence = found.confidence || {};
  const confidenceTip = [confidence.method ? `Method: ${confidence.method}.` : "", confidence.text || ""].filter(Boolean).join(" ") || "Not measured";
  const confidenceText = found.identified ? `<span class="rc-rcconf">Confidence: <b>${esc(confidence.level || "Not measured")}</b>${info(confidenceTip)}</span>` : "";
  const incidentLink = found.identified && found.incident ? `<a class="rc-link" href="${link({ tab: "correlation", g: found.incident })}">See the incident</a>` : "";
  return `<div class="rc-sec"><div class="rc-h">Root-cause hypothesis</div>
      <div class="rc-rc">${esc(found.text || "None identified")}${confidenceText}${incidentLink}</div></div>`;
}

function matchParts(found) {
  if (found.step === "fallback") {
    const closest = found.closest;
    if (!closest) return ["matched: fallback"];
    const threshold = found.threshold != null ? ` ${f2(found.threshold)}` : "";
    return ["matched: fallback", closest.similarity != null
      ? `closest entry <span class="mono">${esc(closest.entry_id)}</span> (${f2(closest.similarity)}) was below the threshold${threshold}`
      : `closest entry <span class="mono">${esc(closest.entry_id)}</span> had no similarity to compare`];
  }
  if (!found.step) return [];
  const templateTip = found.template ? info(`Most similar log template: ${found.template}`) : "";
  let similarity = "no similarity score";
  if (found.similarity != null) {
    const role = found.threshold != null ? ` (threshold ${f2(found.threshold)})` : " (only breaks ties)";
    similarity = `similarity ${f2(found.similarity)}${role}${templateTip}`;
  }
  return [`matched on ${esc(found.step)}`, similarity];
}

function footer(playbook) {
  const entry = playbook || {}, found = entry.match || {};
  const origin = entry.origin === "team" ? " (team entry)" : "";
  const parts = [`Playbook entry <span class="mono">${esc(entry.id || "–")}</span>${origin}${entry.pattern ? info(entry.pattern) : ""}`];
  parts.push(...matchParts(found));
  if (found.note) parts.push(esc(found.note));
  if (entry.reviewed === false) parts.push('<span class="rc-unrev">not yet reviewed</span>');
  return `<div class="rc-foot">${parts.map((part) => `<span>${part}</span>`).join('<span aria-hidden="true">·</span>')}</div>`;
}

export function renderCards(cards, opts = {}) {
  const list = (cards || []).filter(Boolean);
  if (!list.length) return "";
  const kind = opts.kind || "node";
  const intro = "One fixed-format card per issue, sorted by priority (risk × impact / effort). Actions come only from the matched playbook entry. An operator approves and acts; LogPulse changes nothing.";
  return `<section class="panel"><div class="panel-head"><div><h2>Recommendation cards</h2><p class="sub">${intro}</p></div></div>
  ${list.map((card, index) => `<article class="rc-card">
    ${head(card, index)}
    ${wording(card.wording)}
    ${metrics(card, kind)}
    ${actions(card.actions, card.playbook)}
    ${firstWarning(card.first_warning)}
    ${evidence(card.evidence)}
    ${rootCause(card.root_cause)}
    ${footer(card.playbook)}
  </article>`).join("")}</section>`;
}
