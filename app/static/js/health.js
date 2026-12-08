// Service health next to the risk (Prediction tab): each service's error-like lines in the last hour against its
// usual hourly rate, from /api/service_health at the replay time. Reads only that route; draws into the element.
import { api, esc, f2, fmtN, info } from "./core.js";

const STATUS_CHIP = { critical: "bad", warning: "warn", good: "teal", quiet: "" };

export async function drawServiceHealth(el, params) {
  if (!el) return;
  try {
    const health = await api("service_health", { system: params.system, asof: params.asof }, "pr-health");
    const counts = health.counts || {};
    const rows = health.services.map(serviceRow).join("");
    el.innerHTML = `<h3 style="margin-top:16px">Service health (last hour) ${info(health.rule || "")}</h3>
      <p class="muted" style="font-size:13px;margin:0 0 6px">${fmtN(counts.critical || 0)} critical ·
        ${fmtN(counts.warning || 0)} warning · ${fmtN(health.total)} services</p>
      <table class="t"><tbody>${rows}</tbody></table>`;
  } catch (error) {
    el.innerHTML = `<p class="err">${esc(error.message)}</p>`;
  }
}

function serviceRow(row) {
  const chip = `<span class="chip ${STATUS_CHIP[row.status] ?? ""}">${esc(row.status)}</span>`;
  return `<tr><td>${esc(row.service)}</td><td>${chip}</td>
    <td class="num">${fmtN(row.last_hour)} <span class="muted">vs ${f2(row.usual_per_hour, 1)}/h</span></td>
    <td class="num">${f2(row.ratio, 1)}×</td></tr>`;
}
