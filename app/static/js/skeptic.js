// Day 1 Skeptic on the Home plot: every detector region is coloured and labelled with its verdict, its popup lists
// the four checks with their reasons, and "Hide rejected" drops rejected regions from the plot. The verdicts come
// from the server (/api/anomalies, app/skeptic.py); forecast alarms and correlated groups carry none.
import { C, esc } from "./core.js";

export const VERDICT = {
  confirmed: { label: "confirmed", color: C.crit, area: "rgba(211,58,58,0.14)", border: "rgba(211,58,58,0.55)",
    tip: "All three checks passed (persistence, agreement, daily rhythm) and it is not routine noise." },
  downgraded: { label: "downgraded", color: C.amber, area: "rgba(201,138,0,0.12)", border: "rgba(201,138,0,0.55)",
    tip: "Two of the three checks passed: worth a look, less sure." },
  rejected: { label: "rejected", color: "#8C99A6", area: "rgba(140,153,166,0.10)", border: "rgba(140,153,166,0.45)",
    tip: "One check or none passed, or the region is one routine message type flooding the log." },
};
export const SKP = { hideRejected: false };

// the regions to draw: rejected ones dropped when the toggle is on
export const shown = (an) => (SKP.hideRejected && an.kind === "detector" ? an.regions.filter((r) => r.verdict !== "rejected") : an.regions);

// per-region styles for the shaded area and the peak point
export const skArea = (r) => (VERDICT[r.verdict] ? { itemStyle: { color: VERDICT[r.verdict].area, borderColor: VERDICT[r.verdict].border, borderWidth: 0.8 } } : {});
export const skItem = (r) => (VERDICT[r.verdict] ? { itemStyle: { color: VERDICT[r.verdict].color } } : {});

// the point label: the three strongest keep "Anomaly ×N" and add the verdict; every other region shows its verdict
export function skLabel(r, isTop, opt) {
  const v = VERDICT[r.verdict];
  if (!v) return opt;
  return isTop ? { ...opt, show: true, formatter: `${opt.formatter} · ${v.label}` }
    : { ...opt, show: true, formatter: v.label, color: v.color, fontWeight: 600, fontSize: 11.5 };
}

export const countsText = (an) => {
  const c = an.skeptic?.counts;
  return c ? ` · Skeptic: ${c.confirmed} confirmed, ${c.downgraded} downgraded, ${c.rejected} rejected` : "";
};

// the reasons, one line per check, for the anomaly popup
export function notesHtml(r) {
  if (!r.verdict) return "";
  const v = VERDICT[r.verdict];
  const li = (n) => {
    const i = n.indexOf(". ");
    const name = n.slice(0, i), rest = n.slice(i + 2);
    return `<li class="${rest.startsWith("Passed") ? "ok" : "no"}"><b>${esc(name)}</b> ${esc(rest)}</li>`;
  };
  return `<div class="sk"><div class="lbl">Skeptic verdict <span class="sk-v" style="background:${v.color}" data-tip="${esc(v.tip)}">${v.label}</span></div>
    <ul>${r.skeptic_notes.map(li).join("")}</ul></div>`;
}

// legend items and the toggle, placed in the Home legend
export const legendHtml = () => `<span class="li sk-leg" id="hmSkLeg">${Object.entries(VERDICT).map(([k, v]) =>
  `<span class="li" data-tip="${esc(v.tip)}"><span class="sw box" style="background:${v.area};border:1px solid ${v.border}"></span>${k}</span>`).join("")}
  <label data-tip="Drop the regions the Skeptic rejected from the plot."><input type="checkbox" id="hmRej" ${SKP.hideRejected ? "checked" : ""}> Hide rejected</label></span>`;
