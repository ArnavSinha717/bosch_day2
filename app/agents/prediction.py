"""Prediction Agent: scores the risk of a new incident at every horizon with the fold-consistent LightGBM models,
names the risk patterns (error spike, resource saturation, rising timeouts, ...), measures confidence from past
forecasts and links the risk to incidents the Correlation Agent found."""
from __future__ import annotations

from app import store
from app.agents.base import Ctx, Run

NAME = "Prediction Agent"
ROLE = ("Predicts a new incident within each horizon, scores it High / Medium / Low with calibrated "
        "probabilities, names the risk patterns and explains the score with Shapley contributions and log evidence")
TOOLS = ["risk_brief", "risk_at", "risk_series"]


def run(ctx: Ctx, upstream: dict | None = None) -> dict:
    R = Run("prediction")
    B = R.call("risk_brief", store.risk_brief, ctx.system, ctx.asof,
               summary=lambda x: ", ".join(f"{h['horizon_min']}m {h.get('tier', 'n/a')}" for h in x["horizons"]))
    # with a marked region, forecasts up to one horizon before it are the ones that could have warned about it
    plo = ctx.start - ctx.horizon * 60 if ctx.start is not None else ctx.lo
    S = R.call("risk_series", store.risk_series, ctx.system, ctx.horizon, plo, ctx.asof, ctx.asof,
               summary=lambda x: f"{len(x['e'])} forecasts, {len(x['alarm_episodes'])} alarm episode(s)")
    focus, why_focus = ctx.asof, "at the cursor"
    if ctx.start is not None and S and S["e"]:
        k = max(range(len(S["prob"])), key=lambda i: S["prob"][i])
        focus, why_focus = S["e"][k], "at the highest forecast in the region and the horizon before it"
    r = R.call("risk_at", store.risk_at, ctx.system, ctx.horizon, focus,
               summary=lambda x: f"{x['tier']} p={x['probability']:.3f}" if x["available"] else "unavailable")
    if r is not None and not r["available"] and r.get("previous_sample"):
        prev = r["previous_sample"]
        r = R.call("risk_at", store.risk_at, ctx.system, ctx.horizon, prev,
                   summary=lambda x: f"last sample: {x['tier']} p={x['probability']:.3f}" if x["available"] else "unavailable")
    if r is None or not r["available"]:
        reason = (r or {}).get("reason", "no forecast")
        return R.result(NAME, ROLE, ctx, f"No forecast at this moment ({reason})", [],
                        {"available": False, "reason": reason, "horizons": (B or {}).get("horizons", []),
                         "window": [plo, ctx.asof]}, [], status="empty")
    pats = r["patterns"]
    pos = [d for d in r["shap"]["drivers"] if d["contribution"] > 0][:5]
    # link to the Correlation Agent's incidents: same category in the drivers/evidence and in an active incident
    linked = []
    corr = (upstream or {}).get("correlation") or {}
    risk_cats = {d["category"] for d in pos if d["category"]} | {e["category"] for e in r["evidence"]}
    for inc in corr.get("output", {}).get("incidents", []):
        shared = risk_cats & set(inc["categories"])
        if shared:
            linked.append({"key": inc["key"], "name": inc["name"], "shared": sorted(shared)})
    eps = (S or {}).get("alarm_episodes", [])
    tti = (B or {}).get("time_to_incident")
    findings = [f"{r['tier']} risk ({r['probability']:.2f}) of a new incident within {store._dur(ctx.horizon)}; "
                f"confidence {r['confidence']['level'].lower()}: {r['confidence'].get('text', '')}"]
    if pats:
        findings.append("Risk patterns: " + ", ".join(f"{p['name']} ({p['top']})" for p in pats))
    if tti and tti.get("within_min") and tti["within_min"] != ctx.horizon:
        findings.append(f"Across horizons: {tti['text']}")
    if linked:
        findings.append("Consistent with active incident(s): " + ", ".join(f"{x['name']} ({x['key']})" for x in linked[:2]))
    if eps:
        findings.append(f"{len(eps)} alarm episode(s) in this window, latest from {store._fmt(eps[-1]['start'])[11:]}")
    ons = (S or {}).get("onsets", [])
    if ons:
        w = sum(1 for o in ons if o["warned"])
        findings.append(f"{len(ons)} benchmark incident onset(s) in this window, {w} warned before onset")
    headline = (f"{'Peak: ' if ctx.start is not None else ''}{r['tier']} risk ({r['probability']:.2f}) of a new incident within {store._dur(ctx.horizon)}"
                + (f": {', '.join(p['name'].lower() for p in pats[:2])}" if pats else ""))
    evidence = [{"kind": "forecast", "id": r["at"], "label": f"forecast at {store._fmt(r['at'])[11:]}",
                 "link": {"page": "prediction", "sel": r["at"]}}]
    evidence += [{"kind": "driver", "id": d["feature"], "label": f"{d['short']}: {d['value_text']} (+{d['contribution']:.3f})",
                  "link": {"page": "prediction", "sel": r["at"]}} for d in pos[:3]]
    evidence += [{"kind": "template", "id": e["tpl"], "label": f"{e['template'][:60]} ({e['ratio']}x usual)",
                  "link": {"page": "prediction", "sel": r["at"]}} for e in r["evidence"][:3]]
    output = {"available": True, "at": r["at"], "focus": why_focus, "window": [plo, ctx.asof], "onsets": (S or {}).get("onsets", []), "tier": r["tier"], "probability": r["probability"], "alarm": r["alarm"],
              "horizon": ctx.horizon, "confidence": r["confidence"], "patterns": pats, "time_to_incident": tti,
              "horizons": (B or {}).get("horizons", []), "drivers": pos, "evidence": r["evidence"][:4],
              "alarm_episodes": eps, "linked_incidents": linked, "model": r["model"],
              "consistency": r["consistency"], "recommendations": r["recommendations"]}
    return R.result(NAME, ROLE, ctx, headline, findings, output, evidence)
