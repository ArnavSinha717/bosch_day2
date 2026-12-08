"""Browser smoke test of the Day 2 dashboard: walks the demo route, saves screenshots, and fails on any JavaScript
error, failed API call or missing element.

    ../.venv/Scripts/python.exe scripts/ui_smoke.py [--url http://127.0.0.1:8802] [--out ../data/day2/ui_shots]

Needs a running server (uvicorn app.server:app --port 8802) and Google Chrome (driven by Playwright).
Route: Overview plot -> switch anomaly model -> click an anomaly (agent menu) -> mark a region by dragging ->
open each agent tab (correlation graph and timeline, prediction, recommendation) -> run one agent alone ->
replay forward -> BGL -> every Evaluation tab -> Advisor (a suggested question, an out-of-scope question, a
citation that opens its tab).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8802")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "day2" / "ui_shots"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    errors: list[str] = []
    steps: list[str] = []

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page(viewport={"width": 1600, "height": 1000})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        pg.on("response", lambda r: errors.append(f"HTTP {r.status} {r.url}") if "/api/" in r.url and r.status >= 400 else None)

        def settle(ms=900):
            pg.wait_for_load_state("networkidle")
            pg.wait_for_timeout(ms)

        def shot(name, full=False):
            settle()
            pg.screenshot(path=str(out / f"{name}.png"), full_page=full)
            steps.append(name)

        def need(sel, what):
            if pg.locator(sel).count() == 0:
                errors.append(f"missing: {what} ({sel})")

        def points():
            return pg.evaluate("""() => { const c = echarts.getInstanceByDom(document.getElementById('hmChart'));
                const d = c.getOption().series[2].data; return d.map(x => c.convertToPixel({xAxisIndex: 0, yAxisIndex: 0}, x.value)); }""")

        pg.goto(a.url)
        settle(2500)
        need("#hmChart canvas", "overview plot")
        need("#modelSel", "anomaly model dropdown")
        shot("01_overview")

        for m in ("groups", "forecast", "D6_knn_stat_sem_normal_only", "D0_error_ratio"):
            pg.select_option("#modelSel", m)
            settle(1500)
            if m == "groups":
                shot("02_overview_model_groups")
        box = pg.locator("#hmChart").bounding_box()
        pts = points()
        if pts:
            x, y = pts[0]
            pg.mouse.click(box["x"] + x, box["y"] + y)
            pg.wait_for_timeout(600)
            need(".pop .agent-opt", "agent menu after clicking an anomaly")
            shot("03_anomaly_agent_menu")
            pg.keyboard.press("Escape")
        else:
            errors.append("no anomaly points on the default view")

        y = box["y"] + box["height"] * 0.55
        pg.mouse.move(box["x"] + box["width"] * 0.30, y)
        pg.mouse.down()
        pg.mouse.move(box["x"] + box["width"] * 0.46, y, steps=14)
        pg.mouse.up()
        pg.wait_for_timeout(700)
        need(".pop .agent-opt", "agent menu after marking a region")
        shot("04_region_agent_menu")

        pg.locator(".pop a.agent-opt").first.click()
        settle(3500)
        need(".stage[aria-selected=true]", "agent tabs")
        need(".region-chip", "region chip")
        need("#corrChart canvas", "evidence graph")
        shot("05_agent_correlation_graph", full=True)
        pg.locator(".seg [data-v=lanes]").click()
        settle(1500)
        shot("06_agent_correlation_timeline")
        pg.locator(".seg [data-v=graph]").click()
        pg.locator(".stage[data-id=prediction]").click()
        settle(2500)
        need("#prChart canvas", "risk chart")
        need(".tierblock", "risk tier")
        shot("07_agent_prediction", full=True)
        pg.locator(".stage[data-id=recommendation]").click()
        settle(1200)
        need(".act-card", "recommended actions")
        shot("08_agent_recommendation", full=True)
        pg.locator("#agAlone").click()
        settle(2000)
        if "ran alone" not in pg.locator("#agBody").inner_text():
            errors.append("Run alone did not rerun the agent")
        shot("09_agent_ran_alone")

        pg.goto(a.url + "/#/overview")
        settle(2000)
        pg.locator("#fwdBtn").click()
        pg.locator("#fwdBtn").click()
        settle(1500)
        shot("10_overview_stepped")

        pg.select_option("#sysSel", "bgl")
        settle(2500)
        shot("11_overview_bgl")
        pg.goto(a.url + "/#/agents?sys=bgl")
        settle(4000)
        shot("12_agents_bgl", full=True)

        pg.goto(a.url + "/#/evaluation")
        settle(1500)
        for t in ("prediction", "detection", "correlation", "transfer", "rootcause"):
            pg.locator(f".tabs [data-t={t}]").click()
            settle(1000)
            shot(f"13_eval_{t}")

        # Advisor: open the panel at the bookmarked BGL moment, ask a suggested question and a typed one, and
        # follow one citation to its tab.
        pg.goto(a.url + "/#/agents?sys=bgl&t=1132912500&tab=correlation")
        settle(3500)
        pg.locator("#advisorBtn").click()
        settle(1500)
        need("#advChips .adv-chip", "Advisor suggestion chips")
        pg.locator("#advChips .adv-chip").first.click()
        settle(2500)
        need("#advLog .cite", "Advisor citations")
        if "claims backed" not in pg.locator("#advLog").inner_text():
            errors.append("Advisor answer has no 'checked' line")
        shot("14_advisor_summary")
        pg.locator("#advQ").fill("Why is CPU high?")
        pg.locator("#advQ").press("Enter")
        settle(2000)
        if "never" not in pg.locator("#advLog").inner_text():
            errors.append("Advisor out-of-scope answer missing")
        shot("15_advisor_out_of_scope")
        pg.locator("#advLog .cite[data-cite=R120]").first.click()
        settle(2000)
        if "tab=prediction" not in pg.url:
            errors.append("Advisor citation R120 did not open the Prediction tab")
        shot("16_advisor_citation_opened")
        b.close()

    print(f"{len(steps)} screens -> {out}")
    if errors:
        print("FAILED:")
        for e in errors:
            print("  " + e)
        return 1
    print("OK: no JavaScript errors, failed API calls or missing elements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
