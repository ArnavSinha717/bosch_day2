"""Browser smoke test of the Correlation tab (plan section 11, "dashboard"): the investigation report and trace render.

Opens the Correlation tab at two BGL moments taken from reports/demo_cases.json (just after the first demo incident,
and one hour after the onset of the latest one, where the investigation looks back), and checks the root-cause card,
the four component bars, the raw first line, the evidence lists, the limitations and the step-by-step trace. Fails
on JavaScript errors or failed API calls. Needs a running server and Playwright:

    python scripts/correlation_tab_smoke.py [http://127.0.0.1:8802] [screenshot folder]
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8802"
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else None
FIVE_MIN = 300
EXPECTED_TEXT = ("Root cause", "confidence", "Precedence", "Cross-node", "Transformer", "Support", "First appearance",
                 "Supporting evidence", "Contradicting evidence", "Limitations", "How the investigation went")


def demo_moments() -> dict[str, int]:
    """Replay times on a 5-minute boundary, from the BGL demo cases."""
    cases = json.loads((REPO / "reports" / "demo_cases.json").read_text(encoding="utf-8"))["bgl"]["cases"]
    incidents = [c["incident"] for c in cases if c.get("incident")]
    first_end = incidents[0]["end"]
    latest_onset = max(i["onset"] for i in incidents)
    return {"after_first_incident": -(-first_end // FIVE_MIN) * FIVE_MIN,
            "lookback_case": (latest_onset + 3600) // FIVE_MIN * FIVE_MIN}


def check_moment(browser, errors: list[str], name: str, t: int) -> None:
    page = browser.new_page(viewport={"width": 1440, "height": 1800})
    page.on("pageerror", lambda e: errors.append(f"js: {e}"))
    page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
    page.on("response", lambda r: errors.append(f"http {r.status}: {r.url}")
            if "/api/" in r.url and r.status >= 400 else None)
    page.goto(f"{URL}/#/agents?sys=bgl&t={t}&tab=correlation&h=120", wait_until="networkidle")
    page.wait_for_selector("#invPanel", timeout=60000)
    page.wait_for_function("!document.querySelector('#invPanel .inv-raw .muted')", timeout=30000)
    text = page.inner_text("#invPanel")
    missing = [needle for needle in EXPECTED_TEXT if needle not in text]
    assert not missing, f"{name}: missing {missing}"
    assert len(page.query_selector_all("#invPanel .inv-bar")) == 4, f"{name}: expected four component bars"
    assert page.query_selector("#invPanel .callout .rawline"), f"{name}: first raw line not shown"
    trace_rows = page.query_selector_all("#invPanel .inv-trace tbody tr")
    assert len(trace_rows) >= 4, f"{name}: trace has {len(trace_rows)} rows"
    assert page.query_selector("#corrChart"), f"{name}: incident view missing"
    print(f"{name} (t={t}): {len(trace_rows)} trace rows")
    print("  " + text[:400].replace("\n", "\n  "))
    if SHOTS:
        page.screenshot(path=str(SHOTS / f"correlation_{name}.png"), full_page=True)
    page.click('.stage[data-id="prediction"]')       # the panel belongs to the Correlation tab only
    page.wait_for_timeout(1500)
    assert not page.query_selector("#invPanel"), f"{name}: panel leaked into the Prediction tab"
    page.close()


def main() -> int:
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for name, t in demo_moments().items():
            check_moment(browser, errors, name, t)
        browser.close()
    print("errors:", errors or "none")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
