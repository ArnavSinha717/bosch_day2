"""Write playbook/playbook.yaml: one generated entry per category of lp2.playbook.ACTIONS, the four team entries and
the fallback entry `investigate-unknown`.

    python scripts/make_playbook.py            # refuses to overwrite an existing playbook
    python scripts/make_playbook.py --force    # regenerate (drops any manual review edits)

Reads lp2.playbook.ACTIONS (action text and checks per category) and lp2.semantic.CATEGORIES (example messages
for the patterns). Every entry is written with `reviewed: false` for a person on the team to check. The rules
that fill the fields, so a reviewer knows what to look at:
- origin: `generated` (from ACTIONS), `team` (the team table below) or `fallback`.
- actions: the sentences of the ACTIONS text, in order (team entries: the actions from the team table).
- needs_approval: true when the action drains, restarts, isolates, fails over or reroutes, and also for the other
  state-changing verbs in APPROVAL (reset, remount, roll back, restore, stop writes, lock, free, swap, clear).
- tier: `scheduled` for every action that needs approval and for steps that wait for a maintenance window,
  `investigate` for check / inspect / find / review / compare / watch / diagnose steps, `immediate` for the
  remaining low-risk do-now steps. An action that needs approval is never `immediate`.
- effort (generated entries): high when a step fails over, restores, replaces or swaps hardware, or waits for a
  maintenance window; medium when a step needs approval; low otherwise. Team entries keep the team's effort.
- recovery_estimate: text only, no number (numbers must come from data; the card shows the measured recovery
  time when there is one and this text, marked unmeasured, when there is not).
After editing the patterns, run scripts/embed_playbook.py to refresh playbook/playbook_emb.npz.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.recommend.match import CATEGORY_COMPONENT, FALLBACK_ID, PLAYBOOK_YAML  # noqa: E402
from lp2.playbook import ACTIONS, SHORT_CAT  # noqa: E402
from lp2.semantic import CATEGORIES  # noqa: E402

APPROVAL = re.compile(r"\b(drain|restart|isolate|reroute|fail(?:\s+\w+)?\s+over|failover|reset|remount|roll back|"
                      r"rollback|restore|stop writes|lock|free|swap|clear)\b", re.I)
INVESTIGATE = re.compile(r"\b(check|inspect|find|look|review|compare|watch|verify|diagnos\w*|test|read)\b", re.I)
MAINTENANCE_WINDOW = re.compile(r"\b(schedule|maintenance|ticket|replace)\b", re.I)
HIGH_EFFORT = re.compile(r"\b(fail(?:\s+\w+)?\s+over|failover|restore|replace|swap)\b", re.I)

TIERS = {"immediate": "low risk, do now; never an action that needs approval",
         "investigate": "diagnose first",
         "scheduled": "planned change: waits for an operator's approval or a maintenance window"}

# The four entries from the team (pattern, component, actions, effort), with the category they belong to.
TEAM = [
    {"id": "memory-ecc-rising", "pattern": "Memory or ECC errors are rising on a compute node.",
     "category": "memory_error", "component": "Compute node", "effort": "medium",
     "actions": ["Drain the node", "Run memory diagnostics on the node", "Reschedule its jobs on healthy nodes"]},
    {"id": "io-filesystem-repeated", "pattern": "Repeated I/O or filesystem errors on an I/O node.",
     "category": "storage_io", "component": "I/O node", "effort": "high",
     "actions": ["Check the storage target and its server", "Fail over to the standby storage path",
                 "Clear the backed-up I/O queue"]},
    {"id": "node-timeouts-network-retries", "pattern": "Node timeouts or network retries keep coming back.",
     "category": "timeout", "component": "Network", "effort": "low",
     "actions": ["Restart the affected link", "Reroute traffic around the link"]},
    {"id": "kernel-cpu-errors", "pattern": "Kernel or CPU errors on a compute node.",
     "category": "kernel_system", "component": "Compute node", "effort": "medium",
     "actions": ["Isolate the node", "Restart the affected service"]},
]

FALLBACK = {
    "id": FALLBACK_ID,
    "pattern": "No playbook entry matches this issue closely; diagnose it before acting.",
    "category": "unknown", "component": "Any", "effort": "low",
    "checks": ["top message types in the window", "nodes affected", "recent changes"],
    "actions": ["Read the top log lines of the window and name the component that writes them",
                "Check whether the same message type is rising on other nodes or only on one",
                "Compare with the hour before the rise: new message types, new nodes, recent changes"],
}


def sentences(text: str) -> list[str]:
    """Split an ACTIONS text into its sentences, without the final full stops."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [part.strip().rstrip(".") for part in parts if part.strip()]


def action(text: str) -> dict:
    """One playbook action with its tier and approval flag, from the rules in the module docstring."""
    needs_approval = bool(APPROVAL.search(text))
    if needs_approval or MAINTENANCE_WINDOW.search(text):
        tier = "scheduled"
    elif INVESTIGATE.search(text):
        tier = "investigate"
    else:
        tier = "immediate"
    return {"text": text, "tier": tier, "needs_approval": needs_approval}


def waits_for_window(step: dict) -> bool:
    """True for a step scheduled because it waits for a maintenance window, not because it needs approval."""
    return step["tier"] == "scheduled" and not step["needs_approval"]


def generated_effort(steps: list[dict]) -> str:
    """Effort of a generated entry: high, medium or low (rules in the module docstring)."""
    if any(HIGH_EFFORT.search(step["text"]) or waits_for_window(step) for step in steps):
        return "high"
    if any(step["needs_approval"] for step in steps):
        return "medium"
    return "low"


def recovery_text(steps: list[dict]) -> str:
    """Unmeasured recovery estimate: what the recovery time depends on, with no number in it."""
    if any(waits_for_window(step) for step in steps):
        return "Unmeasured: the last step waits for a maintenance window."
    if any(step["needs_approval"] for step in steps):
        return "Unmeasured: depends on how soon an operator approves the first change."
    return "Unmeasured: diagnostic steps only; recovery depends on what they find."


def entry(entry_id: str, origin: str, pattern: str, category: str, component: str, effort: str | None,
          checks: list[str], texts: list[str]) -> dict:
    """One playbook entry; effort None means it is derived from the actions (generated entries)."""
    steps = [action(text) for text in texts]
    return {"id": entry_id, "origin": origin, "pattern": pattern, "category": category, "component": component,
            "effort": effort or generated_effort(steps), "checks": list(checks),
            "recovery_estimate": recovery_text(steps), "reviewed": False, "actions": steps}


def generated_pattern(category: str, examples: list[str]) -> str:
    """Pattern sentence of a generated entry: the category's short name and its example messages."""
    quoted = [f"'{example}'" for example in examples]
    listed = ", ".join(quoted[:-1]) + (f" or {quoted[-1]}" if quoted else "")
    return f"{SHORT_CAT.get(category, category)} reported, for example {listed}."


def build() -> dict:
    """The whole playbook document: generated entries, team entries, then the fallback entry."""
    examples = {name: messages for name, _, messages in CATEGORIES}
    out = []
    for category, (text, checks) in ACTIONS.items():
        pattern = generated_pattern(category, examples.get(category, []))
        out.append(entry(category.replace("_", "-"), "generated", pattern, category,
                         CATEGORY_COMPONENT.get(category, "Any"), None, checks, sentences(text)))
    for team in TEAM:
        out.append(entry(team["id"], "team", team["pattern"], team["category"], team["component"], team["effort"],
                         ACTIONS[team["category"]][1], team["actions"]))
    out.append(entry(FALLBACK["id"], "fallback", FALLBACK["pattern"], FALLBACK["category"], FALLBACK["component"],
                     FALLBACK["effort"], FALLBACK["checks"], FALLBACK["actions"]))
    return {"version": 1,
            "generated_by": "scripts/make_playbook.py from lp2.playbook.ACTIONS, the team table and a fallback entry",
            "tiers": TIERS, "entries": out}


def main() -> int:
    if PLAYBOOK_YAML.exists() and "--force" not in sys.argv:
        print(f"{PLAYBOOK_YAML} exists (it may hold review edits); pass --force to regenerate")
        return 1
    PLAYBOOK_YAML.parent.mkdir(parents=True, exist_ok=True)
    head = ("# LogPulse playbook. Generated by scripts/make_playbook.py; a person on the team reviews each entry and\n"
            "# sets reviewed: true. After changing a pattern, run scripts/embed_playbook.py.\n")
    document = build()
    PLAYBOOK_YAML.write_text(head + yaml.safe_dump(document, sort_keys=False, width=110, allow_unicode=True),
                             encoding="utf-8")
    print(f"wrote {PLAYBOOK_YAML} ({len(document['entries'])} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
