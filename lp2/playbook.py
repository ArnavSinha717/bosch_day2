"""Recommended actions per universal category and plain-language names for model features.

Used by `serve.py` (risk explanations) and later by the Advisor. Every action is a suggestion for an operator,
tied to the category of the evidence that raised the risk; confidence comes from measured model precision,
never from this table.
"""
from __future__ import annotations

ACTIONS = {
    "memory_error": ("Check memory health on the nodes reporting corrected errors (ECC/DDR/parity counters). If the "
                     "rate keeps rising, drain the node and schedule a DIMM swap before errors become uncorrectable.",
                     ["corrected-error count per node over the last day", "same DIMM/rank repeating"]),
    "network_comm": ("Inspect the interconnect around the affected nodes: link/port error counters, recent link "
                     "retraining or bit sparing, and the switch or link card they share.",
                     ["link error counters", "nodes sharing a link card / switch"]),
    "timeout": ("Find what the timed-out requests wait on (storage, scheduler, network). Check the slowest dependency "
                "first and its queue depth.", ["which service times out", "queue depth / latency trend"]),
    "storage_io": ("Check the filesystem and storage targets the errors name (mount state, server health, disk "
                   "errors). Fail jobs over or remount read-only before data loss.",
                   ["mount table", "storage server logs", "disk SMART / SCSI errors"]),
    "resource_exhaustion": ("Free the exhausted resource (disk space, memory, file handles) on the named hosts and "
                            "find the consumer; raise the alert threshold earlier next time.",
                            ["df -h / free -m on the hosts", "top consumers"]),
    "hardware_fault": ("Check the hardware the messages point to (node card, power, fan, temperature). Drain affected "
                       "nodes and open a hardware ticket.", ["environmental sensors", "service actions in progress"]),
    "process_crash": ("Look at the crashing program: core files, exit signals, recent deployments. Roll back or pin "
                      "the version if crashes started after a change.", ["core files", "recent changes"]),
    "kernel_system": ("Inspect kernel-level errors on the affected nodes (interrupts, exceptions). Repeated kernel "
                      "faults on the same node point to hardware: drain and test it.",
                      ["per-node kernel error rate", "same node repeating"]),
    "job_scheduler": ("Check the batch scheduler and job launcher: failed launches, lost contact with nodes, queue "
                      "backlog. Requeue failed jobs on healthy nodes.", ["scheduler server state", "failed launches"]),
    "auth_security": ("Review authentication failures: misconfigured service accounts or brute force. Lock or fix the "
                      "account; check whether jobs fail to start because of it.", ["failing accounts", "source hosts"]),
    "data_corruption": ("Stop writes to the affected data, verify checksums, restore from replica or backup.",
                        ["checksum failures", "affected files/blocks"]),
    "retry_recovery": ("Retries are rising: find the operation being retried and its dependency before retries turn "
                       "into failures.", ["retry rate trend", "target of the retries"]),
    "service_lifecycle": ("Services are restarting: check why (crash loop, watchdog, deploy) and whether restarts "
                          "line up with the errors.", ["restart count", "restart reason"]),
    "dependency_service": ("A supporting service (DNS, NTP, mail, DHCP, syslog) misbehaves: check it directly; many "
                           "nodes failing at once often share it.", ["service health", "nodes affected"]),
    "config_state": ("Configuration or state changes were logged: compare with the last known good configuration.",
                     ["recent config changes"]),
    "info_other": ("No specific action: watch the trend.", []),
}

CAT_NAMES = {k: k.replace("_", " ") for k in ACTIONS}


def describe_feature(name: str, value: float) -> str:
    """Plain-language description of a model feature and its value."""
    import math
    def series(s):
        if s.startswith("cat_"):
            return f"{CAT_NAMES.get(s[4:], s[4:])} messages"
        return {"total": "all log lines", "sev1": "warning-like lines", "sev2": "error-like lines",
                "sev3": "fatal-like lines"}.get(s, s)
    if name.startswith("nlr_"):
        return f"nodes reporting {CAT_NAMES.get(name[4:], name[4:])} messages: {math.exp(value):.1f}x the usual number"
    if name.startswith("ngr_"):
        return f"nodes reporting {CAT_NAMES.get(name[4:], name[4:])} messages: last 15 min at {math.exp(value):.1f}x the 45 min before"
    if name.startswith("lr6_"):
        return f"{series(name[4:])}: last 6 h at {math.exp(value):.1f}x their usual rate"
    if name.startswith("lr_") and name not in ("lr_nodes", "lr_err_nodes"):
        return f"{series(name[3:])}: last hour at {math.exp(value):.1f}x their usual rate"
    if name.startswith("gr_"):
        return f"{series(name[3:])}: last 15 min at {math.exp(value):.1f}x the 45 min before"
    if name.startswith("sh_"):
        return f"{series(name[3:])}: {value:.0%} of the last hour's lines"
    fixed = {
        "lr_nodes": f"nodes logging: {math.exp(value):.1f}x usual",
        "lr_err_nodes": f"nodes reporting errors: {math.exp(value):.1f}x usual",
        "err_node_frac": f"{value:.0%} of active nodes report errors",
        "top_node_share": f"one node wrote {value:.0%} of the last hour's lines",
        "active_frac": f"logs in {value:.0%} of the last 12 five-minute bins",
        "novel_h1": f"{math.expm1(value):.0f} never-seen message types in the last hour",
        "novel_24h": f"{math.expm1(value):.0f} never-seen message types in the last 24 h",
        "cat_entropy": f"message-category mix (entropy {value:.2f})",
        "tpl_entropy": f"message-type mix (entropy {value:.2f})",
        "tpl_distinct": f"{math.expm1(value):.0f} distinct message types in the last hour",
        "sem_drift_1h": f"meaning of the last hour's messages differs from the day before (drift {value:.3f})",
        "sem_drift_15m": f"meaning of the last 15 min differs from the 45 min before (drift {value:.3f})",
        "sem_err_drift": f"meaning of error messages differs from the day before (drift {value:.3f})",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith(("sem_pc", "err_pc")):
        return f"semantic component {name} = {value:.2f}"
    if name.startswith(("p1_", "p15_")):
        return f"count of a specific message type ({name}) = {math.expm1(value):.0f}"
    return f"{name} = {value:.3f}"


def category_of_feature(name: str) -> str | None:
    for pre in ("lr6_cat_", "lr_cat_", "gr_cat_", "sh_cat_", "nlr_", "ngr_"):
        if name.startswith(pre):
            return name[len(pre):]
    if name.startswith(("lr_sev", "gr_sev", "lr6_sev", "sem_err")):
        return None
    return None
