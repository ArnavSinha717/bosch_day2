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


# ------------------------------------------------------------------ dashboard vocabulary (short labels, patterns)
SHORT_CAT = {
    "memory_error": "Memory errors", "network_comm": "Network errors", "timeout": "Timeouts", "storage_io": "Storage I/O errors",
    "resource_exhaustion": "Resource exhaustion", "hardware_fault": "Hardware faults", "process_crash": "Process crashes",
    "kernel_system": "Kernel errors", "job_scheduler": "Scheduler errors", "auth_security": "Auth failures",
    "data_corruption": "Data corruption", "retry_recovery": "Retries", "service_lifecycle": "Service restarts",
    "dependency_service": "Supporting-service errors", "config_state": "Config changes", "info_other": "Other messages",
}
_SHORT_SERIES = {"total": "All log lines", "sev1": "Warnings", "sev2": "Error lines", "sev3": "Fatal lines"}


def _ratio(x: float) -> str:
    return f"{x:.1f}×" if x < 10 else f"{x:,.0f}×"


def short_feature(name: str, value: float) -> tuple[str, str]:
    """Short label and value text for a model feature (the long form is describe_feature)."""
    import math
    def series(s):
        return SHORT_CAT.get(s[4:], s[4:]) if s.startswith("cat_") else _SHORT_SERIES.get(s, s)
    if name == "semantic_content":
        return "Message meaning", "embedding summary"
    if name.startswith("nlr_"):
        return f"Nodes with {SHORT_CAT.get(name[4:], name[4:]).lower()}", f"{_ratio(math.exp(value))} usual"
    if name.startswith("ngr_"):
        return f"Nodes with {SHORT_CAT.get(name[4:], name[4:]).lower()}, rising", f"{_ratio(math.exp(value))} in 15 min"
    if name.startswith("lr6_"):
        return f"{series(name[4:])} (6 h)", f"{_ratio(math.exp(value))} usual"
    if name.startswith("lr_") and name not in ("lr_nodes", "lr_err_nodes"):
        return f"{series(name[3:])} (1 h)", f"{_ratio(math.exp(value))} usual"
    if name.startswith("gr_"):
        return f"{series(name[3:])}, rising", f"{_ratio(math.exp(value))} in 15 min"
    if name.startswith("sh_"):
        return f"{series(name[3:])} share", f"{value:.0%} of lines"
    fixed = {
        "lr_nodes": ("Nodes logging", f"{_ratio(math.exp(value))} usual"),
        "lr_err_nodes": ("Nodes with errors", f"{_ratio(math.exp(value))} usual"),
        "err_node_frac": ("Nodes with errors", f"{value:.0%} of active"),
        "top_node_share": ("Busiest node's share", f"{value:.0%} of lines"),
        "active_frac": ("Logging activity", f"{value:.0%} of bins"),
        "novel_h1": ("New message types (1 h)", f"{math.expm1(value):.0f}"),
        "novel_24h": ("New message types (24 h)", f"{math.expm1(value):.0f}"),
        "cat_entropy": ("Category mix", f"entropy {value:.2f}"),
        "tpl_entropy": ("Message mix", f"entropy {value:.2f}"),
        "tpl_distinct": ("Distinct message types", f"{math.expm1(value):.0f}"),
        "sem_drift_1h": ("Meaning drift (1 h)", f"{value:.3f}"),
        "sem_drift_15m": ("Meaning drift (15 min)", f"{value:.3f}"),
        "sem_err_drift": ("Error-meaning drift", f"{value:.3f}"),
    }
    if name in fixed:
        return fixed[name]
    return name, f"{value:.3f}"


# Risk patterns: what kind of change a model driver is. Named after the brief's examples (error spike, resource
# saturation, increasing latency); logs carry no latency metric, so rising timeouts stand in for it.
PATTERNS = {
    "error_spike": "Error spike",
    "resource_saturation": "Resource saturation",
    "latency": "Increasing latency (timeouts)",
    "spread": "Spreading across nodes",
    "hardware": "Hardware degradation",
    "kernel": "Kernel / OS errors",
    "crash_loop": "Crashes / restarts",
    "network": "Network trouble",
    "storage": "Storage trouble",
    "scheduler": "Scheduler trouble",
    "novelty": "New message types",
    "drift": "Behaviour change",
    "volume": "Log volume surge",
    "hotspot": "Concentrated on one node",
}
_CAT_PATTERN = {
    "resource_exhaustion": "resource_saturation", "timeout": "latency", "retry_recovery": "latency",
    "hardware_fault": "hardware", "memory_error": "hardware", "kernel_system": "kernel",
    "process_crash": "crash_loop", "service_lifecycle": "crash_loop", "network_comm": "network",
    "storage_io": "storage", "data_corruption": "storage", "job_scheduler": "scheduler",
    "dependency_service": "network", "auth_security": "error_spike", "config_state": "drift", "info_other": "volume",
}


def pattern_of(name: str) -> str | None:
    if name.startswith(("nlr_", "ngr_")) or name in ("lr_nodes", "lr_err_nodes", "err_node_frac"):
        return "spread"
    for pre in ("lr6_cat_", "lr_cat_", "gr_cat_", "sh_cat_"):
        if name.startswith(pre):
            return _CAT_PATTERN.get(name[len(pre):])
    if any(name.startswith(p + s) for p in ("lr6_", "lr_", "gr_", "sh_") for s in ("sev2", "sev3")):
        return "error_spike"
    if any(name.startswith(p + s) for p in ("lr6_", "lr_", "gr_", "sh_") for s in ("total", "sev1")):
        return "volume"
    if name in ("novel_h1", "novel_24h", "tpl_distinct"):
        return "novelty"
    if name.startswith("sem_") or name in ("semantic_content", "cat_entropy", "tpl_entropy"):
        return "drift"
    if name == "top_node_share":
        return "hotspot"
    return None


# Next best action per category: one imperative an operator can take now, plus the playbook detail in ACTIONS.
NEXT_ACTION = {
    "memory_error": "Drain the node and schedule a DIMM swap",
    "network_comm": "Fail over or reset the affected link; drain nodes behind it",
    "timeout": "Clear the backed-up queue and check the slow dependency",
    "storage_io": "Fail over or remount the storage target",
    "resource_exhaustion": "Free space/memory or scale up the exhausted resource",
    "hardware_fault": "Drain the node and open a hardware ticket",
    "process_crash": "Restart the crashed service; roll back if a change preceded it",
    "kernel_system": "Drain and test the node",
    "job_scheduler": "Restart the scheduler daemon and requeue failed jobs",
    "auth_security": "Lock or fix the failing account",
    "data_corruption": "Stop writes and restore from replica",
    "retry_recovery": "Throttle retries and fix their target",
    "service_lifecycle": "Stop the restart loop and check the watchdog",
    "dependency_service": "Restart the supporting service (DNS/NTP/DHCP/mail)",
    "config_state": "Roll back to the last known good configuration",
    "info_other": "Watch the trend",
}

# Program named in a message -> (service, dependency class). From the programs that appear in BGL and Thunderbird.
SERVICES = {
    "kernel": ("Linux kernel", None), "KERNEL": ("Compute-node kernel", None), "APP": ("Application", None),
    "HARDWARE": ("Hardware monitor", "hardware"), "DISCOVERY": ("Hardware discovery", "hardware"),
    "MMCS": ("Control system (MMCS)", "control system"), "CMCS": ("Control system (CMCS)", "control system"),
    "BGLMASTER": ("BGL master", "control system"), "MONITOR": ("Environment monitor", "hardware"),
    "LINKCARD": ("Link card", "interconnect"), "SERV_NET": ("Service network", "interconnect"),
    "ib_sm": ("InfiniBand subnet manager", "interconnect"), "ib_sm.x": ("InfiniBand subnet manager", "interconnect"),
    "ib_sm.test": ("InfiniBand subnet manager", "interconnect"), "ib_sm.working": ("InfiniBand subnet manager", "interconnect"),
    "moab": ("Moab scheduler", "scheduler"), "pbs_mom": ("PBS node daemon", "scheduler"),
    "pbs_server": ("PBS server", "scheduler"), "PBS_Server": ("PBS server", "scheduler"),
    "MDT": ("Lustre metadata", "storage"), "LustreError": ("Lustre filesystem", "storage"),
    "mount.panfs": ("Panasas filesystem", "storage"), "rpc.mountd": ("NFS mount daemon", "storage"),
    "mount": ("mount", "storage"), "fsck": ("fsck", "storage"), "smartd": ("Disk health (smartd)", "storage"),
    "sshd": ("SSH", "authentication"), "sshd(pam_unix)": ("SSH", "authentication"), "login": ("login", "authentication"),
    "login(pam_unix)": ("login", "authentication"), "su": ("su", "authentication"), "sudo": ("sudo", "authentication"),
    "crond": ("cron", None), "CROND": ("cron", None), "xinetd": ("xinetd", None),
    "sendmail": ("Mail", "supporting service"), "postfix/smtp": ("Mail", "supporting service"),
    "postfix/qmgr": ("Mail", "supporting service"), "ntpd": ("NTP time sync", "supporting service"),
    "dhcpd": ("DHCP", "supporting service"), "dhclient": ("DHCP", "supporting service"),
    "distccd": ("distcc build service", None), "smokeping": ("Network monitor (smokeping)", "monitoring"),
    "/usr/sbin/gmetad": ("Ganglia monitor", "monitoring"), "ACPI": ("ACPI power", "hardware"),
    "chassis_mgr.x": ("Chassis manager", "hardware"),
}
CAT_DEPENDENCY = {"network_comm": "interconnect", "storage_io": "storage", "job_scheduler": "scheduler",
                  "dependency_service": "supporting service", "auth_security": "authentication",
                  "hardware_fault": "hardware", "memory_error": "hardware"}


def service_of(component: str | None) -> tuple[str, str | None]:
    if not component:
        return "unnamed", None
    if component in SERVICES:
        return SERVICES[component]
    if component.startswith("postfix/"):
        return "Mail", "supporting service"
    base = component.split("(")[0].split("/")[0]
    return SERVICES.get(base, (component, None))
