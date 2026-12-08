"""Semantic layer: one MiniLM embedding and one universal category per template.

    python -m lp2.semantic bgl thunderbird

Why: template ids are system-specific (BGL's "KERNEL INFO instruction cache parity error corrected" does not
exist on Thunderbird). A sentence embedding places messages with similar meaning near each other on any
system, and a small fixed set of categories gives features that keep their meaning across systems.

Each template gets
    emb       384-d all-MiniLM-L6-v2 vector (unit length), saved as <system>_emb.npy in template order
    cat_rule  category from keyword rules (precise, incomplete), or "" when no rule fires
    cat_emb   category of the nearest category prototype in embedding space (always set)
    category  cat_rule if set, else cat_emb
The mapping uses template text only, never labels.
"""
from __future__ import annotations

import re
import sys

import numpy as np

from . import common as C
from .textnorm import lexical_severity

MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Order matters for the keyword rules: the first matching rule wins.
CATEGORIES: list[tuple[str, str, list[str]]] = [
    ("memory_error", r"\b(ecc|parity|ddr|dimm|memory error|correctable|uncorrectable|machine check|edram|sram|l3 cache|cache error)\b",
     ["memory parity error corrected", "uncorrectable ECC memory error", "DDR memory failure on chip"]),
    ("data_corruption", r"\b(corrupt\w*|checksum|crc|bad block|inconsisten\w*|mismatch)\b",
     ["data corruption detected", "checksum mismatch on block", "CRC error in received packet"]),
    ("resource_exhaustion", r"\b(out of memory|oom|no space|disk full|quota|too many|exhaust\w*|overflow|exceeded|full|no buffer)\b",
     ["out of memory, killing process", "no space left on device", "resource limit exceeded"]),
    ("timeout", r"\b(timeout|timed out|time out|not responding|no response|unresponsive|hung|stall\w*|slow)\b",
     ["request timed out", "node not responding", "operation stalled waiting for reply"]),
    ("network_comm", r"\b(network|link|socket|connection|connect\w*|tcp|udp|rpc|torus|ethernet|eth\d|packet|route|unreachable|infiniband|myrinet|nic|peer|host is down)\b",
     ["connection refused by peer", "network link failure", "lost communication with remote node"]),
    ("auth_security", r"\b(auth\w*|login|logout|password|permission|denied|sshd?|pam_unix|session (opened|closed)|sudo|invalid user|kerberos|credential\w*)\b",
     ["authentication failure for user", "session opened for user root", "permission denied"]),
    ("storage_io", r"\b(disk|filesystem|file system|i/o|io error|mount\w*|nfs|lustre|raid|scsi|sd[a-z]|block device|ext3|journal|read error|write error|storage)\b",
     ["I/O error on disk", "filesystem mounted read-only", "NFS server not responding"]),
    ("hardware_fault", r"\b(hardware|fan|temperature|thermal|power|voltage|sensor|pci\w*|chip|card|midplane|node card|link card|bulk power|clock|fpga|asic|serdes)\b",
     ["fan failure detected", "temperature above threshold", "power supply fault on node card"]),
    ("process_crash", r"\b(segfault|segmentation|core dump\w*|core files?|core\.|generating core|assert\w*|killed|terminated|oops|panic|crash\w*|abort\w*|signal \d+|exited)\b",
     ["process segmentation fault", "application terminated with signal", "kernel panic"]),
    ("retry_recovery", r"\b(retry\w*|retrans\w*|recover\w*|reconnect\w*|resync\w*|re-?establish\w*|corrected|fallback)\b",
     ["retrying operation", "recovered after error", "connection re-established"]),
    ("service_lifecycle", r"\b(start\w*|stop\w*|restart\w*|shut\w*|boot\w*|reboot\w*|init\w*|exiting|daemon|reload\w*|loaded)\b",
     ["service started", "daemon shutting down", "system rebooting"]),
    ("job_scheduler", r"\b(job|pbs|scheduler|batch|cron\w*|task|ciod|mpi\w*|queue\w*|launch\w*|application)\b",
     ["job submitted to queue", "batch job finished", "cron job executed"]),
    ("dependency_service", r"\b(dhcp\w*|dns|ntp\w*|postfix|sendmail|mail|smtp|ldap|tftp\w*|syslog\w*|nscd|portmap|xinetd|named)\b",
     ["DHCP request received", "mail delivery deferred", "NTP time synchronized"]),
    ("config_state", r"\b(config\w*|parameter|option|setting|version|unsupported|deprecated)\b",
     ["invalid configuration parameter", "state changed to offline", "unknown option ignored"]),
    ("kernel_system", r"\b(interrupt|instruction|exception|tlb|register|cpu|processor|irq|trap|vector|stack|alignment)\b",
     ["data TLB error interrupt", "instruction exception in kernel", "CPU register dump"]),
    ("info_other", r"$^",
     ["informational message", "status report", "periodic heartbeat"]),
]
NAMES = [c[0] for c in CATEGORIES]
_RULES = [(n, re.compile(r, re.I)) for n, r, _ in CATEGORIES]


_BGL_PREFIX = re.compile(r"^[A-Z_]+ (?:INFO|WARNING|ERROR|FATAL|FAILURE|SEVERE|DEBUG|UNKNOWN)(?: |$)")


def message_part(template: str) -> str:
    """Template without BGL's "<COMPONENT> <LEVEL>" prefix (Thunderbird templates have no such prefix)."""
    return _BGL_PREFIX.sub("", template)


def rule_category(template: str) -> str:
    t = message_part(template).replace("<*>", " ")
    for name, rx in _RULES:
        if rx.search(t):
            return name
    return ""


def readable(template: str) -> str:
    """Text fed to the encoder: placeholders dropped, punctuation runs softened."""
    s = template.replace("<*>", " ")
    s = re.sub(r"[_/\\]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "empty message"


_model = None


def encoder():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(MODEL, device=dev)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    return encoder().encode(texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True).astype(np.float32)


def prototypes() -> np.ndarray:
    """(n_categories, 384) mean of each category's prototype sentences, unit length."""
    vecs = []
    for _, _, sents in CATEGORIES:
        v = embed(sents).mean(0)
        vecs.append(v / np.linalg.norm(v))
    return np.stack(vecs)


def centroids(E: np.ndarray, cat_rule: list[str], min_seeds: int = 3):
    """Category centroids from rule-labelled templates (prototype sentences when a category has < min_seeds).

    Returns (centroids, leave-one-out accuracy): each rule-labelled template is predicted from centroids
    built without it, which estimates how well the embedding fallback labels the templates no rule covers.
    """
    P0 = prototypes()
    idx = {n: [i for i, c in enumerate(cat_rule) if c == n] for n in NAMES}
    sums = {n: E[ix].sum(0) if ix else np.zeros(E.shape[1], np.float32) for n, ix in idx.items()}

    def build(skip: int | None = None, skip_cat: str | None = None):
        rows = []
        for k, n in enumerate(NAMES):
            cnt = len(idx[n]) - (1 if n == skip_cat else 0)
            if cnt >= min_seeds:
                v = sums[n] - (E[skip] if n == skip_cat else 0)
            else:
                v = P0[k]
            rows.append(v / max(np.linalg.norm(v), 1e-9))
        return np.stack(rows)

    P = build()
    ruled = [i for i, c in enumerate(cat_rule) if c]
    hits = 0
    for i in ruled:
        Pi = build(i, cat_rule[i])
        hits += NAMES[int((E[i] @ Pi.T).argmax())] == cat_rule[i]
    return P, (hits / len(ruled) if ruled else None)


def run(system: str) -> dict:
    import polars as pl
    path = C.TEMPLATES / f"{system}.parquet"
    df = pl.read_parquet(path)
    texts = [readable(t) for t in df["template"].to_list()]
    E = embed(texts)
    cat_rule = [rule_category(t) for t in df["template"].to_list()]
    P, loo = centroids(E, cat_rule)
    sims = E @ P.T
    cat_emb = [NAMES[i] for i in sims.argmax(1)]
    category = [r or e for r, e in zip(cat_rule, cat_emb)]
    sev = [lexical_severity(message_part(t)) for t in df["template"].to_list()]
    df = df.with_columns(pl.Series("cat_rule", cat_rule), pl.Series("cat_emb", cat_emb),
                         pl.Series("category", category),
                         pl.Series("cat_sim", sims.max(1).astype(np.float32)),
                         pl.Series("lexsev", sev, dtype=pl.Int8))
    df.write_parquet(path)
    np.save(C.TEMPLATES / f"{system}_emb.npy", E)
    ruled = [i for i, r in enumerate(cat_rule) if r]
    agree = loo
    w = df["n"].to_numpy()
    by_cat = {}
    for c, n in zip(category, w):
        by_cat[c] = by_cat.get(c, 0) + int(n)
    stats = {"system": system, "templates": len(texts), "rule_coverage": len(ruled) / len(texts),
             "embedding_fallback_loo_accuracy": agree, "lines_per_category": dict(sorted(by_cat.items(), key=lambda kv: -kv[1]))}
    C.write_json(C.REPORTS / f"semantic_{system}.json", stats)
    C.log(f"semantic {system}: {stats['templates']} templates, rules cover {stats['rule_coverage']:.0%}, "
          f"embedding fallback leave-one-out accuracy {agree}")
    return stats


if __name__ == "__main__":
    for s in sys.argv[1:] or C.SYSTEMS:
        run(s)
