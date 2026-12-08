"""Root-cause classification on Hadoop (55 applications with injected faults), plus the recommendation playbook.

    python -m lp2.rootcause

Ground truth (Loghub abnormal_label.txt): each application is Normal, Machine down, Network disconnection or
Disk full. Each application has several container logs; stack-trace continuation lines are kept as events
because exception lines ("java.net.ConnectException: Connection refused") carry the cause.

Methods, all scored per application
    R0  majority class                                     (floor)
    R1  keyword categories -> fault (no training)          fault with the largest share of mapped error categories
    R2  zero-shot semantic (no training, no labels)        each WARN/ERROR template is matched to the nearest
                                                           fault description in MiniLM space; count-weighted vote
    R3  supervised, leave-one-application-out              logistic regression on category shares + embedding PCA
    R4  supervised LightGBM, leave-one-application-out     same features
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import common as C
from .semantic import NAMES as CATS, centroids, embed, readable, rule_category
from .textnorm import lexical_severity, normalize

ROOT = C.RAW / "hadoop"
LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} (\w+) \[(.*?)\] (\S+): ?(.*)$")
LEVEL = {"DEBUG": 0, "INFO": 0, "WARN": 1, "ERROR": 2, "FATAL": 3}
FAULTS = ("normal", "machine_down", "network_disconnection", "disk_full")
FAULT_TEXT = {
    "machine_down": ["connection refused by remote host, the machine is down",
                     "lost contact with node, node manager not responding, container killed",
                     "retrying connect to server that is unreachable after machine crash"],
    "network_disconnection": ["network cable disconnected, socket timeout",
                              "no route to host, network is unreachable",
                              "timed out waiting for network connection, connection reset by peer"],
    "disk_full": ["no space left on device", "disk is full, could not write file",
                  "failed to create local directory, disk quota exceeded"],
}
# category -> fault evidence for the keyword rule (R1)
CAT_TO_FAULT = {"network_comm": "network_disconnection", "timeout": "network_disconnection",
                "resource_exhaustion": "disk_full", "storage_io": "disk_full",
                "process_crash": "machine_down", "service_lifecycle": "machine_down", "retry_recovery": "machine_down"}

PLAYBOOK = {
    "machine_down": {"action": "Fence the node: drain it from the scheduler, let the jobs re-run elsewhere, then "
                               "check power/kernel logs on the host before returning it to service.",
                     "checks": ["node manager heartbeat", "host reachable (ping/ssh)", "kernel panic or power events"]},
    "network_disconnection": {"action": "Check the link between the affected hosts (switch port, cable, NIC errors); "
                                        "fail traffic over if a redundant path exists; re-run failed tasks after.",
                              "checks": ["NIC error counters", "switch port state", "socket timeouts per host"]},
    "disk_full": {"action": "Free space on the affected volume (clear temp/shuffle and old logs), raise the alert "
                            "threshold for disk usage, and re-run the failed attempts.",
                  "checks": ["df -h on local dirs", "yarn local-dirs usage", "log rotation"]},
    "normal": {"action": "No action needed.", "checks": []},
}


def parse_labels(path: Path) -> dict[str, str]:
    lab, cur = {}, None
    names = {"normal:": "normal", "machine down:": "machine_down", "network disconnection:": "network_disconnection",
             "disk full:": "disk_full"}
    for line in path.read_text().splitlines():
        s = line.strip().lower()
        if s in names:
            cur = names[s]
        elif s.startswith("+ application_") and cur:
            lab[line.strip()[2:]] = cur
    return lab


def load_apps():
    """Per application: list of (template, level) for every line of every container."""
    labels = parse_labels(ROOT / "abnormal_label.txt")
    apps = {}
    for app_dir in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name in labels):
        events, prev = [], 0
        for f in sorted(app_dir.glob("*.log")):
            for raw in f.read_text(errors="replace").splitlines():
                m = LINE.match(raw)
                if m:
                    lvl = LEVEL.get(m.group(2), 0)
                    cls = m.group(4).rsplit(".", 1)[-1]
                    events.append((f"{cls}: {normalize(m.group(5))}", lvl))
                    prev = lvl
                elif raw.strip():
                    events.append((normalize(raw.strip()), prev))
        apps[app_dir.name] = {"label": labels[app_dir.name], "events": events, "containers": len(list(app_dir.glob('*.log')))}
    return apps


def features(apps):
    templates = sorted({t for a in apps.values() for t, _ in a["events"]})
    E = embed([readable(t) for t in templates])
    cat_rule = [rule_category(t) for t in templates]
    P, loo = centroids(E, cat_rule)
    cat = [r or CATS[int(np.argmax(E[i] @ P.T))] for i, r in enumerate(cat_rule)]
    tix = {t: i for i, t in enumerate(templates)}
    fault_names = list(FAULT_TEXT)
    FD = np.stack([embed(v).mean(0) for v in FAULT_TEXT.values()])
    FD /= np.linalg.norm(FD, axis=1, keepdims=True)
    names = sorted(apps)
    X_cat, X_emb, y, r1, r2, n_err = [], [], [], [], [], []
    for a in names:
        ev = apps[a]["events"]
        err = [tix[t] for t, lv in ev if lv >= 1 or lexical_severity(t) >= 2]
        counts = np.bincount(err, minlength=len(templates)).astype(float)
        cc = np.zeros(len(CATS))
        for i in np.flatnonzero(counts):
            cc[CATS.index(cat[i])] += counts[i]
        X_cat.append(cc / max(cc.sum(), 1))
        emb_mean = (counts[:, None] * E).sum(0)
        X_emb.append(emb_mean / max(np.linalg.norm(emb_mean), 1e-9))
        n_err.append(len(err))
        y.append(FAULTS.index(apps[a]["label"]))
        votes = {f: 0.0 for f in FAULTS}
        for i in np.flatnonzero(counts):
            f = CAT_TO_FAULT.get(cat[i])
            if f:
                votes[f] += counts[i]
        r1.append(max(votes, key=votes.get) if max(votes.values()) > 0 else "normal")
        sv = np.zeros(len(fault_names))
        for i in np.flatnonzero(counts):
            sims = FD @ E[i]
            sv[int(np.argmax(sims))] += counts[i] * max(float(sims.max()), 0)
        r2.append(fault_names[int(np.argmax(sv))] if sv.sum() > 0 else "normal")
    return names, np.array(X_cat), np.array(X_emb), np.array(y), r1, r2, np.array(n_err), loo


def run() -> dict:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    apps = load_apps()
    names, Xc, Xe, y, r1, r2, n_err, loo = features(apps)
    C.log(f"hadoop: {len(names)} applications, labels {np.bincount(y, minlength=4).tolist()}")
    preds = {"R0_majority": np.full(len(y), np.bincount(y).argmax()),
             "R1_keyword_categories": np.array([FAULTS.index(v) for v in r1]),
             "R2_zero_shot_semantic": np.array([FAULTS.index(v) for v in r2])}
    for tag, mk in {"R3_logreg_loao": "lr", "R4_lgbm_loao": "lgbm"}.items():
        p = np.zeros(len(y), int)
        for i in range(len(y)):
            tr = np.arange(len(y)) != i
            pca = PCA(8, random_state=0).fit(Xe[tr])
            Xtr = np.hstack([Xc[tr], pca.transform(Xe[tr]), np.log1p(n_err[tr])[:, None]])
            Xte = np.hstack([Xc[i:i + 1], pca.transform(Xe[i:i + 1]), np.log1p(n_err[i:i + 1])[:, None]])
            if mk == "lr":
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
            else:
                import lightgbm as lgb
                m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=3,
                                       class_weight="balanced", random_state=0, verbose=-1)
            m.fit(Xtr, y[tr])
            p[i] = int(m.predict(Xte)[0])
        preds[tag] = p
    res = {"applications": len(y), "label_counts": dict(zip(FAULTS, np.bincount(y, minlength=4).tolist())),
           "category_fallback_loo_accuracy": loo, "methods": {}}
    for k, p in preds.items():
        faulty = y != 0
        res["methods"][k] = {
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "accuracy_on_faulty_apps": float(accuracy_score(y[faulty], p[faulty])),
            "confusion": confusion_matrix(y, p, labels=range(4)).tolist(),
        }
        C.log(f"{k}: acc {res['methods'][k]['accuracy']:.2f} macroF1 {res['methods'][k]['macro_f1']:.2f}")
    res["confusion_labels"] = list(FAULTS)
    res["per_app"] = [{"app": a, "truth": FAULTS[t], **{k: FAULTS[int(p[i])] for k, p in preds.items()}}
                      for i, (a, t) in enumerate(zip(names, y))]
    res["playbook"] = PLAYBOOK
    C.write_json(C.REPORTS / "rootcause_hadoop.json", res)
    return res


if __name__ == "__main__":
    run()
