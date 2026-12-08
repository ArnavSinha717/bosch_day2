"""Playbook matcher: picks the entry of playbook/playbook.yaml that one issue's card shows.

Reads the playbook file, the saved pattern embeddings (playbook/playbook_emb.npz, written once by
scripts/embed_playbook.py) and the template embeddings the pipeline stored (templates/<system>_emb.npy, from
lp2.semantic). Both come from all-MiniLM-L6-v2 as unit-length vectors, so a dot product is the cosine similarity,
and the server loads no model. Returns the chosen entry, the rule that chose it and the similarity behind it.

Rules, in order:
1. An entry of the issue's category (its event type) always wins: the issue never falls back while one exists.
   Among those entries, the ones of the issue's component come first, and among those a team entry beats a
   generated one. Similarity only breaks the remaining ties; playbook order breaks ties of similarity.
2. With no entry of its category, the entry whose pattern is most similar to the issue's templates wins if that
   similarity reaches MATCH_THRESHOLD. Otherwise the issue gets the fallback entry `investigate-unknown`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

PLAYBOOK_DIR = Path(__file__).resolve().parents[2] / "playbook"
PLAYBOOK_YAML = PLAYBOOK_DIR / "playbook.yaml"
PLAYBOOK_EMB = PLAYBOOK_DIR / "playbook_emb.npz"
FALLBACK_ID = "investigate-unknown"

# The brief's starting value. It applies only across categories (rule 2): on BGL a log template and the pattern of
# its own category score about 0.3, so a match from another category must be clearly closer than that.
MATCH_THRESHOLD = 0.35

# Component of an issue: the dependency class of the program that writes its top message (playbook.service_of),
# otherwise a default per category. The same defaults set the component of the generated playbook entries.
DEPENDENCY_COMPONENT = {"interconnect": "Network", "storage": "I/O node", "scheduler": "Scheduler",
                        "supporting service": "Supporting service", "authentication": "Authentication",
                        "hardware": "Compute node", "control system": "Control system", "monitoring": "Monitoring"}
CATEGORY_COMPONENT = {
    "memory_error": "Compute node", "hardware_fault": "Compute node", "kernel_system": "Compute node",
    "process_crash": "Compute node", "resource_exhaustion": "Compute node", "network_comm": "Network",
    "timeout": "Network", "retry_recovery": "Network", "storage_io": "I/O node", "data_corruption": "I/O node",
    "job_scheduler": "Scheduler", "dependency_service": "Supporting service", "auth_security": "Authentication",
    "service_lifecycle": "Service", "config_state": "Configuration", "info_other": "Any",
}


# ------------------------------------------------------------------ playbook and its embeddings
@lru_cache(maxsize=1)
def playbook() -> dict:
    """The parsed playbook file; its entry ids must be unique and include the fallback entry."""
    import yaml
    document = yaml.safe_load(PLAYBOOK_YAML.read_text(encoding="utf-8"))
    ids = [item["id"] for item in document["entries"]]
    if len(ids) != len(set(ids)) or FALLBACK_ID not in ids:
        raise ValueError("playbook ids must be unique and include the fallback entry")
    return document


def entries() -> list[dict]:
    """Every playbook entry, in file order."""
    return playbook()["entries"]


def entry(entry_id: str) -> dict:
    """The playbook entry with this id."""
    return next(item for item in entries() if item["id"] == entry_id)


def generated_entry(category: str) -> dict | None:
    """The entry generated from lp2.playbook.ACTIONS for this category, if there is one."""
    return next((item for item in entries() if item["category"] == category and item.get("origin") == "generated"),
                None)


def checks_for(chosen: dict) -> tuple[list[str], list[str]]:
    """Checks to show for a chosen entry and the ids they come from. A team entry also keeps the checks of the
    generated entry of its category, so choosing the team's actions loses none of the generated checks."""
    checks, sources = list(chosen.get("checks", [])), [chosen["id"]]
    generated = generated_entry(chosen["category"]) if chosen.get("origin") == "team" else None
    if generated:
        checks += [check for check in generated.get("checks", []) if check not in checks]
        sources.append(generated["id"])
    return checks, sources


@lru_cache(maxsize=1)
def pattern_vectors() -> dict[str, np.ndarray]:
    """Saved pattern embedding per entry id. An entry whose pattern changed after the embeddings were written gets
    none: its similarity is unknown until scripts/embed_playbook.py runs again."""
    if not PLAYBOOK_EMB.exists():
        return {}
    saved_file = np.load(PLAYBOOK_EMB, allow_pickle=False)
    saved = {entry_id: (pattern, vector) for entry_id, pattern, vector
             in zip(saved_file["ids"].tolist(), saved_file["patterns"].tolist(), saved_file["emb"])}
    vectors = {}
    for item in entries():
        pattern, vector = saved.get(item["id"], (None, None))
        if pattern == item["pattern"]:
            vectors[item["id"]] = vector.astype(np.float32)
    return vectors


# ------------------------------------------------------------------ template embeddings (stored by the pipeline)
@lru_cache(maxsize=4)
def _template_embeddings(system: str) -> tuple[dict[int, int], np.ndarray] | None:
    """Row of each template id in the stored embedding matrix, and the matrix; None when the file is missing or
    does not line up with the template table."""
    import polars as pl
    from lp2 import common
    path = common.TEMPLATES / f"{system}_emb.npy"
    if not path.exists():
        return None
    matrix = np.load(path)
    order = pl.read_parquet(common.TEMPLATES / f"{system}.parquet", columns=["tpl"])["tpl"].to_list()
    if len(order) != matrix.shape[0]:
        return None
    return {int(tpl): row for row, tpl in enumerate(order)}, matrix


def template_vectors(system: str, tpls: list[int]) -> np.ndarray | None:
    """(n, 384) stored embeddings of the given template ids, or None when the embeddings are not available."""
    stored = _template_embeddings(system)
    if stored is None:
        return None
    row_of, matrix = stored
    rows = [row_of[int(tpl)] for tpl in tpls if int(tpl) in row_of]
    return matrix[rows].astype(np.float32) if rows else None


def issue_component(category: str | None, programs: list[str | None]) -> str:
    """Component of an issue from the programs that write its top messages, else the category default."""
    from lp2.playbook import service_of
    for program in programs:
        dependency = service_of(program)[1] if program else None
        if dependency in DEPENDENCY_COMPONENT:
            return DEPENDENCY_COMPONENT[dependency]
    return CATEGORY_COMPONENT.get(category or "", "Any")


# ------------------------------------------------------------------ the matcher
def _similarities(template_vecs: np.ndarray | None, pool: list[dict]) -> dict[str, tuple[float, int]]:
    """Entry id -> (best cosine over the issue's templates, index of that template)."""
    if template_vecs is None or len(template_vecs) == 0:
        return {}
    patterns = pattern_vectors()
    out = {}
    for item in pool:
        vector = patterns.get(item["id"])
        if vector is None:
            continue
        cosines = template_vecs @ vector
        best = int(np.argmax(cosines))
        out[item["id"]] = (float(cosines[best]), best)
    return out


def _most_similar(pool: list[dict], sims: dict[str, tuple[float, int]]) -> dict:
    """Entry of the pool with the highest similarity; entries without one rank last; ties keep playbook order."""
    return max(pool, key=lambda item: sims.get(item["id"], (-np.inf, 0))[0])


def _rounded(similarity: float | None) -> float | None:
    return None if similarity is None else round(similarity, 3)


def _result(chosen: dict, step: str, found: tuple[float, int] | None, texts: list[str], threshold: float | None,
            candidates: int) -> dict:
    similarity, template_index = found if found else (None, None)
    template = texts[template_index] if template_index is not None and template_index < len(texts) else None
    return {"entry": chosen, "entry_id": chosen["id"], "step": step, "similarity": _rounded(similarity),
            "template": template, "threshold": threshold, "candidates": candidates, "closest": None}


def _match_in_category(same_category: list[dict], component: str | None, template_vecs: np.ndarray | None,
                       texts: list[str]) -> dict:
    """Rule 1: the issue's category decides; component, then team over generated, then similarity break ties."""
    same_component = [item for item in same_category if item["component"] == component]
    if same_component:
        team = [item for item in same_component if item.get("origin") == "team"]
        pool, step = team or same_component, "category and component"
    else:
        pool, step = same_category, "category"
    sims = _similarities(template_vecs, pool)
    chosen = _most_similar(pool, sims)
    result = _result(chosen, step, sims.get(chosen["id"]), texts, None, len(pool))
    if result["similarity"] is None:
        result["note"] = "no template embedding to compare; matched on category only"
    return result


def _match_across_categories(candidates: list[dict], template_vecs: np.ndarray | None, texts: list[str],
                             threshold: float) -> dict:
    """Rule 2: no entry shares the category, so the most similar entry wins if it reaches the threshold."""
    sims = _similarities(template_vecs, candidates)
    chosen = _most_similar(candidates, sims)
    found = sims.get(chosen["id"])
    result = _result(chosen, "similarity", found, texts, threshold, len(candidates))
    if found is None or found[0] < threshold:
        closest = {"entry_id": chosen["id"], "similarity": result["similarity"], "step": "similarity"}
        fallback = entry(FALLBACK_ID)
        result.update({"entry": fallback, "entry_id": FALLBACK_ID, "step": "fallback", "closest": closest})
    return result


def match(category: str | None, component: str | None, template_vecs: np.ndarray | None,
          template_texts: list[str] | None = None, threshold: float = MATCH_THRESHOLD) -> dict:
    """Pick the playbook entry for one issue: the entry, the step that chose it ("category and component",
    "category", "similarity" or "fallback"), the similarity and the template it refers to."""
    texts = template_texts or []
    candidates = [item for item in entries() if item["id"] != FALLBACK_ID]
    same_category = [item for item in candidates if item["category"] == category]
    if same_category:
        return _match_in_category(same_category, component, template_vecs, texts)
    return _match_across_categories(candidates, template_vecs, texts, threshold)
