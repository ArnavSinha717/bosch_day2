"""Embed the pattern of every playbook entry once, so the server matches issues without loading a model.

    python scripts/embed_playbook.py      # needs sentence-transformers (the pipeline's lp2.semantic environment)

Writes playbook/playbook_emb.npz: ids, patterns (to detect a pattern edited after embedding) and 384-d unit
vectors from the same model as the template embeddings (lp2.semantic.MODEL, all-MiniLM-L6-v2).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.recommend.match import PLAYBOOK_EMB, entries  # noqa: E402
from lp2.semantic import MODEL, embed  # noqa: E402


def main() -> int:
    items = entries()
    ids = [item["id"] for item in items]
    patterns = [item["pattern"] for item in items]
    vectors = embed(patterns)
    np.savez(PLAYBOOK_EMB, ids=np.array(ids), patterns=np.array(patterns), emb=vectors.astype(np.float32),
             model=np.array(MODEL))
    print(f"wrote {PLAYBOOK_EMB}: {vectors.shape[0]} patterns, {vectors.shape[1]}-d ({MODEL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
