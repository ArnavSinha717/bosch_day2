import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

LANGUAGE_MODEL_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY")   # with no key set, no test can make a real call


@pytest.fixture(autouse=True)
def no_language_model_keys(monkeypatch):
    """Remove the language-model keys for every test, and stop app/llm.py from reading them back from a .env file."""
    for name in LANGUAGE_MODEL_KEYS:
        monkeypatch.delenv(name, raising=False)
    from app import llm
    monkeypatch.setattr(llm, "_env_loaded", True)
