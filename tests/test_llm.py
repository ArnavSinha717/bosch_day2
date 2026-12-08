"""The shared language-model client (app/llm.py): provider choice, call cap, reply parsing and failures. No test
reaches the network: the transport is replaced, and real keys and a developer's .env are hidden."""
import os

import pytest

from app import llm

FAKE_KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch):
    for name in llm.SETTINGS:      # setenv first, so whatever a test (or .env) sets is removed afterwards
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(llm, "_env_loaded", True)
    monkeypatch.setattr(llm, "_calls_made", 0)


def _groq_reply(content=None, tool_calls=()):
    return {"choices": [{"message": {"content": content, "tool_calls": list(tool_calls)}}]}


def test_no_key_means_unavailable_and_complete_raises():
    assert llm.provider() is None and not llm.available()
    with pytest.raises(llm.LLMUnavailable, match="no language-model key"):
        llm.complete([{"role": "user", "content": "hi"}])


def test_groq_wins_when_both_keys_are_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert llm.provider() == "gemini" and llm.model() == llm.GEMINI_DEFAULT_MODEL
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    assert llm.provider() == "groq" and llm.model() == llm.GROQ_DEFAULT_MODEL
    monkeypatch.setenv("LLM_MODEL", "some-other-model")
    assert llm.model() == "some-other-model"


def test_groq_tool_calls_are_parsed(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    sent = {}

    def fake_post(url, headers, body, timeout_s):
        sent.update(url=url, body=body)
        return _groq_reply(tool_calls=[{"id": "c1", "function": {"name": "finish", "arguments": '{"reason": "done"}'}}])
    monkeypatch.setattr(llm, "_post", fake_post)
    reply = llm.complete([{"role": "user", "content": "go"}], tools=[{"type": "function", "function": {"name": "finish"}}])
    assert reply["provider"] == "groq" and reply["model"] == llm.GROQ_DEFAULT_MODEL
    assert reply["tool_calls"] == [{"id": "c1", "name": "finish", "arguments": {"reason": "done"}}]
    assert sent["url"] == llm.GROQ_URL and sent["body"]["tool_choice"] == "auto"


def test_gemini_is_used_behind_the_same_interface(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    sent = {}

    def fake_post(url, headers, body, timeout_s):
        sent.update(body=body)
        return {"candidates": [{"content": {"parts": [{"functionCall": {"name": "finish", "args": {"reason": "ok"}}}]}}]}
    monkeypatch.setattr(llm, "_post", fake_post)
    reply = llm.complete([{"role": "system", "content": "rules"}, {"role": "user", "content": "go"}],
                         tools=[{"type": "function", "function": {"name": "finish"}}])
    assert reply["provider"] == "gemini" and reply["tool_calls"][0]["arguments"] == {"reason": "ok"}
    assert sent["body"]["systemInstruction"]["parts"][0]["text"] == "rules"


def test_call_cap_stops_calls(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_MAX_CALLS", "1")
    monkeypatch.setattr(llm, "_post", lambda *a, **k: _groq_reply(content="hello"))
    assert llm.complete([{"role": "user", "content": "1"}])["text"] == "hello"
    assert not llm.available()
    with pytest.raises(llm.LLMUnavailable, match="call cap"):
        llm.complete([{"role": "user", "content": "2"}])


def test_provider_errors_raise_unavailable_without_the_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)

    def unreachable(*a, **k):
        raise llm.LLMUnavailable("provider not reachable: TimeoutError")
    monkeypatch.setattr(llm, "_post", unreachable)
    with pytest.raises(llm.LLMUnavailable) as caught:
        llm.complete([{"role": "user", "content": "x"}])
    assert FAKE_KEY not in str(caught.value)
    monkeypatch.setattr(llm, "_post", lambda *a, **k: {"unexpected": True})
    with pytest.raises(llm.LLMUnavailable, match="unexpected reply shape"):
        llm.complete([{"role": "user", "content": "x"}])


def test_env_file_is_read_without_overriding_real_variables(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f'GROQ_API_KEY="{FAKE_KEY}"\nexport LLM_MAX_CALLS=7\nOTHER=ignored\n', encoding="utf-8")
    monkeypatch.setattr(llm, "ENV_FILES", (env,))
    monkeypatch.setattr(llm, "_env_loaded", False)
    monkeypatch.setenv("LLM_MAX_CALLS", "3")
    assert llm.provider() == "groq" and llm.max_calls() == 3
    assert "OTHER" not in os.environ


def test_http_error_keeps_only_the_status_never_the_provider_body(monkeypatch):
    import io
    import urllib.error
    body = io.BytesIO(b'{"error": {"message": "Rate limit reached in organization org_not_real on tokens per minute"}}')

    def refuse(*args, **kwargs):
        raise urllib.error.HTTPError("https://provider.invalid", 429, "Too Many Requests", {}, body)

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    with pytest.raises(llm.LLMUnavailable) as failure:
        llm._post("https://provider.invalid", {}, {}, 1)
    assert str(failure.value) == "provider answered HTTP 429"
