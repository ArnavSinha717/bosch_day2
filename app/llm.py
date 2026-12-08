"""The project's one language-model client (Groq, or Gemini when only a Gemini key is set).

Reads the key from the environment, or from a `.env` file next to the app (ignored by git). The key is never
printed, logged or put in an error message. Every feature that uses the model must also work without it, so
callers check `available()` and catch `LLMUnavailable`.

    available() -> bool
    complete(messages, tools=None, want_json=False, timeout_s=15) -> {"text", "tool_calls", "provider", "model"}

`messages` and `tools` use the OpenAI chat format (Groq speaks it natively; Gemini is translated here).
`tool_calls` is a list of {"id", "name", "arguments"} with `arguments` already parsed into a dict.

Settings (environment): GROQ_API_KEY or GEMINI_API_KEY (Groq wins when both are set), LLM_MODEL, LLM_MAX_CALLS.
"""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_MAX_CALLS = 200        # per server start: a hard stop on cost if something loops
USER_AGENT = "logpulse-day2/1.0"   # Groq's edge rejects the default urllib agent
ENV_FILES = (Path(__file__).resolve().parents[1] / ".env", Path.cwd() / ".env")
SETTINGS = ("GROQ_API_KEY", "GEMINI_API_KEY", "LLM_MODEL", "LLM_MAX_CALLS")

_lock = threading.Lock()
_calls_made = 0
_env_loaded = False


class LLMUnavailable(Exception):
    """No key, call cap reached, timeout, or an error from the provider."""


def _load_env_file() -> None:
    """Copy the four settings from a `.env` file into the environment, once, without overriding real variables."""
    global _env_loaded
    if _env_loaded:
        return
    _env_loaded = True
    for path in ENV_FILES:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            name = name.strip().removeprefix("export ").strip()
            if sep and name in SETTINGS and not os.environ.get(name):
                os.environ[name] = value.strip().strip('"').strip("'")


def provider() -> str | None:
    """'groq', 'gemini' or None, from which key is set (Groq wins)."""
    _load_env_file()
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return None


def model() -> str | None:
    """The model in use: LLM_MODEL if set, else the provider's default."""
    name = provider()
    if name is None:
        return None
    return os.environ.get("LLM_MODEL") or (GROQ_DEFAULT_MODEL if name == "groq" else GEMINI_DEFAULT_MODEL)


def max_calls() -> int:
    """The call cap per server start (LLM_MAX_CALLS, default 200)."""
    _load_env_file()
    try:
        return int(os.environ.get("LLM_MAX_CALLS") or DEFAULT_MAX_CALLS)
    except ValueError:
        return DEFAULT_MAX_CALLS


def calls_made() -> int:
    """Calls made since the server started."""
    return _calls_made


def available() -> bool:
    """True when a key is set and the call cap is not used up."""
    return provider() is not None and _calls_made < max_calls()


def complete(messages: list[dict], tools: list[dict] | None = None, want_json: bool = False,
             timeout_s: float = 15) -> dict:
    """One chat completion. Raises LLMUnavailable on no key, cap reached, timeout or any provider error."""
    global _calls_made
    name = provider()
    if name is None:
        raise LLMUnavailable("no language-model key set")
    with _lock:
        if _calls_made >= max_calls():
            raise LLMUnavailable(f"call cap reached ({max_calls()} per server start)")
        _calls_made += 1
    use_model = model()
    if name == "groq":
        reply = _groq(use_model, messages, tools, want_json, timeout_s)
    else:
        reply = _gemini(use_model, messages, tools, want_json, timeout_s)
    return {**reply, "provider": name, "model": use_model}


# ---------------------------------------------------------------- transport
def _post(url: str, headers: dict, body: dict, timeout_s: float) -> dict:
    """POST JSON and return the decoded reply. Error messages carry the status, never the headers or the key."""
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # the provider's error body can name the account (Groq's rate-limit text does), so only the status is kept
        raise LLMUnavailable(f"provider answered HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMUnavailable(f"provider not reachable: {type(e).__name__}") from None
    except json.JSONDecodeError:
        raise LLMUnavailable("provider reply is not JSON") from None


def _groq(use_model: str, messages: list[dict], tools: list[dict] | None, want_json: bool, timeout_s: float) -> dict:
    body: dict = {"model": use_model, "messages": messages, "temperature": 0}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if want_json:
        body["response_format"] = {"type": "json_object"}
    reply = _post(GROQ_URL, {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, body, timeout_s)
    try:
        message = reply["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise LLMUnavailable("unexpected reply shape from Groq") from None
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        calls.append({"id": call.get("id"), "name": function.get("name"),
                      "arguments": _parse_arguments(function.get("arguments"))})
    return {"text": message.get("content") or "", "tool_calls": calls}


def _gemini(use_model: str, messages: list[dict], tools: list[dict] | None, want_json: bool, timeout_s: float) -> dict:
    system = [m["content"] for m in messages if m["role"] == "system"]
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages if m["role"] != "system"]
    body: dict = {"contents": contents, "generationConfig": {"temperature": 0}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [t["function"] for t in tools]}]
    if want_json:
        body["generationConfig"]["responseMimeType"] = "application/json"
    reply = _post(GEMINI_URL.format(model=use_model), {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body, timeout_s)
    try:
        parts = reply["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        raise LLMUnavailable("unexpected reply shape from Gemini") from None
    text = "".join(p.get("text", "") for p in parts)
    calls = [{"id": None, "name": p["functionCall"].get("name"), "arguments": p["functionCall"].get("args") or {}}
             for p in parts if "functionCall" in p]
    return {"text": text, "tool_calls": calls}


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        raise LLMUnavailable("tool-call arguments are not valid JSON") from None
    return parsed if isinstance(parsed, dict) else {}


def reset_for_tests() -> None:
    """Forget the call count and the loaded .env (tests only)."""
    global _calls_made, _env_loaded
    _calls_made, _env_loaded = 0, False
