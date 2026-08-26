"""
llm.py
------
Thin wrapper over whichever model provider is configured.

Two design rules that the rest of the codebase depends on:

1. THE MODEL NEVER COMPUTES A NUMBER.
   It writes SQL, and it writes English. Every figure that reaches the user was
   computed by DuckDB or pandas. This is the single most important architectural
   decision in the project: an LLM that is allowed to do arithmetic will
   eventually produce a confident, plausible, wrong number, and there is no way
   to detect it after the fact. Keep the model out of the maths and the failure
   mode becomes "bad SQL", which the guard catches and the eval measures.

2. NO KEY MUST NEVER MEAN NO APP.
   With no API key the planner falls back to deterministic rules and the
   narration falls back to a template. The answers get less fluent; they do not
   get less correct. This is what makes the deployed demo survive a dead key,
   a rate limit, or a reviewer who opens it six months from now.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

from . import config


@dataclass
class LLMResponse:
    """Result of one model call."""

    text: str
    provider: str
    ok: bool
    error: str = ""


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 45) -> dict:
    """
    Minimal HTTP POST using only the standard library.

    Deliberately avoids the provider SDKs. Two reasons: the container image stays
    small, and the app does not break when a vendor ships a breaking SDK release.
    The REST contract for both providers is stable and simple.
    """
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini(prompt: str, system: str, temperature: float, max_tokens: int) -> LLMResponse:
    """Google Gemini via the generateLanguage REST endpoint."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    out = _post_json(url, payload, {"Content-Type": "application/json"})
    text = out["candidates"][0]["content"]["parts"][0]["text"]
    return LLMResponse(text=text.strip(), provider="gemini", ok=True)


def _call_anthropic(prompt: str, system: str, temperature: float, max_tokens: int) -> LLMResponse:
    """Anthropic Claude via the Messages API."""
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": config.ANTHROPIC_MODEL,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }
    out = _post_json(url, payload, headers)
    text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
    return LLMResponse(text=text.strip(), provider="anthropic", ok=True)


def complete(
    prompt: str,
    system: str = "You are a careful data analyst.",
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> LLMResponse:
    """
    Send one prompt to the configured provider.

    temperature defaults to 0.0. For SQL generation, sampling variety is not a
    feature -- the same question must produce the same query, or the eval score
    is meaningless and the user cannot trust two runs to agree.

    Never raises. A failed call returns ok=False and the caller degrades.
    """
    if not config.llm_available():
        return LLMResponse("", "none", False, "No API key configured.")

    try:
        if config.LLM_PROVIDER == "gemini":
            return _call_gemini(prompt, system, temperature, max_tokens)
        if config.LLM_PROVIDER == "anthropic":
            return _call_anthropic(prompt, system, temperature, max_tokens)
        return LLMResponse("", config.LLM_PROVIDER, False, "Unknown provider.")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:400]
        return LLMResponse("", config.LLM_PROVIDER, False, f"HTTP {e.code}: {body}")
    except Exception as e:                      # network down, timeout, malformed JSON
        return LLMResponse("", config.LLM_PROVIDER, False, f"{type(e).__name__}: {e}")


def extract_sql(text: str) -> Optional[str]:
    """
    Pull a SQL statement out of a model response.

    Models wrap SQL in fences roughly 90% of the time and emit bare SQL the rest,
    so handle both instead of assuming the well-behaved case.
    """
    if not text:
        return None
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for p in parts:
            p = p.strip()
            if p.lower().startswith("sql"):
                p = p[3:].strip()
            low = p.lower()
            if low.startswith("select") or low.startswith("with"):
                return p
    low = t.lower()
    if low.startswith("select") or low.startswith("with"):
        return t
    return None
