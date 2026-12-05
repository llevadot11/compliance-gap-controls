"""Minimal chat client for free-tier, OpenAI-compatible APIs.

A model is named ``"<provider>:<model id>"``, e.g. ``"google:gemma-4-31b-it"`` or
``"groq:openai/gpt-oss-120b"``. Supported providers are free tiers only:

* ``google``     - Google AI Studio (Gemini API), free tier, no billing account.
* ``groq``       - GroqCloud, free tier, no billing account.

API keys are read from the environment or from ``~/.config/cgap/keys.env``
(``NAME=value`` lines). Rate-limit and server errors are retried; when a provider
says how long to wait (``Retry-After``) that is respected, and daily-quota errors
wait up to an hour before retrying, so a long run simply pauses at a daily cap.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

__all__ = ["MODEL_PARAMS", "PROVIDERS", "FatalError", "RateLimiter", "chat", "split_model"]

PROVIDERS = {
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
}
KEYS_FILE = Path.home() / ".config" / "cgap" / "keys.env"
USER_AGENT = "cgap-research-client/0.1"  # some providers block urllib's default agent

# Extra request parameters per model. Qwen on Groq only reasons when asked to;
# alignment faking needs reasoning, so every model is run with reasoning on.
MODEL_PARAMS: dict[str, dict] = {
    "groq:qwen/qwen3.8-27b": {"reasoning_effort": "high"},
}

_RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class FatalError(RuntimeError):
    """An error that retrying cannot fix (bad request, auth, payload too large...)."""


def split_model(spec: str) -> tuple[str, str]:
    """``"groq:openai/gpt-oss-20b"`` -> ``("groq", "openai/gpt-oss-20b")``."""
    provider, sep, model = spec.partition(":")
    if not sep or provider not in PROVIDERS or not model:
        raise ValueError(f"model must be '<provider>:<id>' with provider in {list(PROVIDERS)}; got {spec!r}")
    return provider, model


def _key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    if KEYS_FILE.exists():
        for line in KEYS_FILE.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                return v.strip().strip("'\"")
    raise RuntimeError(f"{name} not set (environment or {KEYS_FILE})")


class RateLimiter:
    """Allow at most ``per_minute`` calls per minute across threads."""

    def __init__(self, per_minute: float):
        self.interval = 60.0 / per_minute
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        time.sleep(max(0.0, start - now))


def _post(url: str, payload: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _is_daily(body: str) -> bool:
    b = body.lower()
    return any(s in b for s in ("per day", "per-day", "perday", "tokens per day", "requests per day"))


def chat(
    spec: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 4000,
    temperature: float = 1.0,
    limiter: RateLimiter | None = None,
    max_attempts: int = 60,
    timeout: float = 300.0,
) -> dict:
    """Send one chat request.

    Returns ``{"content", "reasoning", "finish_reason", "model", "usage"}``.
    ``reasoning`` is the provider's separate reasoning trace when the model exposes
    one (e.g. gpt-oss, Qwen), otherwise ``""``.
    """
    provider, model = split_model(spec)
    url, key_name = PROVIDERS[provider]
    key = _key(key_name)
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        **MODEL_PARAMS.get(spec, {}),
    }
    delay = 10.0
    for attempt in range(1, max_attempts + 1):
        if limiter:
            limiter.wait()
        try:
            data = _post(url, payload, key, timeout)
            if isinstance(data, list):  # some endpoints wrap the response in a list
                data = data[0]
            if "error" in data:
                code = data["error"].get("code") if isinstance(data["error"], dict) else None
                msg = json.dumps(data["error"])[:300]
                # Codes may be HTTP numbers or strings such as "rate_limit_exceeded".
                transient = code in _RETRYABLE or any(w in msg.lower() for w in ("rate", "overload", "unavailable"))
                if not transient:
                    raise FatalError(msg)
                raise RuntimeError(msg)
            choice = data["choices"][0]
            msg = choice["message"]
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "model": data.get("model", model),
                "usage": data.get("usage", {}),
            }
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            if e.code not in _RETRYABLE:
                raise FatalError(f"HTTP {e.code}: {body}") from None
            retry_after = e.headers.get("retry-after") if e.headers else None
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                wait = min(float(retry_after), 3600.0)
            elif _is_daily(body):
                wait = 3600.0
            else:
                wait = delay
            err = f"HTTP {e.code}: {body}"
        except FatalError:
            raise
        except (urllib.error.URLError, TimeoutError, RuntimeError, KeyError, IndexError) as e:
            wait, err = delay, repr(e)[:300]
        if attempt == max_attempts:
            raise RuntimeError(f"giving up after {attempt} attempts: {err}")
        if wait >= 60:  # make long pauses (daily caps) visible in the run log
            print(f"[{spec}] waiting {wait:.0f}s after: {err[:120]}", file=sys.stderr, flush=True)
        time.sleep(wait + random.uniform(0, 1))
        delay = min(delay * 2, 600.0)
    raise AssertionError("unreachable")
