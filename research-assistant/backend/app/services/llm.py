"""Provider-agnostic LLM adapter. Anthropic / OpenAI-compatible / Groq / Gemini, or `none`.

All callers use `llm.available` to choose between an LLM path and a deterministic fallback, so the whole system
runs end-to-end without any API key (extractive mode) and gets better when a key is configured.
"""
import json
import re
import threading
import time

import httpx

from ..config import settings

_DASHES = re.compile(r"[‐‑‒–−­]")


def normalize_text(text: str) -> str:
    """Models often emit non-breaking hyphens and soft hyphens ("speaker‑independent"). They look identical but
    break exact matching against paper text and literature search, so map them to ASCII before anything uses them."""
    return _DASHES.sub("-", text) if isinstance(text, str) else text


MAX_RETRIES = 6
MAX_WAIT_S = 45.0
_CALL_LOCK = threading.Lock()
# (provider, model) -> unix time until which the model is out of quota (daily limit or a long Retry-After).
_EXHAUSTED: dict[tuple[str, str], float] = {}


class LLMUnavailable(RuntimeError):
    """Every configured model is out of quota for longer than is worth waiting: callers fall back at once."""

    def __init__(self, message: str, until: float | None = None):
        super().__init__(message)
        self.until = until


def _limit_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", ""))
    except Exception:
        return ""


def _long_limit(response: httpx.Response) -> float | None:
    """Seconds until a 429 clears when it is a daily cap or a wait longer than MAX_WAIT_S; None for a short wait.

    A per-minute limit is worth a short pause; a tokens-per-day limit is not, and retrying it only makes the user wait
    minutes for the same refusal."""
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = None
    message = _limit_message(response).lower()
    if "per day" in message or "(tpd)" in message or "(rpd)" in message:
        return wait or 600.0
    if wait is not None and wait > MAX_WAIT_S:
        return wait
    return None


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Honour Retry-After (seconds) when given; otherwise back off exponentially. Always bounded."""
    header = response.headers.get("retry-after", "")
    try:
        wait = float(header)
    except ValueError:
        wait = 2.0 * (2 ** attempt)
    return max(0.5, min(MAX_WAIT_S, wait))


_DEFAULT_MODELS = {"anthropic": "claude-sonnet-5", "openai": "gpt-4o-mini",
                   "groq": "openai/gpt-oss-20b", "gemini": "gemini-3.8-flash"}


class LLMClient:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL or _DEFAULT_MODELS.get(self.provider, "")

    @property
    def available(self) -> bool:
        key = {"anthropic": settings.ANTHROPIC_API_KEY, "openai": settings.OPENAI_API_KEY,
               "groq": settings.GROQ_API_KEY, "gemini": settings.GEMINI_API_KEY}.get(self.provider)
        return bool(key)

    def models(self) -> list[str]:
        """This client's model first, then fallbacks: LLM_FALLBACK_MODELS, else the other configured model (the
        generator falls back to the verifier model and vice versa; on Groq each has its own daily quota)."""
        configured = [m.strip() for m in (settings.LLM_FALLBACK_MODELS or "").split(",") if m.strip()]
        if not configured:
            configured = [settings.LLM_MODEL or _DEFAULT_MODELS.get(self.provider, ""), settings.LLM_VERIFIER_MODEL]
        return list(dict.fromkeys(m for m in [self.model, *configured] if m))

    def complete(self, system: str, user: str, max_tokens: int = 1200, temperature: float = 0.0) -> str:
        """Call the provider. A per-minute limit gets a short, bounded wait and a retry; a daily limit (or a long
        Retry-After) moves on to the next model at once, and when every model is out, LLMUnavailable is raised
        immediately so callers can fall back in seconds instead of minutes."""
        last_error: Exception | None = None
        until = None
        for model in self.models():
            blocked = _EXHAUSTED.get((self.provider, model), 0.0)
            if blocked > time.time():
                until = min(until or blocked, blocked)
                continue
            for attempt in range(MAX_RETRIES + 1):
                try:
                    # One call at a time per process: papers ingest in parallel, and parallel requests are what
                    # exhaust a free tier's tokens-per-minute budget.
                    with _CALL_LOCK:
                        return normalize_text(self._complete_once(system, user, max_tokens, temperature, model))
                except httpx.HTTPStatusError as e:
                    last_error = e
                    status = e.response.status_code
                    long_wait = _long_limit(e.response) if status == 429 else None
                    if long_wait is not None:
                        _EXHAUSTED[(self.provider, model)] = time.time() + long_wait
                        until = min(until or time.time() + long_wait, time.time() + long_wait)
                        break  # try the next model
                    if attempt == MAX_RETRIES or not (status == 429 or status >= 500):
                        raise
                    time.sleep(_retry_delay(e.response, attempt))
        if isinstance(last_error, httpx.HTTPStatusError) and last_error.response.status_code != 429:
            raise last_error
        raise LLMUnavailable("Every configured model has reached its usage limit"
                             + (f"; available again in about {max(1, round((until - time.time()) / 60))} min" if until else ""),
                             until)

    def _complete_once(self, system: str, user: str, max_tokens: int, temperature: float, model: str | None = None) -> str:
        if not self.available:
            raise RuntimeError("LLM not configured")
        model = model or self.model
        with httpx.Client(timeout=90) as c:
            if self.provider == "anthropic":
                r = c.post("https://api.anthropic.com/v1/messages",
                           headers={"x-api-key": settings.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
                           json={"model": model, "max_tokens": max_tokens,
                                 "system": system, "messages": [{"role": "user", "content": user}]})
                r.raise_for_status()
                return "".join(b.get("text", "") for b in r.json()["content"])
            if self.provider in ("openai", "groq"):
                is_groq = self.provider == "groq"
                base_url = settings.GROQ_BASE_URL if is_groq else settings.OPENAI_BASE_URL
                key = settings.GROQ_API_KEY if is_groq else settings.OPENAI_API_KEY
                payload = {"model": model, "temperature": temperature,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}
                payload["max_completion_tokens" if is_groq else "max_tokens"] = max_tokens
                if is_groq and model.startswith("openai/gpt-oss-"):
                    # Groq counts reasoning and visible output in the same limit.
                    # Preserve the callers' answer budget with bounded reasoning headroom.
                    payload["max_completion_tokens"] += 1024
                    payload.update(reasoning_effort="low", include_reasoning=False)
                r = c.post(f"{base_url.rstrip('/')}/chat/completions",
                           headers={"Authorization": f"Bearer {key}"}, json=payload)
                r.raise_for_status()
                choice = r.json()["choices"][0]
                content = choice["message"].get("content")
                if choice.get("finish_reason") == "length" or not isinstance(content, str) or not content.strip():
                    raise RuntimeError("LLM returned an empty or truncated completion")
                return content
            if self.provider == "gemini":
                r = c.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                           params={"key": settings.GEMINI_API_KEY},
                           json={"systemInstruction": {"parts": [{"text": system}]},
                                 "contents": [{"role": "user", "parts": [{"text": user}]}],
                                 "generationConfig": {"maxOutputTokens": max_tokens}})
                r.raise_for_status()
                return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
        raise RuntimeError(f"Unknown provider {self.provider}")

    def complete_json(self, system: str, user: str, max_tokens: int = 1500) -> dict | list | None:
        """Structured-output prompting: ask for JSON only, strip fences, parse defensively.

        Models sometimes copy a quotation containing a raw double quote into a JSON string, which breaks the whole
        reply; one retry that names the parse error almost always fixes it."""
        sys_prompt = system + "\nReturn ONLY valid JSON. No prose, no markdown fences. Escape double quotes inside strings."
        prompt = user
        for attempt in range(2):
            try:
                raw = self.complete(sys_prompt, prompt, max_tokens)
            except Exception:
                return None
            raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
            m = re.search(r"[\[{].*[\]}]", raw, re.S)
            try:
                return json.loads(m.group(0) if m else raw)
            except json.JSONDecodeError as e:
                prompt = (user + f"\n\nYour previous reply was not valid JSON ({e.msg} at character {e.pos}). "
                          "Return the complete JSON again, escaping any double quote inside a string as \\\".")
            except Exception:
                return None
        return None


llm = LLMClient()


def get_verifier() -> LLMClient:
    """Use the configured verifier model with the same explicitly selected provider/key."""
    client = LLMClient()
    client.provider = llm.provider
    client.model = settings.LLM_VERIFIER_MODEL or llm.model
    return client
