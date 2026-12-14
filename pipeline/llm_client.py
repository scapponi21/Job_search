"""Provider-agnostic structured JSON LLM client over httpx."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Protocol for structured JSON LLM completions."""

    model_name: str

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Send prompts and parse structured JSON into response_model."""
        ...


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    if cleaned and cleaned[0] not in "{[":
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return cleaned[start : end + 1].strip()
    return cleaned


_PLACEHOLDER_KEYS = {"...", "your-api-key", "YOUR_API_KEY", "sk-..."}
_LOCAL_NO_AUTH_PROVIDERS = {"ollama", "openai_local"}


def _extract_retry_delay_seconds(resp: httpx.Response) -> float | None:
    """Extract retry delay from Retry-After header or Gemini JSON RetryInfo."""
    retry_after_hdr = resp.headers.get("Retry-After", "").strip()
    if retry_after_hdr:
        try:
            return float(retry_after_hdr)
        except ValueError:
            pass
    body_text = resp.text or ""
    match = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', body_text)
    if match:
        return float(match.group(1)) + 1.0
    text_match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", body_text, re.IGNORECASE)
    if text_match:
        return float(text_match.group(1)) + 1.0
    return None


class HttpLLMClient:
    """HTTP JSON-mode client supporting OpenAI-compatible, Anthropic, and Gemini APIs."""

    def __init__(
        self,
        provider: str,
        model_name: str,
        api_key: str,
        base_url: str = "",
        timeout_seconds: float = 180.0,
        max_retries: int = 3,
        temperature: float = 0.1,
        num_ctx: int = 16384,
        num_predict: int | None = None,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self.provider = provider.lower().strip()
        self.model_name = model_name.strip()
        cleaned = api_key.strip()
        self.api_key = "" if (self.provider in _LOCAL_NO_AUTH_PROVIDERS and cleaned in _PLACEHOLDER_KEYS) else cleaned
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_request_at: float | None = None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Invoke the configured provider and validate output against response_model."""
        if self.provider not in _LOCAL_NO_AUTH_PROVIDERS and (
            not self.api_key or self.api_key in _PLACEHOLDER_KEYS
        ):
            raise ValueError(
                f"Valid API key required for provider='{self.provider}' "
                "(set JOB_SEARCH_LLM_API_KEY or a provider key in .env, or pass --dry-run)."
            )

        schema_dict = response_model.model_json_schema()
        schema_json = json.dumps(schema_dict, indent=2)
        enriched_system = (
            f"{system_prompt}\n\n"
            f"Return ONLY valid JSON conforming strictly to this JSON Schema:\n{schema_json}"
        )

        messages: list[dict[str, str]] = [{"role": "user", "content": user_prompt}]
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            raw_text = ""
            try:
                if self._last_request_at is not None and self.min_interval_seconds > 0.0:
                    elapsed = time.monotonic() - self._last_request_at
                    if elapsed < self.min_interval_seconds:
                        time.sleep(self.min_interval_seconds - elapsed)
                self._last_request_at = time.monotonic()
                raw_text = self._dispatch(enriched_system, messages, response_schema=schema_dict)
                cleaned = _strip_json_fences(raw_text)
                return response_model.model_validate_json(cleaned)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                detail = exc.response.text.strip()[:400]
                if status in {400, 401, 403, 404}:
                    hint = ""
                    if status == 401:
                        hint = (
                            f" Check that your API key matches provider='{self.provider}' "
                            f"and model='{self.model_name}' (set JOB_SEARCH_LLM_PROVIDER accordingly)."
                        )
                    detail_suffix = f" Response: {detail}" if detail else ""
                    raise RuntimeError(
                        f"LLM HTTP {status} from {self.provider} ({exc.request.url}).{hint}{detail_suffix}"
                    ) from exc
                last_err = RuntimeError(f"{exc} | {detail}") if detail else exc
                if attempt < self.max_retries:
                    if status in {429, 500, 502, 503, 504}:
                        parsed_delay = _extract_retry_delay_seconds(exc.response)
                        if parsed_delay is not None:
                            delay = min(120.0, max(1.0, parsed_delay))
                        elif status == 429:
                            delay = min(90.0, 20.0 * (attempt + 1))
                        else:
                            delay = min(60.0, 5.0 * (2**attempt))
                        time.sleep(delay)
                    else:
                        time.sleep(1.5 * (attempt + 1))
            except httpx.ConnectError as exc:
                raise RuntimeError(
                    f"Could not connect to {self.provider} at {exc.request.url}. "
                    "If using Ollama, verify it is installed and running (`ollama serve`), "
                    "or switch JOB_SEARCH_LLM_PROVIDER to gemini/openai/anthropic with an API key."
                ) from exc
            except httpx.TimeoutException as exc:
                last_err = RuntimeError(
                    f"{type(exc).__name__} after {self.timeout_seconds}s waiting for "
                    f"{self.provider} (model='{self.model_name}'). "
                    "Increase timeout via `--timeout` / `JOB_SEARCH_LLM_TIMEOUT_SECONDS` "
                    "or use a faster model / smaller `--top`."
                )
                if attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
            except ValueError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    repair_prompt = (
                        f"Your previous JSON output failed schema validation with error:\n{exc}\n\n"
                        "Return ONLY a complete, valid JSON object containing ALL required fields "
                        "conforming strictly to the JSON Schema."
                    )
                    messages = [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": raw_text[:12000]},
                        {"role": "user", "content": repair_prompt},
                    ]
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM completion failed after retries: {last_err}") from last_err

    def _dispatch(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        if self.provider == "ollama":
            base = re.sub(r"/v1/?$", "", self.base_url) if self.base_url else "http://127.0.0.1:11434"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            options: dict[str, Any] = {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            }
            if self.num_predict is not None:
                options["num_predict"] = self.num_predict
            body: dict[str, Any] = {
                "model": self.model_name,
                "stream": False,
                "format": response_schema if response_schema is not None else "json",
                "options": options,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
            }
            resp = httpx.post(
                f"{base}/api/chat",
                headers=headers,
                json=body,
                timeout=self.timeout_seconds,
            )
            if resp.status_code == 400 and response_schema is not None:
                fallback_body = {**body, "format": "json"}
                resp = httpx.post(
                    f"{base}/api/chat",
                    headers=headers,
                    json=fallback_body,
                    timeout=self.timeout_seconds,
                )
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"])

        if self.provider in {"openai", "openai_local", "openrouter"}:
            base = self.base_url or "https://api.openai.com/v1"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            body = {
                "model": self.model_name,
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system_prompt}, *messages],
            }
            resp = httpx.post(
                f"{base}/chat/completions",
                headers=headers,
                json=body,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])

        if self.provider == "gemini":
            base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
            url = f"{base}/models/{self.model_name}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            }
            contents = [
                {
                    "role": "model" if msg["role"] == "assistant" else "user",
                    "parts": [{"text": msg["content"]}],
                }
                for msg in messages
            ]
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {
                    "temperature": self.temperature,
                    "responseMimeType": "application/json",
                },
            }
            resp = httpx.post(url, headers=headers, json=body, timeout=self.timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            answer_parts = [
                str(p["text"])
                for p in parts
                if not p.get("thought") and "text" in p
            ]
            return answer_parts[-1] if answer_parts else str(parts[0]["text"])

        if self.provider == "anthropic":
            base = self.base_url or "https://api.anthropic.com/v1"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model_name,
                "max_tokens": 8192,
                "temperature": self.temperature,
                "system": system_prompt,
                "messages": messages,
            }
            resp = httpx.post(
                f"{base}/messages",
                headers=headers,
                json=body,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["content"][0]["text"])

        raise ValueError(f"Unsupported LLM provider: {self.provider}")
