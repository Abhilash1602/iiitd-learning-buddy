"""Single LLM client for every agent.

Providers
---------
* ``ollama`` (default): native ``/api/chat`` so we can pass ``format`` (JSON or a
  JSON schema), ``num_ctx``, ``keep_alive`` and ``think=False``.
* ``openai_compatible``: any endpoint speaking the OpenAI chat API
  (``LLM_BASE_URL`` + ``LLM_API_KEY`` + ``LLM_MODEL``). ``nvidia`` and ``grok``
  are presets of this provider.

Roles
-----
``role`` selects an optional per-role model override (``PLANNER_MODEL``,
``ANALYZER_MODEL``, ``SYNTHESIZER_MODEL``) so a small model can route while a
stronger one writes the final answer.

Public API
----------
``call_llm(prompt, system_prompt, *, role, json_mode, schema)`` -> str
``call_llm_json(prompt, system_prompt, *, role, schema, validator)`` -> dict
``stream_llm(prompt, system_prompt, *, role)`` -> iterator of text chunks
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import requests

from app.core.config import settings
from app.services.json_utils import extract_json, strip_reasoning

logger = logging.getLogger(__name__)

ROLE_MODEL_SETTINGS = {
    "planner": "PLANNER_MODEL",
    "analyzer": "ANALYZER_MODEL",
    "synthesizer": "SYNTHESIZER_MODEL",
}


class LLMError(RuntimeError):
    """Raised when the configured LLM cannot produce a response."""


@dataclass(frozen=True)
class ProviderConfig:
    kind: str  # "ollama" | "openai"
    model: str
    base_url: str
    api_key: str = ""


def _role_model(role: str | None) -> str:
    setting_name = ROLE_MODEL_SETTINGS.get((role or "").lower())
    return getattr(settings, setting_name, "") if setting_name else ""


def resolve_provider(role: str | None = None) -> ProviderConfig:
    provider = (settings.LLM_PROVIDER or "ollama").strip().lower()
    override = _role_model(role)

    if provider == "ollama":
        return ProviderConfig("ollama", override or settings.OLLAMA_MODEL, settings.OLLAMA_BASE_URL)
    if provider == "nvidia":
        return ProviderConfig(
            "openai",
            override or settings.LLM_MODEL or settings.NVIDIA_MODEL,
            settings.LLM_BASE_URL or settings.NVIDIA_BASE_URL,
            settings.LLM_API_KEY or settings.NVIDIA_API_KEY,
        )
    if provider == "grok":
        return ProviderConfig(
            "openai",
            override or settings.LLM_MODEL or settings.GROK_MODEL,
            settings.LLM_BASE_URL or settings.GROK_BASE_URL,
            settings.LLM_API_KEY or settings.GROK_API_KEY,
        )
    if provider in {"openai_compatible", "openai", "cloud"}:
        if not settings.LLM_BASE_URL or not (override or settings.LLM_MODEL):
            raise LLMError("openai_compatible provider needs LLM_BASE_URL and LLM_MODEL in .env")
        return ProviderConfig("openai", override or settings.LLM_MODEL, settings.LLM_BASE_URL, settings.LLM_API_KEY)
    raise LLMError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")


def describe_active_model(role: str | None = None) -> dict[str, str]:
    try:
        config = resolve_provider(role)
    except LLMError as error:
        return {"provider": settings.LLM_PROVIDER, "model": "", "error": str(error)}
    return {"provider": settings.LLM_PROVIDER, "model": config.model, "base_url": config.base_url}


def _messages(prompt: str, system_prompt: str) -> list[dict[str, str]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
def _ollama_payload(config: ProviderConfig, prompt: str, system_prompt: str, *, stream: bool,
                    json_mode: bool, schema: dict | None, temperature: float | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": _messages(prompt, system_prompt),
        "stream": stream,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        # Reasoning models (qwen3.x) otherwise spend the budget on hidden thoughts.
        "think": False,
        "options": {
            "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "num_predict": settings.LLM_MAX_TOKENS,
        },
    }
    if schema:
        payload["format"] = schema
    elif json_mode:
        payload["format"] = "json"
    return payload


def _ollama_post(config: ProviderConfig, payload: dict[str, Any], stream: bool = False) -> requests.Response:
    url = f"{config.base_url.rstrip('/')}/api/chat"
    try:
        response = requests.post(url, json=payload, timeout=settings.REQUEST_TIMEOUT, stream=stream)
    except requests.ConnectionError as error:
        raise LLMError(f"Cannot reach Ollama at {config.base_url}. Is `ollama serve` running?") from error

    if response.status_code == 400 and "think" in response.text.lower():
        # Older Ollama or a non-thinking model rejecting the flag: retry without it.
        payload = {k: v for k, v in payload.items() if k != "think"}
        response = requests.post(url, json=payload, timeout=settings.REQUEST_TIMEOUT, stream=stream)
    if response.status_code == 404:
        raise LLMError(
            f"Ollama model '{config.model}' not found. Run: ollama pull {config.model}"
        )
    response.raise_for_status()
    return response


def _call_ollama(config: ProviderConfig, prompt: str, system_prompt: str, json_mode: bool,
                 schema: dict | None, temperature: float | None = None) -> str:
    payload = _ollama_payload(config, prompt, system_prompt, stream=False, json_mode=json_mode, schema=schema,
                              temperature=temperature)
    data = _ollama_post(config, payload).json()
    return (data.get("message") or {}).get("content", "") or data.get("response", "")


def _stream_ollama(config: ProviderConfig, prompt: str, system_prompt: str) -> Iterator[str]:
    payload = _ollama_payload(config, prompt, system_prompt, stream=True, json_mode=False, schema=None)
    with _ollama_post(config, payload, stream=True) as response:
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            text = (chunk.get("message") or {}).get("content", "")
            if text:
                yield text
            if chunk.get("done"):
                break


# --------------------------------------------------------------------------- #
# OpenAI-compatible
# --------------------------------------------------------------------------- #
def _openai_client(config: ProviderConfig):
    from openai import OpenAI

    return OpenAI(api_key=config.api_key or "not-needed", base_url=config.base_url,
                  timeout=settings.REQUEST_TIMEOUT)


def _call_openai(config: ProviderConfig, prompt: str, system_prompt: str, json_mode: bool,
                 schema: dict | None, temperature: float | None = None) -> str:
    client = _openai_client(config)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": _messages(prompt, system_prompt),
        "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": settings.LLM_MAX_TOKENS,
    }
    if json_mode or schema:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as error:  # some providers reject response_format
        if "response_format" not in kwargs:
            raise
        logger.info("Provider rejected response_format (%s); retrying without it", error)
        kwargs.pop("response_format")
        response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _stream_openai(config: ProviderConfig, prompt: str, system_prompt: str) -> Iterator[str]:
    client = _openai_client(config)
    stream = client.chat.completions.create(
        model=config.model,
        messages=_messages(prompt, system_prompt),
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        stream=True,
    )
    for event in stream:
        if event.choices and event.choices[0].delta and event.choices[0].delta.content:
            yield event.choices[0].delta.content


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def call_llm(prompt: str, system_prompt: str = "", *, role: str | None = None,
             json_mode: bool = False, schema: dict | None = None, temperature: float | None = None) -> str:
    """Return the model's reply text (reasoning blocks stripped)."""
    config = resolve_provider(role)
    started = time.perf_counter()
    if config.kind == "ollama":
        text = _call_ollama(config, prompt, system_prompt, json_mode, schema, temperature)
    else:
        text = _call_openai(config, prompt, system_prompt, json_mode, schema, temperature)
    logger.info("llm role=%s model=%s %.1fs", role or "default", config.model, time.perf_counter() - started)
    return strip_reasoning(text)


def call_llm_json(prompt: str, system_prompt: str = "", *, role: str | None = None,
                  schema: dict | None = None,
                  validator: Callable[[dict[str, Any]], Any] | None = None,
                  retries: int | None = None, temperature: float | None = None) -> dict[str, Any]:
    """Call the model in JSON mode and return a parsed dict.

    If parsing (or ``validator``) fails, the error is fed back once so the model
    can correct itself. Returns ``{}`` when every attempt fails; callers keep
    their deterministic fallbacks for that case.
    """
    attempts = 1 + (settings.LLM_JSON_RETRIES if retries is None else retries)
    current_prompt = prompt
    last_raw = ""
    for attempt in range(attempts):
        last_raw = call_llm(current_prompt, system_prompt, role=role, json_mode=True, schema=schema,
                            temperature=temperature)
        parsed = extract_json(last_raw)
        error = "" if parsed else "The reply was not a valid JSON object."
        if parsed and validator is not None:
            try:
                validator(parsed)
            except Exception as validation_error:  # pydantic.ValidationError etc.
                error = f"The JSON did not match the required schema: {validation_error}"[:1500]
        if not error:
            return parsed
        logger.warning("JSON attempt %s/%s failed for role=%s: %s", attempt + 1, attempts, role, error[:200])
        current_prompt = (
            f"{prompt}\n\nYour previous reply could not be used. {error}\n"
            "Reply again with ONLY one valid JSON object in the required format."
        )
    return extract_json(last_raw)


def stream_llm(prompt: str, system_prompt: str = "", *, role: str | None = None) -> Iterator[str]:
    """Yield reply text incrementally (used for the streaming chat endpoint)."""
    config = resolve_provider(role)
    if config.kind == "ollama":
        yield from _stream_ollama(config, prompt, system_prompt)
    else:
        yield from _stream_openai(config, prompt, system_prompt)
