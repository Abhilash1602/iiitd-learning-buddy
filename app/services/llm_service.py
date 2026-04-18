import os

import requests
from openai import OpenAI

from app.core.config import settings


def call_ollama(prompt: str, system_prompt: str) -> str:
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"
    response = requests.post(
        url,
        json={
            "model": settings.OLLAMA_MODEL,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
        },
        timeout=settings.REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return data["response"]


def call_grok(prompt: str, system_prompt: str) -> str:
    from xai_sdk import Client
    from xai_sdk.chat import system, user

    api_key = settings.GROK_API_KEY or os.getenv("XAI_API_KEY")
    if not api_key:
        raise ValueError("GROK_API_KEY/XAI_API_KEY is missing.")

    client = Client(api_key=api_key)
    chat = client.chat.create(model=settings.GROK_MODEL)
    chat.append(system(system_prompt))
    chat.append(user(prompt))
    response = chat.sample()
    return response.content


def call_nvidia(prompt: str, system_prompt: str) -> str:
    if not settings.NVIDIA_API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing. Put it in your .env file.")

    client = OpenAI(
        api_key=settings.NVIDIA_API_KEY,
        base_url=settings.NVIDIA_BASE_URL,
    )

    response = client.chat.completions.create(
        model=settings.NVIDIA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=800,
    )
    return response.choices[0].message.content or ""


def call_llm(prompt: str, system_prompt: str) -> str:
    provider = (settings.LLM_PROVIDER or "ollama").strip().lower()

    if provider == "ollama":
        return call_ollama(prompt, system_prompt)
    if provider == "nvidia":
        return call_nvidia(prompt, system_prompt)
    if provider == "grok":
        return call_grok(prompt, system_prompt)

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")
